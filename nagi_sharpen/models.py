from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2):
        super().__init__()
        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, 1)
        self.conv2 = nn.Conv2d(dw_channels, dw_channels, 3, padding=1, groups=dw_channels)
        self.gate = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_channels // 2, dw_channels // 2, 1))
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, 1)

        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, 1)
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, 1)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.norm1(x))
        y = self.gate(self.conv2(y))
        y = y * self.sca(y)
        x = x + self.conv3(y) * self.beta

        y = self.conv4(self.norm2(x))
        y = self.gate(y)
        return x + self.conv5(y) * self.gamma


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x) * 0.2


class TinyDeblurNet(nn.Module):
    """A compact residual U-Net for tile deblurring.

    This is intentionally small so that inference can run with tiny tiles. It is
    useful after training with ``python3 -m nagi_deblur train ...`` or after loading
    compatible weights.
    """

    def __init__(self, width: int = 32, blocks: int = 4):
        super().__init__()
        self.checkpoint_config = {
            "model_name": "tiny",
            "width": int(width),
            "blocks": int(blocks),
            "middle_blocks": 4,
            "levels": 3,
        }
        self.entry = nn.Conv2d(3, width, 3, padding=1)
        self.enc1 = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.down1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(*[ResidualBlock(width * 2) for _ in range(max(1, blocks // 2))])
        self.down2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[ResidualBlock(width * 4) for _ in range(max(1, blocks // 2))])
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = ResidualBlock(width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = ResidualBlock(width)
        self.exit = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.entry(x))
        e2 = self.enc2(self.down1(e1))
        mid = self.mid(self.down2(e2))
        u2 = self.up2(mid)
        if u2.shape[-2:] != e2.shape[-2:]:
            u2 = F.interpolate(u2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(u2 + e2)
        u1 = self.up1(u2)
        if u1.shape[-2:] != e1.shape[-2:]:
            u1 = F.interpolate(u1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        residual = self.exit(self.dec1(u1 + e1))
        return x + residual


class NagiDeblurNet(nn.Module):
    """NAFNet-style tile model tuned for memory-bounded large-image inference.

    The model keeps all expensive processing local to the tile. Whole-image
    consistency is handled by the tiled pipeline's downsampled reference guide,
    which avoids quadratic global attention over 40-100MP images.
    """

    def __init__(self, width: int = 32, blocks: int = 2, middle_blocks: int = 4, levels: int = 3):
        super().__init__()
        self.checkpoint_config = {
            "model_name": "nagi",
            "width": int(width),
            "blocks": int(blocks),
            "middle_blocks": int(middle_blocks),
            "levels": int(levels),
        }
        self.levels = int(levels)
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)

        channels = width
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for _ in range(self.levels):
            self.encoders.append(nn.Sequential(*[NAFBlock(channels) for _ in range(blocks)]))
            self.downs.append(nn.Conv2d(channels, channels * 2, 2, stride=2))
            channels *= 2

        self.middle = nn.Sequential(*[NAFBlock(channels) for _ in range(middle_blocks)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for _ in range(self.levels):
            self.ups.append(nn.Sequential(nn.Conv2d(channels, channels * 2, 1), nn.PixelShuffle(2)))
            channels //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(channels) for _ in range(blocks)]))

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        _, _, height, width = x.shape
        multiple = 2 ** self.levels
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, (height, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original = x
        x, (height, width) = self._pad(x)
        feats: list[torch.Tensor] = []

        x = self.intro(x)
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            feats.append(x)
            x = down(x)

        x = self.middle(x)

        for decoder, up, skip in zip(self.decoders, self.ups, reversed(feats)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(x + skip)

        residual = self.ending(x)[..., :height, :width]
        return original + residual


class ClassicalDeblurModule(nn.Module):
    """A deterministic PyTorch fallback used when no trained weights are supplied."""

    def __init__(self, amount: float = 0.65, radius: int = 2):
        super().__init__()
        self.amount = float(amount)
        self.radius = int(radius)
        kernel = self._gaussian_kernel(radius)
        self.register_buffer("kernel", kernel)

    @staticmethod
    def _gaussian_kernel(radius: int) -> torch.Tensor:
        size = radius * 2 + 1
        sigma = max(0.6, radius / 1.6)
        coords = torch.arange(size, dtype=torch.float32) - radius
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        kernel = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        kernel /= kernel.sum()
        return kernel[None, None, :, :].repeat(3, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.radius
        blurred = F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), self.kernel, groups=3)
        detail = x - blurred
        lap = F.avg_pool2d(torch.abs(detail), kernel_size=3, stride=1, padding=1)
        mask = torch.sigmoid((lap - 0.012) * 60.0)
        sharpened = x + detail * self.amount * (0.35 + mask)
        return sharpened


def create_model(
    name: str = "tiny",
    width: int = 32,
    blocks: int = 4,
    middle_blocks: int = 4,
    levels: int = 3,
) -> nn.Module:
    if name == "tiny":
        return TinyDeblurNet(width=width, blocks=blocks)
    if name == "nagi":
        return NagiDeblurNet(width=width, blocks=blocks, middle_blocks=middle_blocks, levels=levels)
    raise ValueError(f"unknown model: {name}")


def load_checkpoint(path: str | Path, device: torch.device, model_name: str = "tiny") -> nn.Module:
    checkpoint: Any = torch.load(path, map_location=device)
    if isinstance(checkpoint, nn.Module):
        return checkpoint.to(device).eval()

    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    model = create_model(
        name=str(config.get("model_name", model_name)),
        width=int(config.get("width", 32)),
        blocks=int(config.get("blocks", 4)),
        middle_blocks=int(config.get("middle_blocks", 4)),
        levels=int(config.get("levels", 3)),
    )
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    if isinstance(config, dict):
        model.checkpoint_config = {
            "model_name": str(config.get("model_name", model_name)),
            "width": int(config.get("width", 32)),
            "blocks": int(config.get("blocks", 4)),
            "middle_blocks": int(config.get("middle_blocks", 4)),
            "levels": int(config.get("levels", 3)),
        }
    return model.to(device).eval()


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    width: int,
    blocks: int,
    middle_blocks: int = 4,
    levels: int = 3,
    model_name: str = "tiny",
) -> None:
    config = {
        "model_name": model_name,
        "width": width,
        "blocks": blocks,
        "middle_blocks": middle_blocks,
        "levels": levels,
    }
    model_config = getattr(model, "checkpoint_config", None)
    if isinstance(model_config, dict):
        config.update(model_config)
    payload = {
        "config": config,
        "model": model.state_dict(),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
