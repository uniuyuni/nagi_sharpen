from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .color import as_float32_image, to_uint8_display

Image.MAX_IMAGE_PIXELS = None


class ImageSource(ABC):
    width: int
    height: int

    @abstractmethod
    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Read an RGB float32 region inside image bounds, scaled to 0..1."""

    @abstractmethod
    def read_resized(self, max_size: int) -> np.ndarray:
        """Read the whole image resized so that the longest side is at most max_size."""

    def read_padded(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        src_x0 = max(0, x)
        src_y0 = max(0, y)
        src_x1 = min(self.width, x + width)
        src_y1 = min(self.height, y + height)

        region = self.read_region(src_x0, src_y0, src_x1 - src_x0, src_y1 - src_y0)
        pad_left = src_x0 - x
        pad_top = src_y0 - y
        pad_right = x + width - src_x1
        pad_bottom = y + height - src_y1

        if pad_left or pad_top or pad_right or pad_bottom:
            region = np.pad(
                region,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="reflect",
            )
        return np.ascontiguousarray(region)

    def close(self) -> None:
        pass

    def __enter__(self) -> "ImageSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class PillowImageSource(ImageSource):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.image = ImageOps.exif_transpose(Image.open(self.path)).convert("RGB")
        self.width, self.height = self.image.size

    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        crop = self.image.crop((x, y, x + width, y + height))
        return as_float32_image(np.asarray(crop, dtype=np.uint8))

    def read_resized(self, max_size: int) -> np.ndarray:
        image = self.image.copy()
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return as_float32_image(np.asarray(image, dtype=np.uint8))

    def close(self) -> None:
        self.image.close()


class VipsImageSource(ImageSource):
    def __init__(self, path: str | Path, convert_to_srgb: bool = True):
        import pyvips

        self.pyvips = pyvips
        self.path = Path(path)
        self.image = pyvips.Image.new_from_file(str(self.path), access="random")
        if convert_to_srgb and self.image.bands >= 3:
            self.image = self.image.colourspace("srgb")
        if self.image.bands == 1:
            self.image = self.image.colourspace("srgb")
        elif self.image.bands >= 3:
            self.image = self.image[:3]
        self.width = self.image.width
        self.height = self.image.height

    def _as_float(self, image: object) -> object:
        fmt = getattr(image, "format")
        if fmt in {"float", "double"}:
            return image.cast("float")
        if fmt == "uchar":
            return image.cast("float").linear(1.0 / 255.0, 0.0)
        if fmt in {"ushort", "uint"}:
            return image.cast("float").linear(1.0 / 65535.0, 0.0)
        return image.cast("float")

    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        region = self._as_float(self.image.crop(x, y, width, height))
        memory = region.write_to_memory()
        arr = np.frombuffer(memory, dtype=np.float32)
        return arr.reshape(height, width, region.bands)[..., :3].copy()

    def read_resized(self, max_size: int) -> np.ndarray:
        scale = min(1.0, max_size / max(self.width, self.height))
        if scale < 1.0:
            image = self.image.resize(scale)
        else:
            image = self.image
        image = self._as_float(image)
        memory = image.write_to_memory()
        arr = np.frombuffer(memory, dtype=np.float32)
        return arr.reshape(image.height, image.width, image.bands)[..., :3].copy()


class ArrayImageSource(ImageSource):
    def __init__(self, image: np.ndarray):
        self.image = as_float32_image(image)
        self.height, self.width = self.image.shape[:2]

    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        return np.ascontiguousarray(self.image[y : y + height, x : x + width])

    def read_resized(self, max_size: int) -> np.ndarray:
        scale = min(1.0, max_size / max(self.width, self.height))
        if scale >= 1.0:
            return np.ascontiguousarray(self.image)
        width = max(1, round(self.width * scale))
        height = max(1, round(self.height * scale))
        try:
            import cv2

            return cv2.resize(self.image, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
        except Exception:
            image = Image.fromarray(to_uint8_display(self.image), mode="RGB")
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            return as_float32_image(np.asarray(image, dtype=np.uint8))


def open_image_source(path: str | Path, prefer_vips: bool = True, convert_to_srgb: bool = True) -> ImageSource:
    if prefer_vips:
        try:
            return VipsImageSource(path, convert_to_srgb=convert_to_srgb)
        except Exception:
            pass
    return PillowImageSource(path)


def save_rgb_array(path: str | Path, rgb: np.ndarray, quality: int = 95) -> None:
    path = Path(path)
    rgb = to_uint8_display(rgb) if np.issubdtype(np.asarray(rgb).dtype, np.floating) else np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))
    try:
        import pyvips

        image = pyvips.Image.new_from_memory(rgb.data, rgb.shape[1], rgb.shape[0], 3, "uchar")
        suffix = path.suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            image.jpegsave(str(path), Q=quality)
        elif suffix == ".webp":
            image.webpsave(str(path), Q=quality)
        elif suffix in {".tif", ".tiff"}:
            image.tiffsave(str(path), compression="deflate", tile=True)
        else:
            image.write_to_file(str(path))
        return
    except Exception:
        pass

    image = Image.fromarray(rgb, mode="RGB")
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(path, quality=quality, subsampling=0)
    else:
        image.save(path)
