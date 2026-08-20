from __future__ import annotations

import argparse
import io
import json
import shutil
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


DEFAULT_DPDD_REPO = "JacobLinCool/DPDD"
DPDD_VIEW_SUFFIX = {"combined": "c", "left": "l", "right": "r"}


@dataclass(frozen=True)
class ExportSummary:
    dataset: str
    repo: str
    subset: str | None
    split: str
    output: str
    source_key: str
    target_key: str
    count: int


def _require_hf_datasets():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The Hugging Face datasets package is required.\n"
            "Install it with: python3 -m pip install 'nagi-sharpen[data]'"
        ) from exc
    return load_dataset


def _maybe_tqdm(iterable: Iterable[Any], total: int | None, desc: str) -> Iterable[Any]:
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit="img")


def _to_pil_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return ImageOps.exif_transpose(value)
    if isinstance(value, dict):
        raw_bytes = value.get("bytes")
        if raw_bytes is not None:
            return ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes)))
        raw_path = value.get("path")
        if raw_path:
            return ImageOps.exif_transpose(Image.open(raw_path))
    if isinstance(value, (str, Path)):
        return ImageOps.exif_transpose(Image.open(value))

    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and isinstance(value, np.ndarray):
        return Image.fromarray(value)

    raise TypeError(f"unsupported image value type: {type(value)!r}")


def _resolve_image_keys(example: dict[str, Any], source_key: str | None, target_key: str | None) -> tuple[str, str]:
    if source_key and target_key:
        if source_key not in example or target_key not in example:
            raise KeyError(f"keys not found in dataset row: {source_key!r}, {target_key!r}")
        return source_key, target_key

    candidates = (
        ("source", "target"),
        ("blur", "sharp"),
        ("blurry", "sharp"),
        ("input", "target"),
        ("defocus", "all_in_focus"),
    )
    for source_name, target_name in candidates:
        if source_name in example and target_name in example:
            return source_name, target_name

    keys = ", ".join(sorted(example))
    raise KeyError(f"could not infer image keys from dataset row. Available keys: {keys}")


def _load_split(
    repo: str,
    subset: str | None,
    split: str,
    cache_dir: Path | None,
    streaming: bool,
):
    load_dataset = _require_hf_datasets()
    kwargs: dict[str, Any] = {"split": split, "streaming": streaming}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if subset:
        return load_dataset(repo, subset, **kwargs)
    return load_dataset(repo, **kwargs)


def _dataset_len(dataset: Any) -> int | None:
    try:
        return len(dataset)
    except TypeError:
        return None


def _iter_rows(dataset: Any, limit: int | None) -> Iterable[tuple[int, dict[str, Any]]]:
    if hasattr(dataset, "__getitem__") and _dataset_len(dataset) is not None:
        length = _dataset_len(dataset) or 0
        count = min(length, limit) if limit is not None else length
        for index in range(count):
            yield index, dataset[index]
        return

    for index, row in enumerate(dataset):
        if limit is not None and index >= limit:
            break
        yield index, row


def export_hf_pair_split(
    *,
    dataset_name: str,
    repo: str,
    subset: str | None,
    split: str,
    output: Path,
    cache_dir: Path | None,
    streaming: bool,
    source_key: str | None,
    target_key: str | None,
    image_format: str,
    skip_existing: bool,
    limit: int | None,
    dry_run: bool,
) -> ExportSummary:
    dataset = _load_split(repo, subset, split, cache_dir=cache_dir, streaming=streaming)
    total = _dataset_len(dataset)
    if limit is not None and total is not None:
        total = min(total, limit)

    iterator = _iter_rows(dataset, limit)
    try:
        first_index, first_row = next(iterator)
    except StopIteration as exc:
        raise SystemExit(f"dataset split is empty: repo={repo} split={split}") from exc

    resolved_source_key, resolved_target_key = _resolve_image_keys(first_row, source_key, target_key)
    if dry_run:
        count_text = "unknown" if total is None else str(total)
        print(
            f"dataset={dataset_name} repo={repo} subset={subset or '-'} split={split} "
            f"rows={count_text} source_key={resolved_source_key} target_key={resolved_target_key}",
            flush=True,
        )
        return ExportSummary(
            dataset=dataset_name,
            repo=repo,
            subset=subset,
            split=split,
            output=str(output),
            source_key=resolved_source_key,
            target_key=resolved_target_key,
            count=0,
        )

    source_dir = output / split / "source"
    target_dir = output / split / "target"
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    pair_lines: list[str] = []
    count = 0

    def save_row(row_index: int, row: dict[str, Any]) -> None:
        nonlocal count
        suffix = image_format.lower().lstrip(".")
        stem = f"{row_index:06d}"
        source_path = source_dir / f"{stem}.{suffix}"
        target_path = target_dir / f"{stem}.{suffix}"
        if not skip_existing or not (source_path.exists() and target_path.exists()):
            source_image = _to_pil_image(row[resolved_source_key])
            target_image = _to_pil_image(row[resolved_target_key])
            source_image.save(source_path)
            target_image.save(target_path)
        pair_lines.append(f"{source_path.relative_to(output).as_posix()} {target_path.relative_to(output).as_posix()}")
        count += 1

    rows = chain([(first_index, first_row)], iterator)
    for row_index, row in _maybe_tqdm(rows, total=total, desc=f"{dataset_name}:{split}"):
        save_row(row_index, row)

    pairs_file = output / f"pairs_{split}.txt"
    pairs_file.write_text("\n".join(pair_lines) + "\n")
    summary = ExportSummary(
        dataset=dataset_name,
        repo=repo,
        subset=subset,
        split=split,
        output=str(output),
        source_key=resolved_source_key,
        target_key=resolved_target_key,
        count=count,
    )
    manifest_path = output / f"manifest_{split}.json"
    manifest_path.write_text(json.dumps(asdict(summary), indent=2) + "\n")
    print(f"wrote {count} pairs: {pairs_file}", flush=True)
    return summary


def _require_hf_hub():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "The Hugging Face Hub package is required.\n"
            "Install the pixi environment with: pixi install"
        ) from exc
    return hf_hub_download


def _normalize_dpdd_subset(subset: str | None) -> str:
    value = (subset or "combined").lower().strip()
    aliases = {"center": "combined", "c": "combined", "l": "left", "r": "right"}
    value = aliases.get(value, value)
    if value not in DPDD_VIEW_SUFFIX:
        raise ValueError(f"unknown DPDD subset/view: {subset!r}")
    return value


def _normalize_dpdd_split(split: str) -> str:
    value = split.lower().strip()
    aliases = {
        "train": "train",
        "training": "train",
        "val": "val",
        "valid": "val",
        "validation": "val",
        "test": "test",
        "testing": "test",
    }
    if value not in aliases:
        raise ValueError(f"unknown DPDD split: {split!r}")
    return aliases[value]


def _repo_image_path(raw_path: str) -> str:
    normalized = raw_path.replace("\\", "/")
    marker = "dd_dp_dataset_png/"
    if marker not in normalized:
        raise ValueError(f"unexpected DPDD image path in metadata: {raw_path!r}")
    return marker + normalized.split(marker, 1)[1]


def _load_dpdd_metadata(repo: str, subset: str, split: str, cache_dir: Path | None) -> list[dict[str, str]]:
    hf_hub_download = _require_hf_hub()
    metadata_name = f"config/{subset}/{split}/metadata.jsonl"
    metadata_path = hf_hub_download(
        repo_id=repo,
        filename=metadata_name,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    rows: list[dict[str, str]] = []
    with Path(metadata_path).open() as f:
        for raw in f:
            line = raw.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty DPDD metadata file: {metadata_name}")
    return rows


def _download_hf_file(
    *,
    repo: str,
    repo_file: str,
    cache_dir: Path | None,
    output_file: Path,
    skip_existing: bool,
) -> None:
    if skip_existing and output_file.exists():
        return
    hf_hub_download = _require_hf_hub()
    cached_file = hf_hub_download(
        repo_id=repo,
        filename=repo_file,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached_file, output_file)


def export_dpdd_hub_files_split(
    *,
    repo: str,
    subset: str | None,
    split: str,
    output: Path,
    cache_dir: Path | None,
    skip_existing: bool,
    limit: int | None,
    dry_run: bool,
) -> ExportSummary:
    normalized_subset = _normalize_dpdd_subset(subset)
    normalized_split = _normalize_dpdd_split(split)
    suffix = DPDD_VIEW_SUFFIX[normalized_subset]
    source_rows = _load_dpdd_metadata(repo, normalized_subset, normalized_split, cache_dir)
    if normalized_subset == "combined":
        target_rows = source_rows
    else:
        target_rows = _load_dpdd_metadata(repo, "combined", normalized_split, cache_dir)
    if len(source_rows) != len(target_rows):
        raise ValueError(
            f"DPDD metadata row mismatch for split={split!r}, subset={subset!r}: "
            f"{len(source_rows)} sources vs {len(target_rows)} targets"
        )

    rows = list(zip(source_rows, target_rows))
    if limit is not None:
        rows = rows[:limit]
    local_split = f"{normalized_split}_{suffix}"

    if dry_run:
        first_source, first_target = rows[0]
        first_source_file = _repo_image_path(first_source["source_file_name"])
        first_target_file = _repo_image_path(first_target["target_file_name"])
        print(
            f"dataset=DPDD repo={repo} subset={normalized_subset} split={normalized_split} "
            f"rows={len(rows)} layout={local_split}/source + {local_split}/target",
            flush=True,
        )
        print(f"first_source={first_source_file}", flush=True)
        print(f"first_target={first_target_file}", flush=True)
        return ExportSummary(
            dataset="DPDD",
            repo=repo,
            subset=normalized_subset,
            split=normalized_split,
            output=str(output),
            source_key="source_file_name",
            target_key="target_file_name",
            count=0,
        )

    source_dir = output / local_split / "source"
    target_dir = output / local_split / "target"
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    pair_lines: list[str] = []

    iterator = _maybe_tqdm(enumerate(rows), total=len(rows), desc=f"DPDD:{local_split}")
    for index, (source_row, target_row) in iterator:
        source_repo_file = _repo_image_path(source_row["source_file_name"])
        target_repo_file = _repo_image_path(target_row["target_file_name"])
        source_suffix = Path(source_repo_file).suffix or ".png"
        target_suffix = Path(target_repo_file).suffix or ".png"
        stem = f"{index:06d}"
        source_path = source_dir / f"{stem}{source_suffix}"
        target_path = target_dir / f"{stem}{target_suffix}"
        _download_hf_file(
            repo=repo,
            repo_file=source_repo_file,
            cache_dir=cache_dir,
            output_file=source_path,
            skip_existing=skip_existing,
        )
        _download_hf_file(
            repo=repo,
            repo_file=target_repo_file,
            cache_dir=cache_dir,
            output_file=target_path,
            skip_existing=skip_existing,
        )
        pair_lines.append(f"{source_path.relative_to(output).as_posix()} {target_path.relative_to(output).as_posix()}")

    pairs_file = output / f"pairs_{local_split}.txt"
    pairs_file.write_text("\n".join(pair_lines) + "\n")
    summary = ExportSummary(
        dataset="DPDD",
        repo=repo,
        subset=normalized_subset,
        split=normalized_split,
        output=str(output),
        source_key="source_file_name",
        target_key="target_file_name",
        count=len(rows),
    )
    manifest_path = output / f"manifest_{local_split}.json"
    manifest_path.write_text(json.dumps(asdict(summary), indent=2) + "\n")
    print(f"wrote {len(rows)} pairs: {pairs_file}", flush=True)
    return summary


def add_dpdd_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("output", type=Path, help="Folder to write DPDD source/target images into.")
    parser.add_argument("--repo", default=DEFAULT_DPDD_REPO, help="Hugging Face dataset repo.")
    parser.add_argument(
        "--method",
        choices=["hub-files", "datasets"],
        default="hub-files",
        help="hub-files downloads PNGs one by one with resumable HF cache. datasets uses load_dataset.",
    )
    parser.add_argument(
        "--subset",
        default="combined",
        choices=["combined", "left", "right"],
        help="DPDD view. combined is the standard paired defocus input; left/right reuse combined targets.",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory.")
    parser.add_argument("--streaming", action="store_true", help="datasets method only: stream records instead of creating a full local HF cache first.")
    parser.add_argument("--source-key", help="datasets method only: override blurry/input image column name.")
    parser.add_argument("--target-key", help="datasets method only: override sharp/target image column name.")
    parser.add_argument("--format", default="png", choices=["png", "jpg", "jpeg", "tiff"], help="datasets method only: output image format.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--limit", type=int, help="Export only the first N rows per split for a quick smoke test.")
    parser.add_argument("--dry-run", action="store_true", help="Load metadata and infer paths without writing images.")


def run_dpdd(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    if args.method == "hub-files":
        summaries = [
            export_dpdd_hub_files_split(
                repo=args.repo,
                subset=args.subset,
                split=split,
                output=args.output,
                cache_dir=args.cache_dir,
                skip_existing=args.skip_existing,
                limit=args.limit,
                dry_run=args.dry_run,
            )
            for split in args.splits
        ]
    else:
        summaries = [
            export_hf_pair_split(
                dataset_name="DPDD",
                repo=args.repo,
                subset=args.subset,
                split=split,
                output=args.output,
                cache_dir=args.cache_dir,
                streaming=args.streaming,
                source_key=args.source_key,
                target_key=args.target_key,
                image_format=args.format,
                skip_existing=args.skip_existing,
                limit=args.limit,
                dry_run=args.dry_run,
            )
            for split in args.splits
        ]
    if not args.dry_run:
        manifest_path = args.output / "manifest.json"
        manifest_path.write_text(json.dumps([asdict(summary) for summary in summaries], indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download/export public datasets for nagi_sharpen.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    dpdd_parser = subparsers.add_parser("dpdd", help="Export DPDD from a Hugging Face dataset mirror.")
    add_dpdd_arguments(dpdd_parser)
    args = parser.parse_args(argv)
    if args.command == "dpdd":
        run_dpdd(args)


if __name__ == "__main__":
    main()
