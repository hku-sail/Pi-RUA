#!/usr/bin/env python3
"""Export standardized 320x320 WebP benchmark thumbnails for public documentation.

Scans experiment output directories (``work_dirs/``) or local doctor output folders
for benchmark RGB snapshots, center-crops and resizes them to 320x320 WebP images
with stripped metadata, and verifies public-safety sanitization before writing into
``docs/assets/benchmarks/``.

Heavy image dependencies (Pillow) are imported lazily inside export helpers so
``--help`` and module inspection remain zero-dependency and instantaneous.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SIZE = 320
DEFAULT_QUALITY = 85
DEFAULT_MAX_KB = 256
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
KNOWN_BENCHMARKS: tuple[str, ...] = (
    "libero",
    "robotwin",
    "maniskill",
    "robocasa",
    "calvin",
    "habitat",
    "robodojo",
    "robolab",
)

_BENCHMARK_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_FORBIDDEN_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"bytedance\.net|byted\.org|sys-proxy|seed-code-router|ark-cn", re.IGNORECASE),
    re.compile(r"\b(?:cr|ark|modelhub)_[A-Za-z0-9_]+\b"),
    re.compile(r"/opt/tiger|/home/tiger|~/.config/"),
)

# Preferred RGB camera filename tokens when picking a representative frame.
_PREFERRED_FRAME_TOKENS: tuple[str, ...] = (
    "agentview",
    "head",
    "front",
    "overview",
    "third_person",
    "rgb",
    "color",
)
_DEPRIORITIZED_FRAME_TOKENS: tuple[str, ...] = (
    "depth",
    "mask",
    "seg",
    "wrist",
    "eye_in_hand",
    "overlay",
    "grid",
    "debug",
)


@dataclass(frozen=True)
class ExportRecord:
    benchmark: str
    source: Path
    output: Path
    size_px: tuple[int, int]
    size_bytes: int


def validate_benchmark_slug(name: str) -> str:
    """Validate that a benchmark slug is safe for filenames and free of internal identifiers."""
    slug = name.strip().lower()
    if not _BENCHMARK_SLUG_RE.match(slug):
        raise ValueError(
            f"Unsafe benchmark slug {name!r}; expected lowercase alphanumeric/hyphen/underscore (1-48 chars)."
        )
    for pattern in _FORBIDDEN_NAME_PATTERNS:
        if pattern.search(slug):
            raise ValueError(f"Benchmark slug {name!r} failed public-safety sanitization.")
    return slug


def _frame_priority(path: Path) -> tuple[int, int, str]:
    """Rank candidate RGB frames so clean primary third-person views are preferred."""
    lower = path.name.lower()
    score = 50
    for idx, token in enumerate(_PREFERRED_FRAME_TOKENS):
        if token in lower:
            score = min(score, idx)
    for token in _DEPRIORITIZED_FRAME_TOKENS:
        if token in lower:
            score += 40
    # Prefer shallower paths and deterministic alphabetical order on ties.
    return (score, len(path.parts), path.as_posix())


def _iter_candidate_images(root: Path) -> Iterable[Path]:
    if root.is_file():
        if root.suffix.lower() in IMAGE_SUFFIXES and not root.is_symlink():
            yield root
        return
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def select_representative_image(source: Path) -> Path | None:
    """Pick the best representative RGB image under a benchmark directory or file."""
    candidates = list(_iter_candidate_images(source))
    if not candidates:
        return None
    candidates.sort(key=_frame_priority)
    return candidates[0]


def discover_benchmark_sources(
    *,
    work_dirs: Path | None,
    doctor_dirs: Sequence[Path],
    explicit_sources: Sequence[tuple[str, Path]],
    benchmarks: Sequence[str],
) -> dict[str, Path]:
    """Resolve benchmark -> representative source image path."""
    resolved: dict[str, Path] = {}
    wanted = {validate_benchmark_slug(b) for b in benchmarks} if benchmarks else set(KNOWN_BENCHMARKS)

    # 1. Auto-discover from doctor output directories (e.g., <doctor_dir>/<benchmark>/...).
    for doctor_root in doctor_dirs:
        if not doctor_root.is_dir():
            continue
        for slug in sorted(wanted):
            if slug in resolved:
                continue
            candidate_dir = doctor_root / slug
            if candidate_dir.is_dir():
                img = select_representative_image(candidate_dir)
                if img is not None:
                    resolved[slug] = img

    # 2. Auto-discover from work_dirs/<benchmark>/...
    if work_dirs is not None and work_dirs.is_dir():
        for slug in sorted(wanted):
            if slug in resolved:
                continue
            candidate_dir = work_dirs / slug
            if candidate_dir.is_dir():
                img = select_representative_image(candidate_dir)
                if img is not None:
                    resolved[slug] = img

    # 3. Apply explicit --source <benchmark>=<path> overrides last.
    for raw_slug, path in explicit_sources:
        slug = validate_benchmark_slug(raw_slug)
        img = select_representative_image(path)
        if img is None:
            raise FileNotFoundError(f"No supported RGB image ({sorted(IMAGE_SUFFIXES)}) found at {path}")
        resolved[slug] = img

    return resolved


def _resolve_safe_output_path(output_dir: Path, slug: str) -> Path:
    base = output_dir.resolve()
    target = (base / f"{slug}.webp").resolve()
    if target.parent != base:
        raise ValueError(f"Refusing to write outside output directory: {target}")
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked output path: {target}")
    return target


def export_thumbnail(
    *,
    benchmark: str,
    source_image: Path,
    output_dir: Path,
    size: int = DEFAULT_SIZE,
    quality: int = DEFAULT_QUALITY,
    max_kb: int = DEFAULT_MAX_KB,
    dry_run: bool = False,
) -> ExportRecord:
    """Center-crop, resize, strip metadata, sanitize, and write one WebP thumbnail."""
    slug = validate_benchmark_slug(benchmark)
    if size <= 0:
        raise ValueError(f"Thumbnail size must be positive, got {size}")
    if not (1 <= quality <= 100):
        raise ValueError(f"WebP quality must be within [1, 100], got {quality}")
    if max_kb <= 0:
        raise ValueError(f"max_kb must be positive, got {max_kb}")

    output_path = _resolve_safe_output_path(output_dir, slug)
    if dry_run:
        return ExportRecord(
            benchmark=slug,
            source=source_image,
            output=output_path,
            size_px=(size, size),
            size_bytes=0,
        )

    # Lazy Pillow import so --help and module inspection need zero external packages.
    from PIL import Image, ImageOps

    with Image.open(source_image) as raw_img:
        rgb = raw_img.convert("RGB")
        fitted = ImageOps.fit(
            rgb,
            (size, size),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
        # Copy raw RGB pixel buffer into a fresh Image so EXIF/ICC/text metadata cannot leak.
        clean = Image.new("RGB", fitted.size)
        clean.putdata(list(fitted.getdata()))

    output_dir.mkdir(parents=True, exist_ok=True)
    clean.save(output_path, format="WEBP", quality=quality, method=6)

    # Post-write verification: dimensions, clean metadata, and size budget.
    size_bytes = output_path.stat().st_size
    if size_bytes > max_kb * 1024:
        output_path.unlink(missing_ok=True)
        raise ValueError(
            f"Exported thumbnail {output_path.name} ({size_bytes / 1024:.1f} KiB) "
            f"exceeds --max-kb={max_kb} KiB budget."
        )

    with Image.open(output_path) as verified:
        actual_size = verified.size
        if actual_size != (size, size):
            output_path.unlink(missing_ok=True)
            raise ValueError(
                f"Sanitization check failed for {output_path.name}: "
                f"expected {(size, size)}, got {actual_size}"
            )
        if verified.info.get("exif") or verified.info.get("xmp"):
            output_path.unlink(missing_ok=True)
            raise ValueError(f"Sanitization check failed: metadata remained in {output_path.name}")

    return ExportRecord(
        benchmark=slug,
        source=source_image,
        output=output_path,
        size_px=actual_size,
        size_bytes=size_bytes,
    )


def _parse_explicit_source(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f"Invalid --source value {raw!r}; expected '<benchmark>=<image_or_dir_path>'."
        )
    slug, path_str = raw.split("=", 1)
    return validate_benchmark_slug(slug), Path(path_str).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="capture_gallery.py",
        description=(
            "Export standardized 320x320 metadata-free WebP benchmark thumbnails "
            "from work_dirs/ or doctor output directories into docs/assets/benchmarks/."
        ),
    )
    parser.add_argument(
        "--work-dirs",
        type=Path,
        default=Path("work_dirs"),
        help="Workspace work_dirs root to scan for benchmark RGB frames (default: work_dirs).",
    )
    parser.add_argument(
        "--doctor-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional doctor output directory to scan before work_dirs (repeatable).",
    )
    parser.add_argument(
        "--source",
        type=_parse_explicit_source,
        action="append",
        default=[],
        metavar="BENCHMARK=PATH",
        help="Explicit benchmark image file or directory override (repeatable).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=list(KNOWN_BENCHMARKS),
        help="Benchmark slugs to collect during auto-discovery.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/assets/benchmarks"),
        help="Destination directory for WebP thumbnails (default: docs/assets/benchmarks).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help=f"Square output thumbnail edge length in pixels (default: {DEFAULT_SIZE}).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=DEFAULT_QUALITY,
        help=f"WebP compression quality 1-100 (default: {DEFAULT_QUALITY}).",
    )
    parser.add_argument(
        "--max-kb",
        type=int,
        default=DEFAULT_MAX_KB,
        help=f"Maximum allowed output thumbnail size in KiB (default: {DEFAULT_MAX_KB}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and print planned thumbnail exports without writing files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    discovered = discover_benchmark_sources(
        work_dirs=args.work_dirs,
        doctor_dirs=args.doctor_dir,
        explicit_sources=args.source,
        benchmarks=args.benchmarks,
    )
    if not discovered:
        print(
            "No benchmark RGB frames discovered. Pass --source <benchmark>=<path> "
            "or point --work-dirs / --doctor-dir at a populated output folder.",
            file=sys.stderr,
        )
        return 1

    records: list[ExportRecord] = []
    for slug in sorted(discovered):
        record = export_thumbnail(
            benchmark=slug,
            source_image=discovered[slug],
            output_dir=args.output_dir,
            size=args.size,
            quality=args.quality,
            max_kb=args.max_kb,
            dry_run=args.dry_run,
        )
        records.append(record)
        mode_tag = "[dry-run]" if args.dry_run else f"[{record.size_bytes / 1024:.1f} KiB]"
        print(f"{mode_tag} {record.benchmark}: {record.output} ({record.size_px[0]}x{record.size_px[1]})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
