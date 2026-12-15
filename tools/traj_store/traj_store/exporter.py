"""Training dataset exporter: OpenAI Multimodal Messages, ms-swift, Qwen3 SFT, and ATIF directories."""

from __future__ import annotations

import json
import warnings as _warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from traj_store.atif_io import _write_atif_dir_to_target, load_atif_directory_bundle
from traj_store.config import atomic_write_bytes, atomic_write_json, utc_now_iso
from traj_store.exporters import (
    EXPORTER_REGISTRY,
    EpisodeExporter,
    ExportError,
    ExportFormat,
    ExportOptions,
    ExportReport,
    ExportToolsConflictError,
    ImageExportMode,
    ImagePathMode,
    Qwen3SftExporter,
    convert_bundle_to_ms_swift,
    convert_bundle_to_openai_messages,
    convert_bundle_to_qwen3_sft,
    effective_image_path_mode,
    get_exporter,
)
from traj_store.exporters.qwen3_sft import _load_optional_tokenizer
from traj_store.storage.parquet_store import EpisodeBundle, TrajectoryReader


@dataclass(frozen=True)
class _EpisodeCandidate:
    episode_key: str
    scalars: dict[str, Any]
    loader: Callable[[], EpisodeBundle]


def _convert_bundle_to_openai_messages(
    bundle: EpisodeBundle,
    *,
    image_mode: ImageExportMode = "files",
    images_out_dir: Path,
    written_images: set[tuple[str, str]] | None = None,
    image_path_mode: ImagePathMode = "relative",
) -> dict[str, Any]:
    """Deprecated alias for `convert_bundle_to_openai_messages` (retained until v0.2.0)."""
    _warnings.warn(
        "traj_store.exporter._convert_bundle_to_openai_messages is deprecated; "
        "use traj_store.exporter.convert_bundle_to_openai_messages instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_bundle_to_openai_messages(
        bundle,
        image_mode=image_mode,
        image_path_mode=image_path_mode,
        images_out_dir=images_out_dir,
        written_images=written_images,
    )


def _iter_store_candidates(
    store_root: Path,
    open_readers: list[TrajectoryReader],
) -> list[_EpisodeCandidate]:
    """Lazily enumerate episodes using metadata only (avoids eager PNG loading before filtering)."""
    if (store_root / "data" / "CURRENT").is_file():
        reader = TrajectoryReader(store_root)
        open_readers.append(reader)
        candidates: list[_EpisodeCandidate] = []
        for row in reader.list_episodes():
            ep_key = str(row["episode_key"])
            candidates.append(
                _EpisodeCandidate(
                    episode_key=ep_key,
                    scalars=dict(row),
                    loader=lambda k=ep_key, r=reader: r.get_episode(k, include_media=True),
                )
            )
        return candidates
    if (store_root / "atif").is_dir():
        candidates = []
        for ep_dir in sorted(
            p for p in (store_root / "atif").iterdir() if p.is_dir() and not p.is_symlink()
        ):
            if ep_dir.name.startswith("."):
                continue
            meta_bundle = load_atif_directory_bundle(ep_dir, include_media=False)
            candidates.append(
                _EpisodeCandidate(
                    episode_key=meta_bundle.episode_key,
                    scalars=dict(meta_bundle.scalars),
                    loader=lambda d=ep_dir: load_atif_directory_bundle(d, include_media=True),
                )
            )
        return candidates
    raise FileNotFoundError(
        f"Store {store_root} has neither a Parquet container (data/CURRENT) nor an ATIF directory (atif/)"
    )


def _filter_candidates(
    candidates: list[_EpisodeCandidate],
    opts: ExportOptions,
) -> tuple[list[_EpisodeCandidate], dict[str, str]]:
    selected: list[_EpisodeCandidate] = []
    skipped: dict[str, str] = {}
    for cand in candidates:
        s = cand.scalars
        if not opts.allow_oracle_assisted and bool(s.get("oracle_assisted", False)):
            skipped[cand.episode_key] = "oracle_assisted"
            continue
        if opts.only_trainable and not bool(s.get("trainable", False)):
            skipped[cand.episode_key] = "not_trainable"
            continue
        if opts.only_success and s.get("task_success") is not True:
            skipped[cand.episode_key] = "not_success"
            continue
        selected.append(cand)
    return selected, skipped


def _validate_tools_consistency(
    selected_candidates: list[_EpisodeCandidate],
    *,
    require_same_tools_sha256: bool,
) -> str | None:
    tools_shas = {str(c.scalars.get("effective_tools_sha256") or "") for c in selected_candidates}
    if require_same_tools_sha256:
        if "" in tools_shas:
            missing_keys = [
                c.episode_key
                for c in selected_candidates
                if not c.scalars.get("effective_tools_sha256")
            ]
            raise ExportToolsConflictError(
                f"Cannot verify tools consistency: selected episodes lack effective_tools_sha256: "
                f"{missing_keys}"
            )
        if len(tools_shas) > 1:
            raise ExportToolsConflictError(
                f"Refusing to mix incompatible effective_tools_sha256 values across exported dataset: "
                f"{sorted(tools_shas)}"
            )
    non_empty_shas = {s for s in tools_shas if s}
    return next(iter(non_empty_shas)) if len(non_empty_shas) == 1 else None


def _export_atif_dir_samples(
    selected_candidates: list[_EpisodeCandidate],
    out: Path,
) -> tuple[int, int]:
    exported = 0
    for cand in selected_candidates:
        bundle = cand.loader()
        _write_atif_dir_to_target(
            episode_key=bundle.episode_key,
            episode_file_key=bundle.episode_file_key,
            trajectory=bundle.trajectory,
            media_blobs=bundle.media_blobs or [],
            target_dir=out / bundle.episode_file_key,
            lock_path=None,
            overwrite=True,
            exchanges=bundle.exchanges,
            image_observations=bundle.image_observations,
        )
        exported += 1
    return exported, exported


def _export_jsonl_samples(
    selected_candidates: list[_EpisodeCandidate],
    out: Path,
    opts: ExportOptions,
    skipped: dict[str, str],
    warnings: list[str],
) -> tuple[int, int, Path]:
    exporter: EpisodeExporter
    if opts.fmt == "qwen3_sft" and opts.tokenizer_json is not None:
        exporter = Qwen3SftExporter(tokenizer=_load_optional_tokenizer(opts.tokenizer_json))
    else:
        exporter = get_exporter(opts.fmt)

    written_images: set[tuple[str, str]] = set()
    lines: list[str] = []
    exported_episodes = 0
    exported_samples = 0

    for cand in selected_candidates:
        bundle = cand.loader()
        try:
            samples = exporter.convert_bundle(
                bundle,
                output_dir=out,
                options=opts,
                written_images=written_images,
            )
        except ExportError as exc:
            skipped[cand.episode_key] = f"export_skipped:{exc}"
            warnings.append(f"Skipped {cand.episode_key}: {exc}")
            continue
        if not samples:
            skipped[cand.episode_key] = "export_skipped:no_samples"
            continue
        for sample in samples:
            lines.append(json.dumps(sample, ensure_ascii=False, separators=(",", ":")))
        exported_episodes += 1
        exported_samples += len(samples)

    dataset_path = out / "dataset.jsonl"
    atomic_write_bytes(
        dataset_path,
        ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"),
    )
    return exported_episodes, exported_samples, dataset_path


def export_dataset(
    store_roots: Sequence[Path | str],
    output_dir: Path | str,
    *,
    fmt: ExportFormat = "openai_messages",
    only_success: bool = False,
    only_trainable: bool = True,
    require_same_tools_sha256: bool = True,
    allow_oracle_assisted: bool = False,
    image_mode: ImageExportMode = "files",
    image_path_mode: ImagePathMode = "relative",
    max_seq_tokens: int | None = None,
    vision_patch_factor: int = 28,
    image_max_pixels: int = 602112,
    reasoning_effort: Literal["xhigh", "medium", "low", "none"] = "medium",
    thinking_mode: Literal["preserve", "strip"] = "preserve",
    require_reasoning: bool = False,
    allow_partial: bool = True,
    max_images: int | None = None,
    max_chars: int | None = None,
    tokenizer_json: Path | str | None = None,
    options: ExportOptions | None = None,
) -> ExportReport:
    """Export filtered episodes from one or more stores to OpenAI Messages, ms-swift, Qwen3 SFT, or ATIF directories."""
    opts = (
        options
        if options is not None
        else ExportOptions(
            fmt=fmt,
            only_success=only_success,
            only_trainable=only_trainable,
            require_same_tools_sha256=require_same_tools_sha256,
            allow_oracle_assisted=allow_oracle_assisted,
            image_mode=image_mode,
            image_path_mode=image_path_mode,
            max_seq_tokens=max_seq_tokens,
            vision_patch_factor=vision_patch_factor,
            image_max_pixels=image_max_pixels,
            reasoning_effort=reasoning_effort,
            thinking_mode=thinking_mode,
            require_reasoning=require_reasoning,
            allow_partial=allow_partial,
            max_images=max_images,
            max_chars=max_chars,
            tokenizer_json=tokenizer_json,
        )
    )
    if opts.fmt not in {"openai_messages", "ms_swift", "atif_dir", "qwen3_sft"}:
        raise ExportError(f"Unsupported export format: {opts.fmt!r}")
    if opts.image_mode not in {"files", "base64"}:
        raise ExportError(f"Unsupported image_mode: {opts.image_mode!r}")
    if opts.image_path_mode not in {"relative", "absolute", "base64"}:
        raise ExportError(f"Unsupported image_path_mode: {opts.image_path_mode!r}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    open_readers: list[TrajectoryReader] = []
    try:
        candidates: list[_EpisodeCandidate] = []
        seen_keys: set[str] = set()
        warnings: list[str] = []

        for sr in store_roots:
            for cand in _iter_store_candidates(Path(sr), open_readers):
                if cand.episode_key in seen_keys:
                    warnings.append(
                        f"Duplicate episode_key across store_roots skipped: {cand.episode_key}"
                    )
                    continue
                seen_keys.add(cand.episode_key)
                candidates.append(cand)

        selected_candidates, skipped = _filter_candidates(candidates, opts)
        common_tools_sha = _validate_tools_consistency(
            selected_candidates,
            require_same_tools_sha256=opts.require_same_tools_sha256,
        )

        dataset_path: Path | None = None
        if opts.fmt == "atif_dir":
            exported_episodes, exported_samples = _export_atif_dir_samples(selected_candidates, out)
        else:
            exported_episodes, exported_samples, dataset_path = _export_jsonl_samples(
                selected_candidates, out, opts, skipped, warnings
            )
    finally:
        for reader in open_readers:
            reader.close()

    eff_path_mode = effective_image_path_mode(
        image_mode=opts.image_mode, image_path_mode=opts.image_path_mode
    )
    manifest_path = out / "export_manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "format": opts.fmt,
            "image_mode": opts.image_mode,
            "image_path_mode": eff_path_mode,
            "max_seq_tokens": opts.max_seq_tokens,
            "vision_patch_factor": opts.vision_patch_factor,
            "created_at_utc": utc_now_iso(),
            "store_roots": [str(Path(sr)) for sr in store_roots],
            "only_success": opts.only_success,
            "only_trainable": opts.only_trainable,
            "require_same_tools_sha256": opts.require_same_tools_sha256,
            "allow_oracle_assisted": opts.allow_oracle_assisted,
            "effective_tools_sha256": common_tools_sha,
            "exported_episodes": exported_episodes,
            "exported_samples": exported_samples,
            "skipped_count": len(skipped),
            "skipped_episodes": skipped,
            "dataset_file": dataset_path.name if dataset_path is not None else None,
            "warnings": warnings,
        },
    )

    return ExportReport(
        output_dir=out,
        fmt=opts.fmt,
        exported_episodes=exported_episodes,
        exported_samples=exported_samples,
        skipped_episodes=skipped,
        effective_tools_sha256=common_tools_sha,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
        warnings=warnings,
    )


__all__ = [
    "EXPORTER_REGISTRY",
    "EpisodeExporter",
    "ExportError",
    "ExportFormat",
    "ExportOptions",
    "ExportReport",
    "ExportToolsConflictError",
    "ImageExportMode",
    "ImagePathMode",
    "_convert_bundle_to_openai_messages",
    "convert_bundle_to_ms_swift",
    "convert_bundle_to_openai_messages",
    "convert_bundle_to_qwen3_sft",
    "export_dataset",
    "get_exporter",
]
