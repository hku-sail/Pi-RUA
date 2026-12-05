"""Declarative Pydantic v2 validation for optional `trajectory_store` YAML configuration."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

TrajectoryOutputKind = Literal["raw", "atif"]
AtifContainerKind = Literal["parquet", "directory"]


def _require_strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {value!r}")
    return value


def _require_strict_int(value: Any, field_name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field_name} must be >= {minimum}, got {value!r}")
    return value


def _require_finite_number(value: Any, field_name: str, *, strict_positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    if strict_positive and value <= 0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}")
    if not strict_positive and value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}")
    return float(value)


class TrajectoryStoreParquetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shard_size: int = 100
    row_group_rows: int = 1
    max_row_group_mb: int = 64

    @field_validator("shard_size", "row_group_rows", "max_row_group_mb", mode="before")
    @classmethod
    def _validate_positive_ints(cls, value: Any, info: Any) -> int:
        return _require_strict_int(value, f"trajectory_store.atif.parquet.{info.field_name}", minimum=1)


class TrajectoryStoreAtifConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    container: AtifContainerKind = "parquet"
    parquet: TrajectoryStoreParquetConfig = Field(default_factory=TrajectoryStoreParquetConfig)

    @field_validator("container", mode="before")
    @classmethod
    def _validate_container(cls, value: Any) -> str:
        cont = str(value)
        if cont not in ("parquet", "directory"):
            raise ValueError(f"trajectory_store.atif.container must be one of ['directory', 'parquet'], got {cont!r}")
        return cont


class TrajectoryStoreConfig(BaseModel):
    """Declarative configuration contract for online trajectory_store archiving."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    outputs: list[TrajectoryOutputKind] = Field(default_factory=lambda: ["raw", "atif"])
    required_outputs: list[str] | None = None
    atif: TrajectoryStoreAtifConfig = Field(default_factory=TrajectoryStoreAtifConfig)
    video: bool = True
    compact_on_finish: bool = True
    use_pack_worker: bool = True
    pack_timeout_s: float = 300.0
    lock_timeout_s: float = 30.0

    @field_validator("enabled", "video", "compact_on_finish", "use_pack_worker", mode="before")
    @classmethod
    def _validate_booleans(cls, value: Any, info: Any) -> bool:
        return _require_strict_bool(value, f"trajectory_store.{info.field_name}")

    @field_validator("outputs", mode="before")
    @classmethod
    def _validate_outputs(cls, value: Any) -> list[str]:
        if not isinstance(value, list) or not value or not all(isinstance(o, str) for o in value):
            raise ValueError("trajectory_store.outputs must be a non-empty list of strings")
        if len(value) != len(set(value)):
            raise ValueError(f"trajectory_store.outputs must not contain duplicates: {value!r}")
        invalid = set(value) - {"raw", "atif"}
        if invalid:
            raise ValueError(
                f"trajectory_store.outputs contains unsupported values {sorted(invalid)}; allowed: ['atif', 'raw']"
            )
        return list(value)

    @field_validator("required_outputs", mode="before")
    @classmethod
    def _validate_required_outputs(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if not isinstance(value, list) or not value or not all(isinstance(o, str) for o in value):
            raise ValueError("trajectory_store.required_outputs must be a non-empty list of strings")
        if len(value) != len(set(value)):
            raise ValueError(f"trajectory_store.required_outputs must not contain duplicates: {value!r}")
        return list(value)

    @field_validator("pack_timeout_s", mode="before")
    @classmethod
    def _validate_pack_timeout(cls, value: Any) -> float:
        return _require_finite_number(value, "trajectory_store.pack_timeout_s", strict_positive=True)

    @field_validator("lock_timeout_s", mode="before")
    @classmethod
    def _validate_lock_timeout(cls, value: Any) -> float:
        return _require_finite_number(value, "trajectory_store.lock_timeout_s", strict_positive=False)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> TrajectoryStoreConfig:
        if self.required_outputs is None:
            self.required_outputs = ["raw"] if "raw" in self.outputs else list(self.outputs)
        if not set(self.required_outputs).issubset(set(self.outputs)):
            raise ValueError(
                f"trajectory_store.required_outputs ({self.required_outputs}) must be a subset of "
                f"trajectory_store.outputs ({self.outputs})"
            )
        return self


def default_trajectory_store_config() -> dict[str, Any]:
    return TrajectoryStoreConfig().model_dump(mode="python")


def parse_trajectory_store_config(raw_cfg: Any) -> dict[str, Any]:
    """Validate and normalize optional `trajectory_store` YAML configuration."""
    if raw_cfg is None:
        return default_trajectory_store_config()
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"trajectory_store must be a YAML mapping, got {type(raw_cfg).__name__}")
    try:
        return TrajectoryStoreConfig.model_validate(raw_cfg).model_dump(mode="python")
    except ValidationError as exc:
        extra_keys = [
            ".".join(str(part) for part in err.get("loc", ()))
            for err in exc.errors()
            if err.get("type") == "extra_forbidden"
        ]
        if extra_keys:
            raise ValueError(f"trajectory_store contains unknown keys: {sorted(extra_keys)}") from exc
        raise
