"""Unit tests for core/types.py and core/canonical.py (D1 Deliverables 1 & 2)."""

from __future__ import annotations

import ast
import json
import unittest
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, Field, PydanticSchemaGenerationError, ValidationError, field_serializer

from pi_rua.core.canonical import CanonicalModel, canonical_harness_dict, lossless_harness_dict
from pi_rua.core.harness_spec import (
    EffectiveCapabilities,
    EffectiveHarness,
    FrozenHarnessBundle,
    HarnessSpec,
    ResolvedHarness,
)
from pi_rua.core.types import (
    CanonicalMeta,
    FrozenAnyMap,
    FrozenSizeMap,
    FrozenStrMap,
    NonBoolFloat,
    NonBoolInt,
    StrictModel,
    StrictNonNegFloat,
    StrictNonNegInt,
    StrictPositiveFloat,
    StrictPositiveInt,
    freeze_value,
    is_bool_like,
    is_real_number,
    thaw_value,
)


class _NumericModel(StrictModel):
    n_int: NonBoolInt = 1
    n_float: NonBoolFloat = 1.5
    pos_int: StrictPositiveInt = 1
    nonneg_int: StrictNonNegInt = 0
    pos_float: StrictPositiveFloat = 0.5
    nonneg_float: StrictNonNegFloat = 0.0


class _FrozenMapModel(StrictModel):
    sizes: FrozenSizeMap = Field(default_factory=dict)  # type: ignore[arg-type]
    labels: FrozenStrMap = Field(default_factory=dict)  # type: ignore[arg-type]
    meta: FrozenAnyMap = Field(default_factory=dict)  # type: ignore[arg-type]


class _CollapsibleTool(CanonicalModel):
    canonical_collapse_to_bool = True
    enabled: bool = True
    extra_flag: bool = False


class _CanonicalSample(CanonicalModel):
    required_name: str = "demo"
    omit_default_int: int = Field(default=5)
    tool: _CollapsibleTool = Field(default_factory=_CollapsibleTool)


class _CanonicalAnnotatedSample(CanonicalModel):
    keep_me: str = "x"
    omit_me: int = 0
    tool: _CollapsibleTool = Field(default_factory=_CollapsibleTool)


class _AnnotatedCanonicalModel(CanonicalModel):
    keep_me: str = "x"
    omit_me: Annotated[int, CanonicalMeta(omit_if_default=True)] = 0
    conditional: Annotated[str | None, CanonicalMeta(omit_when=lambda m: m.conditional == "auto")] = "auto"
    tool: _CollapsibleTool = Field(default_factory=_CollapsibleTool)


class CoreTypesAndCanonicalTests(unittest.TestCase):
    def test_non_bool_numeric_types_reject_python_and_numpy_bools_and_preserve_json_schema(self) -> None:
        m = _NumericModel(
            n_int=-3,
            n_float=-2.5,
            pos_int=2,
            nonneg_int=0,
            pos_float=0.1,
            nonneg_float=0.0,
        )
        self.assertEqual(m.n_int, -3)
        self.assertEqual(m.pos_float, 0.1)

        # Python bools rejected on every field; float fields report "not valid numbers" (never "integers").
        for field_name in ("n_int", "pos_int", "nonneg_int"):
            for bad in (True, False):
                with self.assertRaises(ValidationError) as ctx:
                    _NumericModel(**{field_name: bad})  # type: ignore[arg-type]
                self.assertIn("not valid integers", str(ctx.exception))

        for field_name in ("n_float", "pos_float", "nonneg_float"):
            for bad in (True, False):
                with self.assertRaises(ValidationError) as ctx:
                    _NumericModel(**{field_name: bad})  # type: ignore[arg-type]
                msg = str(ctx.exception)
                self.assertIn("not valid numbers", msg)
                self.assertNotIn("not valid integers", msg)

        # NumPy scalar bools (both 1.x bool_ and 2.x bool) rejected without importing numpy in core/types.py.
        try:
            import numpy as np

            self.assertTrue(is_bool_like(np.bool_(True)))
            self.assertFalse(is_real_number(np.bool_(True)))
            with self.assertRaises(ValidationError):
                _NumericModel(pos_int=np.bool_(True))  # type: ignore[arg-type]
            with self.assertRaises(ValidationError):
                _NumericModel(pos_float=np.bool_(True))  # type: ignore[arg-type]
        except ImportError:
            pass

        # Bounds preserved in JSON schema (Field before BeforeValidator ordering).
        schema = _NumericModel.model_json_schema()
        props = schema["properties"]
        self.assertEqual(props["pos_int"].get("exclusiveMinimum"), 0)
        self.assertEqual(props["nonneg_int"].get("minimum"), 0)
        self.assertEqual(props["pos_float"].get("exclusiveMinimum"), 0)
        self.assertEqual(props["nonneg_float"].get("minimum"), 0)

    def test_strict_model_disallows_arbitrary_types_and_freezes_maps(self) -> None:
        self.assertNotEqual(StrictModel.model_config.get("arbitrary_types_allowed"), True)

        class _ArbitraryOpaque:
            pass

        with self.assertRaises(PydanticSchemaGenerationError):

            class _BadModel(StrictModel):
                opaque: _ArbitraryOpaque

        fm = _FrozenMapModel(
            sizes={"cam": (256, 256)},  # type: ignore[arg-type]
            labels={"k": "v"},  # type: ignore[arg-type]
            meta={"nested": {"a": [1, 2]}},  # type: ignore[arg-type]
        )
        self.assertIsInstance(fm.sizes, MappingProxyType)
        self.assertIsInstance(fm.labels, MappingProxyType)
        self.assertIsInstance(fm.meta, MappingProxyType)
        with self.assertRaises(TypeError):
            fm.labels["k"] = "mutated"  # type: ignore[index]
        dumped = fm.model_dump(mode="json")
        self.assertEqual(dumped["sizes"], {"cam": [256, 256]})
        self.assertEqual(dumped["meta"], {"nested": {"a": [1, 2]}})
        self.assertIn("sizes", _FrozenMapModel.model_json_schema()["properties"])

    def test_canonical_vs_lossless_projection_and_zero_model_serializers_in_core(self) -> None:
        default_inst = _AnnotatedCanonicalModel()
        self.assertEqual(
            canonical_harness_dict(default_inst),
            {"keep_me": "x", "tool": True},
        )
        self.assertEqual(
            lossless_harness_dict(default_inst),
            {
                "keep_me": "x",
                "omit_me": 0,
                "conditional": "auto",
                "tool": {"enabled": True, "extra_flag": False},
            },
        )
        non_default = _AnnotatedCanonicalModel(
            omit_me=7,
            conditional="custom",
            tool=_CollapsibleTool(enabled=True, extra_flag=True),
        )
        self.assertEqual(
            canonical_harness_dict(non_default),
            {
                "keep_me": "x",
                "omit_me": 7,
                "conditional": "custom",
                "tool": {"enabled": True, "extra_flag": True},
            },
        )
        self.assertEqual(non_default.model_dump_full(), lossless_harness_dict(non_default))

        # AST gate: zero @model_serializer decorators anywhere in src/pi_rua/core/.
        core_dir = Path(__file__).resolve().parents[3] / "src" / "pi_rua" / "core"
        serializer_hits: list[str] = []
        for py_file in sorted(core_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in node.decorator_list:
                        dec_name = ""
                        if isinstance(dec, ast.Name):
                            dec_name = dec.id
                        elif isinstance(dec, ast.Attribute):
                            dec_name = dec.attr
                        elif isinstance(dec, ast.Call):
                            if isinstance(dec.func, ast.Name):
                                dec_name = dec.func.id
                            elif isinstance(dec.func, ast.Attribute):
                                dec_name = dec.func.attr
                        if dec_name == "model_serializer":
                            serializer_hits.append(f"{py_file.name}:{node.lineno}")
        self.assertEqual(serializer_hits, [], f"Unexpected @model_serializer in core/: {serializer_hits}")

    def test_types_hardening_nan_inf_bigint_freeze_thaw_size_map_and_json_schema(self) -> None:
        # R1 #18: NonBoolFloat rejects NaN and Inf (both float and string forms).
        for bad_float in (float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"):
            with self.assertRaises(ValidationError):
                _NumericModel(n_float=bad_float)  # type: ignore[arg-type]

        # R1 #19: is_real_number handles huge ints without OverflowError.
        self.assertTrue(is_real_number(10**400))
        self.assertFalse(is_real_number(float("nan")))
        self.assertFalse(is_real_number(float("inf")))

        # R1 #19: freeze_value freezes set -> frozenset and bytearray -> bytes; thaw_value recurses lists.
        frozen = freeze_value({"s": {1, 2}, "b": bytearray(b"abc"), "nested": [{"k": [3, 4]}]})
        self.assertIsInstance(frozen["s"], frozenset)
        self.assertEqual(frozen["s"], frozenset({1, 2}))
        self.assertIsInstance(frozen["b"], bytes)
        self.assertEqual(frozen["b"], b"abc")
        thawed = thaw_value([MappingProxyType({"a": (1, [MappingProxyType({"b": (2,)})])})])
        self.assertEqual(thawed, [{"a": [1, [{"b": [2]}]]}])

        # R1 #19: _freeze_size_map requires strict non-bool int (rejects floats & strings).
        for bad_size in ({"cam": (256.9, 256)}, {"cam": ("256", 256)}, {"cam": (True, 256)}):
            with self.assertRaises(ValidationError):
                _FrozenMapModel(sizes=bad_size)  # type: ignore[arg-type]

        # R1 #19: _FrozenMapPydanticAnnotation JSON schema uses self._json_schema_target.
        schema = _FrozenMapModel.model_json_schema()
        sizes_prop = schema["properties"]["sizes"]
        labels_prop = schema["properties"]["labels"]
        self.assertEqual(labels_prop.get("additionalProperties"), {"type": "string"})
        self.assertIn("additionalProperties", sizes_prop)
        self.assertEqual(sizes_prop["additionalProperties"].get("type"), "array")

    def test_canonical_model_dump_json_exclude_flags_dict_exclude_enum_set_and_capabilities(self) -> None:
        # R1 #7: model_dump_json emits canonical JSON matching model_dump(mode="json").
        default_inst = _AnnotatedCanonicalModel()
        self.assertEqual(
            json.loads(default_inst.model_dump_json()),
            default_inst.model_dump(mode="json"),
        )
        self.assertEqual(
            json.loads(default_inst.model_dump_json(canonical=False)),
            default_inst.model_dump_full(mode="json"),
        )

        # R1 #7: exclude_none / exclude_unset / exclude_defaults preserve canonical projection.
        with_none = _AnnotatedCanonicalModel(conditional=None)
        dumped_no_none = with_none.model_dump(exclude_none=True)
        self.assertEqual(dumped_no_none, {"keep_me": "x", "tool": True})
        self.assertEqual(
            json.loads(with_none.model_dump_json(exclude_none=True)),
            {"keep_me": "x", "tool": True},
        )
        dumped_unset = _AnnotatedCanonicalModel(omit_me=9).model_dump(exclude_unset=True)
        self.assertEqual(dumped_unset, {"omit_me": 9})
        dumped_no_defaults = _AnnotatedCanonicalModel(omit_me=9).model_dump(exclude_defaults=True)
        self.assertEqual(dumped_no_defaults, {"omit_me": 9})

        # R1 #15: Dict-form exclude={"field": False} must not crash with TypeError.
        non_default = _AnnotatedCanonicalModel(
            omit_me=7,
            conditional="custom",
            tool=_CollapsibleTool(enabled=True, extra_flag=True),
        )
        self.assertEqual(
            canonical_harness_dict(non_default, exclude={"tool": False, "conditional": True}),
            {"keep_me": "x", "omit_me": 7, "tool": {"enabled": True, "extra_flag": True}},
        )
        self.assertEqual(
            lossless_harness_dict(non_default, exclude={"tool": False, "conditional": True}),
            {"keep_me": "x", "omit_me": 7, "tool": {"enabled": True, "extra_flag": True}},
        )

        # R1 #16: Enum, set/frozenset in mode="json", non-CanonicalModel BaseModel field_serializer,
        # and EffectiveCapabilities.model_dump(mode="python")["camera_image_sizes_hw"] preserves list values.
        class _Color(Enum):
            RED = "red"

        class _ExternalModel(BaseModel):
            tag: str = "raw"

            @field_serializer("tag")
            def _ser_tag(self, v: str) -> str:
                return f"ser:{v}"

        class _HostCanonical(CanonicalModel):
            color: _Color = _Color.RED
            items: frozenset[str] = frozenset({"a"})
            ext: _ExternalModel = Field(default_factory=_ExternalModel)

        host_json = canonical_harness_dict(_HostCanonical(), mode="json")
        self.assertEqual(host_json["color"], "red")
        self.assertEqual(host_json["items"], ["a"])
        self.assertEqual(host_json["ext"], {"tag": "ser:raw"})
        self.assertEqual(
            lossless_harness_dict(_HostCanonical(), mode="json"),
            {"color": "red", "items": ["a"], "ext": {"tag": "ser:raw"}},
        )

        caps = EffectiveCapabilities(cameras=("front",), camera_image_sizes_hw={"front": (256, 320)})  # type: ignore[arg-type]
        caps_py = caps.model_dump(mode="python")
        self.assertIsInstance(caps_py["camera_image_sizes_hw"]["front"], list)
        self.assertEqual(caps_py["camera_image_sizes_hw"]["front"], [256, 320])

        # R1 #2: Top-level Harness v2 models generate JSON Schema cleanly (ToolConfigRegistry supported).
        for model_cls in (HarnessSpec, ResolvedHarness, FrozenHarnessBundle, EffectiveHarness):
            generated = model_cls.model_json_schema()
            self.assertEqual(generated.get("type"), "object")


if __name__ == "__main__":
    unittest.main()
