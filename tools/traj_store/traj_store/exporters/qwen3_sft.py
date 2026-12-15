"""Qwen3-VL / Qwen3.8-27B VeOmni `qwen3_5_multimodal_chat` SFT exporter.

Consolidates VeOmni XML tool rendering (`# Tools` / `<tool_call>` / `<tool_response>`),
`smart_resize` vision token accounting, sequence token budget filtering, and portable
relative image path emission (`image_path_mode="relative"` by default).
"""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from traj_store.exporters.base import (
    ExportError,
    ExportFormat,
    ExportOptions,
    ImagePathMode,
    effective_image_path_mode,
)
from traj_store.exporters.openai_messages import convert_bundle_to_openai_messages
from traj_store.models import EpisodeBundle, MediaBlob

SOURCE_NAME = "qwen3_5_multimodal_chat"
ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}

_REASONING_INSTRUCTIONS: dict[str, str] = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration."
    ),
    "none": "",
}

_TOOLS_HEADER = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
_TOOLS_FOOTER = (
    "\n</tools>\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE "
    "the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your "
    "current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)


def _tojson(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def smart_resize_vision_tokens(
    width: int,
    height: int,
    *,
    image_max_pixels: int = 602112,
    vision_patch_factor: int = 28,
) -> int:
    """Compute exact Qwen3-VL / Qwen3.8 vision token count after VeOmni `smart_resize`."""
    scale = max(1, int(vision_patch_factor))
    h_bar = max(scale, round(height / scale) * scale)
    w_bar = max(scale, round(width / scale) * scale)
    if h_bar * w_bar > image_max_pixels and height > 0 and width > 0:
        beta = math.sqrt((height * width) / image_max_pixels)
        h_bar = max(scale, math.floor(height / beta / scale) * scale)
        w_bar = max(scale, math.floor(width / beta / scale) * scale)
    return (h_bar // scale) * (w_bar // scale)


def _image_dimensions_from_ref(
    img_ref: str,
    *,
    output_dir: Path,
    blobs_by_url: dict[str, MediaBlob] | None = None,
) -> tuple[int, int]:
    if blobs_by_url and img_ref in blobs_by_url:
        blob = blobs_by_url[img_ref]
        if blob.width and blob.height:
            return int(blob.width), int(blob.height)
        with Image.open(io.BytesIO(blob.data)) as im:
            return int(im.size[0]), int(im.size[1])

    if img_ref.startswith("data:") and ";base64," in img_ref:
        raw = base64.b64decode(img_ref.split(";base64,", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            return int(im.size[0]), int(im.size[1])

    p = Path(img_ref)
    if not p.is_absolute():
        p = (output_dir / p).resolve()
    with Image.open(p) as im:
        return int(im.size[0]), int(im.size[1])


def count_qwen3_tokens(
    conversations: list[dict[str, str]],
    images: list[str],
    *,
    output_dir: Path,
    tokenizer: Any | None = None,
    blobs_by_url: dict[str, MediaBlob] | None = None,
    image_max_pixels: int = 602112,
    vision_patch_factor: int = 28,
) -> tuple[int, int, int]:
    """Return `(text_tokens, vision_tokens, total_tokens)` matching VeOmni `Qwen3VLChatTemplate`."""
    rendered_parts: list[str] = []
    for turn in conversations:
        role = ROLE_MAP[turn["from"]]
        val = turn["value"].replace("<image>", "<|vision_start|><|vision_end|>").strip()
        rendered_parts.append(f"<|im_start|>{role}\n{val}<|im_end|>\n")
    rendered_text = "".join(rendered_parts)

    if tokenizer is not None:
        text_tokens = len(tokenizer.encode(rendered_text, add_special_tokens=False).ids)
    else:
        text_tokens = max(1, math.ceil(len(rendered_text) / 3.5)) + len(conversations) * 4

    vis_cache: dict[str, int] = {}
    vision_tokens = 0
    for img_ref in images:
        tok_cnt = vis_cache.get(img_ref)
        if tok_cnt is None:
            w, h = _image_dimensions_from_ref(
                img_ref, output_dir=output_dir, blobs_by_url=blobs_by_url
            )
            tok_cnt = smart_resize_vision_tokens(
                w,
                h,
                image_max_pixels=image_max_pixels,
                vision_patch_factor=vision_patch_factor,
            )
            vis_cache[img_ref] = tok_cnt
        vision_tokens += tok_cnt

    return text_tokens, vision_tokens, text_tokens + vision_tokens


def _normalize_image_ref(url: str, *, output_dir: Path, image_path_mode: ImagePathMode) -> str:
    if image_path_mode == "base64" or url.startswith("data:"):
        return url
    p = Path(url)
    if image_path_mode == "absolute":
        resolved = p.resolve() if p.is_absolute() else (output_dir / p).resolve()
        return str(resolved)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(output_dir.resolve()).as_posix()
        except ValueError:
            return str(p)
    return p.as_posix()


def _render_content_with_images(
    content: Any,
    *,
    output_dir: Path,
    image_path_mode: ImagePathMode,
    images_out: list[str],
    allow_images: bool,
) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "text" or "text" in item:
            parts.append(str(item.get("text") or ""))
        elif itype in {"image_url", "image"} or "image_url" in item:
            if not allow_images:
                raise ExportError("System message cannot contain images in qwen3_sft format.")
            img_url = item.get("image_url")
            url = img_url.get("url") if isinstance(img_url, dict) else img_url
            if not isinstance(url, str) or not url:
                raise ExportError(f"Missing image URL in content item: {item!r}")
            images_out.append(
                _normalize_image_ref(url, output_dir=output_dir, image_path_mode=image_path_mode)
            )
            parts.append("<image>")
        else:
            raise ExportError(f"Unexpected content item type: {item!r}")
    return "".join(parts)


def _render_tool_calls(tool_calls: list[dict[str, Any]], *, has_content: bool) -> str:
    chunks: list[str] = []
    for idx, tc in enumerate(tool_calls):
        fn_raw = tc.get("function")
        fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else tc
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            raw_args_s = raw_args.strip()
            if raw_args_s:
                try:
                    parsed_args = json.loads(raw_args_s)
                except ValueError:
                    parsed_args = {"_raw": raw_args}
            else:
                parsed_args = {}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        if not isinstance(parsed_args, dict):
            parsed_args = {"_value": parsed_args}

        prefix = ("\n\n" if has_content else "") if idx == 0 else "\n"
        buf = [f"{prefix}<tool_call>\n<function={name}>\n"]
        for arg_name, arg_val in parsed_args.items():
            val_str = arg_val if isinstance(arg_val, str) else _tojson(arg_val)
            buf.append(f"<parameter={arg_name}>\n{val_str}\n</parameter>\n")
        buf.append("</function>\n</tool_call>")
        chunks.append("".join(buf))
    return "".join(chunks)


def _build_qwen3_system_message(
    system_parts: list[str],
    tools: list[Any],
    reasoning_effort: str,
) -> str | None:
    if reasoning_effort not in _REASONING_INSTRUCTIONS:
        raise ExportError(f"Unsupported reasoning_effort: {reasoning_effort!r}")
    reasoning_instr = _REASONING_INSTRUCTIONS[reasoning_effort]
    sys_body = "\n\n".join(system_parts)

    if tools:
        sys_chunks: list[str] = []
        if reasoning_instr:
            sys_chunks.append(reasoning_instr + "\n\n")
        sys_chunks.append(_TOOLS_HEADER)
        for tool in tools:
            sys_chunks.append("\n" + _tojson(tool))
        sys_chunks.append(_TOOLS_FOOTER)
        if sys_body:
            sys_chunks.append("\n\n" + sys_body)
        return "".join(sys_chunks)
    if sys_body or reasoning_instr:
        return (
            f"{reasoning_instr}\n\n{sys_body}"
            if (reasoning_instr and sys_body)
            else (sys_body or reasoning_instr)
        )
    return None


def _render_qwen3_turn_loop(
    rest_messages: list[dict[str, Any]],
    *,
    output_dir: Path,
    image_path_mode: ImagePathMode,
    thinking_mode: str,
    conversations: list[dict[str, str]],
    images: list[str],
) -> tuple[int, int, int]:
    num_assistant_turns = 0
    num_tool_calls = 0
    num_reasoning_turns = 0
    pos = 0
    n = len(rest_messages)
    while pos < n:
        msg = rest_messages[pos]
        role = msg["role"]
        if role == "user":
            text = _render_content_with_images(
                msg.get("content"),
                output_dir=output_dir,
                image_path_mode=image_path_mode,
                images_out=images,
                allow_images=True,
            ).strip()
            conversations.append({"from": "human", "value": text})
            pos += 1
        elif role == "assistant":
            num_assistant_turns += 1
            content = _render_content_with_images(
                msg.get("content"),
                output_dir=output_dir,
                image_path_mode=image_path_mode,
                images_out=images,
                allow_images=True,
            ).strip()
            rc = str(msg.get("reasoning_content") or "").strip()
            if rc:
                num_reasoning_turns += 1
            tool_calls = msg.get("tool_calls") or []
            num_tool_calls += len(tool_calls)
            if thinking_mode == "preserve":
                rendered = f"<think>\n{rc}\n</think>\n\n{content}"
            elif thinking_mode == "strip":
                rendered = content
            else:
                raise ExportError(f"Unsupported thinking_mode: {thinking_mode!r}")
            if tool_calls:
                rendered += _render_tool_calls(tool_calls, has_content=bool(content))
            conversations.append({"from": "gpt", "value": rendered})
            pos += 1
        elif role == "tool":
            tool_blocks: list[str] = []
            while pos < n and rest_messages[pos]["role"] == "tool":
                t_content = _render_content_with_images(
                    rest_messages[pos].get("content"),
                    output_dir=output_dir,
                    image_path_mode=image_path_mode,
                    images_out=images,
                    allow_images=True,
                ).strip()
                tool_blocks.append(f"<tool_response>\n{t_content}\n</tool_response>")
                pos += 1
            conversations.append({"from": "human", "value": "\n".join(tool_blocks)})
        else:
            raise ExportError(f"Unsupported role in conversation: {role!r}")
    return num_assistant_turns, num_tool_calls, num_reasoning_turns


def render_qwen3_sft_sample(
    oai_sample: dict[str, Any],
    *,
    output_dir: Path,
    image_path_mode: ImagePathMode = "relative",
    reasoning_effort: str = "medium",
    thinking_mode: str = "preserve",
) -> tuple[list[dict[str, str]], list[str], dict[str, int]]:
    """Convert an OpenAI-messages sample into VeOmni `conversations` + `images`."""
    messages = oai_sample["messages"]
    tools = oai_sample.get("tools") or []

    system_parts: list[str] = []
    idx = 0
    while idx < len(messages) and messages[idx]["role"] in {"system", "developer"}:
        sys_txt = _render_content_with_images(
            messages[idx].get("content"),
            output_dir=output_dir,
            image_path_mode=image_path_mode,
            images_out=[],
            allow_images=False,
        ).strip()
        if sys_txt:
            system_parts.append(sys_txt)
        idx += 1

    rest_messages = messages[idx:]
    if any(m["role"] in {"system", "developer"} for m in rest_messages):
        raise ExportError("Non-leading system message encountered.")

    conversations: list[dict[str, str]] = []
    images: list[str] = []
    sys_msg = _build_qwen3_system_message(system_parts, tools, reasoning_effort)
    if sys_msg is not None:
        conversations.append({"from": "system", "value": sys_msg})

    num_assistant_turns, num_tool_calls, num_reasoning_turns = _render_qwen3_turn_loop(
        rest_messages,
        output_dir=output_dir,
        image_path_mode=image_path_mode,
        thinking_mode=thinking_mode,
        conversations=conversations,
        images=images,
    )

    total_placeholders = sum(turn["value"].count("<image>") for turn in conversations)
    if total_placeholders != len(images):
        raise ExportError(
            f"Image placeholder mismatch: <image> count={total_placeholders} != len(images)={len(images)}"
        )

    stats = {
        "num_turns": len(conversations),
        "num_assistant_turns": num_assistant_turns,
        "num_images": len(images),
        "num_tool_calls": num_tool_calls,
        "num_reasoning_turns": num_reasoning_turns,
        "text_chars": sum(len(turn["value"]) for turn in conversations),
    }
    return conversations, images, stats


def _load_optional_tokenizer(tokenizer_json: Path | str | None) -> Any | None:
    if tokenizer_json is None:
        return None
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    return Tokenizer.from_file(str(tokenizer_json))


def convert_bundle_to_qwen3_sft(
    bundle: EpisodeBundle,
    *,
    output_dir: Path,
    options: ExportOptions,
    written_images: set[tuple[str, str]] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Convert one `EpisodeBundle` into a VeOmni Qwen3-VL / Qwen3.8 SFT JSONL sample."""
    images_out_dir = output_dir / "images"
    ep_img_dir = images_out_dir / bundle.episode_file_key
    existed_before = ep_img_dir.exists()
    written = written_images if written_images is not None else set()
    eff_path_mode = effective_image_path_mode(
        image_mode=options.image_mode, image_path_mode=options.image_path_mode
    )

    def _cleanup_on_skip() -> None:
        if not existed_before and ep_img_dir.exists():
            shutil.rmtree(ep_img_dir, ignore_errors=True)
            for key in [k for k in written if k[0] == bundle.episode_file_key]:
                written.discard(key)

    try:
        oai = convert_bundle_to_openai_messages(
            bundle,
            image_mode=options.image_mode,
            image_path_mode=eff_path_mode,
            images_out_dir=images_out_dir,
            written_images=written,
        )
        if not options.allow_partial and oai["metadata"].get("partial"):
            raise ExportError("partial_context")

        conversations, images, stats = render_qwen3_sft_sample(
            oai,
            output_dir=output_dir,
            image_path_mode=eff_path_mode,
            reasoning_effort=options.reasoning_effort,
            thinking_mode=options.thinking_mode,
        )
        if options.require_reasoning and stats["num_reasoning_turns"] == 0:
            raise ExportError("no_reasoning")
        if options.max_images is not None and stats["num_images"] > options.max_images:
            raise ExportError(f"too_many_images({stats['num_images']})")
        if options.max_chars is not None and stats["text_chars"] > options.max_chars:
            raise ExportError(f"too_many_chars({stats['text_chars']})")

        tok_stats: dict[str, int] = {}
        if options.max_seq_tokens is not None or tokenizer is not None or options.tokenizer_json is not None:
            active_tok = (
                tokenizer if tokenizer is not None else _load_optional_tokenizer(options.tokenizer_json)
            )
            text_toks, vis_toks, total_toks = count_qwen3_tokens(
                conversations,
                images,
                output_dir=output_dir,
                tokenizer=active_tok,
                image_max_pixels=options.image_max_pixels,
                vision_patch_factor=options.vision_patch_factor,
            )
            tok_stats = {
                "text_tokens": text_toks,
                "vision_tokens": vis_toks,
                "total_tokens": total_toks,
            }
            if options.max_seq_tokens is not None and total_toks > options.max_seq_tokens:
                raise ExportError(f"exceeds_max_seq_tokens({total_toks}>{options.max_seq_tokens})")
    except ExportError:
        _cleanup_on_skip()
        raise

    return {
        "source": SOURCE_NAME,
        "conversations": conversations,
        "images": images,
        "metadata": {
            "episode_key": bundle.episode_key,
            "episode_file_key": bundle.episode_file_key,
            "run_id": bundle.scalars.get("run_id"),
            "episode_id": bundle.scalars.get("episode_id"),
            "benchmark": bundle.scalars.get("benchmark"),
            "task": bundle.scalars.get("task"),
            "model": bundle.scalars.get("model"),
            "partial": bool(oai["metadata"].get("partial")),
            "image_path_mode": eff_path_mode,
            "reasoning_effort": options.reasoning_effort,
            "thinking_mode": options.thinking_mode,
            "effective_tools_sha256": bundle.scalars.get("effective_tools_sha256"),
            **stats,
            **tok_stats,
        },
    }


class Qwen3SftExporter:
    """`EpisodeExporter` producing VeOmni Qwen3-VL / Qwen3.8-27B SFT JSONL samples."""

    def __init__(self, *, tokenizer: Any | None = None) -> None:
        self._tokenizer = tokenizer

    @property
    def fmt(self) -> ExportFormat:
        return "qwen3_sft"

    def convert_bundle(
        self,
        bundle: EpisodeBundle,
        *,
        output_dir: Path,
        options: ExportOptions,
        written_images: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            convert_bundle_to_qwen3_sft(
                bundle,
                output_dir=output_dir,
                options=options,
                written_images=written_images,
                tokenizer=self._tokenizer,
            )
        ]
