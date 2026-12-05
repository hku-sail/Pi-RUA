"""Image encoding for provider transport and its trainable request view."""

from __future__ import annotations

import base64
import io
from contextvars import ContextVar
from functools import lru_cache

from pi_rua.runtime.provider.contracts import EncodedRequest

# Each adapter invocation can have a different configured transport codec.
_use_adapter_defaults = ContextVar("use_adapter_image_defaults", default=True)


def encode_chat_images(messages: list[dict]) -> None:
    """Encode images in a provider-owned Chat body without touching other parts."""
    for message in messages:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url":
                    part["image_url"] = dict(part["image_url"],
                        url=lossless_image_url(part["image_url"]["url"]))


def lossless_image_url(url: str) -> str:
    """Legacy adapter default for PNG attachments."""
    if _use_adapter_defaults.get() and isinstance(url, str) and url.startswith("data:image/png;base64,"):
        return _image_url(url, "lossless_webp")
    return url


@lru_cache(maxsize=256)
def _image_url(url: str, image_format: str) -> str:
    """Encode inline camera frames while preserving external URLs and file references."""
    if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,",
                                                     "data:image/webp;base64,")):
        return url
    mime = {"lossless_webp": "image/webp", "png": "image/png", "jpeg": "image/jpeg"}[image_format]
    if url.startswith(f"data:{mime};base64,"):
        return url

    from PIL import Image

    output = io.BytesIO()
    with Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2]))) as image:
        if image_format == "jpeg":
            image.convert("RGB").save(output, format="JPEG", quality=95, subsampling=0)
        elif image_format == "png":
            image.save(output, format="PNG")
        else:
            image.save(output, format="WEBP", lossless=True, exact=True, method=4)
    return f"data:{mime};base64," + base64.b64encode(output.getvalue()).decode("ascii")


def encode_request_images(request: dict, image_format: str) -> dict:
    """Set the provider wire codec for Responses, Chat and Messages image blocks.

    Only traverse message content and tool outputs. Schema examples and arbitrary
    tool arguments can have matching field names and must remain byte-identical.
    """
    def binary(part, mime_key):
        url = f"data:{part.get(mime_key, 'image/png')};base64,{part['data']}"
        encoded = _image_url(url, image_format)
        if encoded == url:
            return part
        header, data = encoded.split(",", 1)
        return {**part, mime_key: header.removeprefix("data:").removesuffix(";base64"), "data": data}

    def block(part):
        if not isinstance(part, dict):
            return part
        kind = part.get("type")
        if kind in {"input_image", "output_image", "image_url", "image"}:
            for key in ("image_url", "url"):
                value = part.get(key)
                if isinstance(value, str):
                    return {**part, key: _image_url(value, image_format)}
                if isinstance(value, dict) and isinstance(value.get("url"), str):
                    return {**part, key: {**value, "url": _image_url(value["url"], image_format)}}
            source = part.get("source")
            if isinstance(source, dict) and source.get("type") == "base64":
                return {**part, "source": binary(source, "media_type")}
            if isinstance(part.get("data"), str):
                return binary(part, "mimeType" if "mimeType" in part else "mime_type")
        if kind == "tool_result" and isinstance(part.get("content"), list):
            return {**part, "content": [block(child) for child in part["content"]]}
        return part

    def message(item):
        if not isinstance(item, dict):
            return item
        fields = {key: [block(part) for part in item[key]] for key in ("content", "output")
                  if isinstance(item.get(key), list)}
        return {**item, **fields} if fields else item

    return {**request, **{key: [message(item) for item in request[key]] for key in ("input", "messages")
                          if isinstance(request.get(key), list)}}


def encode_for_provider(adapter, request: dict, image_format: str | None) -> EncodedRequest:
    if image_format is None:
        return adapter.encode_request(request)
    # Preserve legacy defaults for unconfigured sessions while a v2 session
    # encodes each frame only once, after protocol conversion.
    token = _use_adapter_defaults.set(False)
    try:
        encoded = adapter.encode_request(request)
    finally:
        _use_adapter_defaults.reset(token)
    body = encode_request_images(encoded.body, image_format)
    training = (body if encoded.training_body is encoded.body else
                encode_request_images(encoded.training_body, image_format))
    return EncodedRequest(body, encoded.decode_state, training)
