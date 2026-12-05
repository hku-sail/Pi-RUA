import base64
import io
import unittest
from copy import deepcopy

from PIL import Image

from pi_rua.runtime.provider.backends.tencent.responses import TencentResponsesAdapter
from pi_rua.runtime.provider.client import ModelClient
from pi_rua.runtime.provider.image_encoding import encode_request_images


class ProviderImageEncodingTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (7, 3), (12, 134, 57))
        self.image.putpixel((3, 1), (128, 1, 249))
        png = io.BytesIO()
        self.image.save(png, format="PNG")
        self.png = base64.b64encode(png.getvalue()).decode()
        self.url = "data:image/png;base64," + self.png

    def test_responses_wire_and_training_apply_config_while_raw_pixels_are_preserved(self):
        part = {"type": "input_image", "detail": "high", "image_url": self.url}
        request = {"input": [{"type": "function_call_output", "call_id": "x", "output": [part]}]}
        original = deepcopy(request)
        for fmt, mime in ((None, "png"), ("png", "png"), ("jpeg", "jpeg"), ("lossless_webp", "webp")):
            with self.subTest(fmt=fmt):
                client = ModelClient("http://localhost", image_format=fmt)
                try:
                    prepared, encoded = client.prepare_request(request)
                finally:
                    client.close()
                self.assertEqual(request, original)
                self.assertEqual(prepared.effective["input"], original["input"])
                url = encoded.body["input"][0]["output"][0]["image_url"]
                self.assertEqual(encoded.body, encoded.training_body)
                self.assertEqual(encoded.body["input"][0]["output"][0]["detail"], "high")
                header, data = url.split(",", 1)
                self.assertEqual(header, f"data:image/{mime};base64")
                with Image.open(io.BytesIO(base64.b64decode(data))) as actual:
                    self.assertEqual(actual.format.lower(), mime)
                    self.assertEqual(actual.size, self.image.size)
                    if fmt != "jpeg":
                        self.assertEqual(actual.tobytes(), self.image.tobytes())

    def test_nested_url_inline_binary_and_explicit_png_over_adapter_default(self):
        binary = {"type": "output_image", "data": self.png, "mimeType": "image/png"}
        nested = {"type": "input_image", "image_url": {"url": self.url}}
        request = {"input": [{"role": "user", "content": [nested, binary]}]}
        blocks = encode_request_images(request, "lossless_webp")["input"][0]["content"]
        self.assertTrue(blocks[0]["image_url"]["url"].startswith("data:image/webp;base64,"))
        self.assertEqual(blocks[1]["mimeType"], "image/webp")
        self.assertNotEqual(blocks[1]["data"], self.png)

        client = ModelClient("http://localhost", adapter=TencentResponsesAdapter(), image_format="png")
        try:
            request = {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": self.url}]}]}
            _, encoded = client.prepare_request(request)
            self.assertEqual(encoded.body["input"], request["input"])
            self.assertEqual(encoded.training_body["input"], request["input"])
            default_url = client.adapter.encode_request(request).body["input"][0]["content"][0]["image_url"]
            self.assertTrue(default_url.startswith("data:image/webp;base64,"))
        finally:
            client.close()

    def test_nested_messages_and_chat_only_rewrite_inline_image_blocks(self):
        source = {"type": "base64", "media_type": "image/png", "data": self.png}
        result = {"type": "tool_result", "content": [{"type": "image", "source": source}]}
        chat = {"type": "image_url", "image_url": {"url": self.url, "detail": "high"}}
        remote = {"type": "image_url", "image_url": {"url": "https://example.test/image"}}
        request = {"messages": [{"role": "user", "content": [result, chat, remote]}], "tools": [chat]}
        encoded = encode_request_images(request, "lossless_webp")
        nested, chat_wire, remote_wire = encoded["messages"][0]["content"]
        self.assertEqual(nested["content"][0]["source"]["media_type"], "image/webp")
        self.assertTrue(chat_wire["image_url"]["url"].startswith("data:image/webp;base64,"))
        self.assertEqual(chat_wire["image_url"]["detail"], "high")
        self.assertEqual(remote, remote_wire)
        self.assertEqual(encoded["tools"], [chat])
        self.assertEqual(source["media_type"], "image/png")
