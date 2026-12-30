"""离线验证 GIF 上传、首帧回退和两项检测之间的隔离。"""

import base64
import json
import unittest
from email import policy
from email.parser import BytesParser
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError

from PIL import Image
from plugin_stub import plugin


def make_gif():
    first = Image.new("RGBA", (16, 12), "red")
    first.putpixel((0, 0), (0, 0, 0, 0))
    second = Image.new("RGBA", first.size, "blue")
    buffer = BytesIO()
    first.save(
        buffer, "GIF", save_all=True, append_images=[second],
        duration=100, loop=0, comment=b"original" * 256,
    )
    return buffer.getvalue()


GIF = make_gif()
NEGATIVE = {"results": [{"type": "synthid", "outcome": "not_detected"}]}
POSITIVE = {"results": [{"type": "c2pa", "outcome": "detected"}]}
SCORE = {"status": "success", "type": {"ai_generated": 0.95}}


class GifTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        plugin.clear_cooldown()
        self.addCleanup(plugin.clear_cooldown)
        self.bot = plugin.AIImageDetector(None, {
            "sightengine_enabled": True,
            "sightengine_gif_enabled": True,
            "sightengine_api_user": "test",
            "sightengine_api_secret": "test",
        })
        self.uploads = []
        self.responses = []
        self.bot._get_opener = lambda: SimpleNamespace(open=self.open)

    def open(self, request, timeout):
        header = "Content-Type: " + request.get_header("Content-type")
        form = BytesParser(policy=policy.default).parsebytes(
            header.encode() + b"\r\n\r\n" + request.data
        )
        parts = {
            p.get_param("name", header="content-disposition"): p
            for p in form.iter_parts()
        }
        is_openai = request.full_url.endswith("/content_provenance_checks")
        field = "file" if is_openai else "media"
        if field == "media":
            self.assertEqual(request.full_url, plugin.SIGHTENGINE_ENDPOINT)
            self.assertEqual(parts["models"].get_payload(), "genai")
        part = parts[field]
        self.uploads.append(
            (field, part.get_filename(), part.get_content_type(), part.get_payload(decode=True))
        )
        status, payload = self.responses.pop(0)
        body = BytesIO(json.dumps(payload).encode())
        if status != 200:
            raise HTTPError(request.full_url, status, "test", {}, body)
        return body

    async def detect(self, *responses, data=GIF, filename="temp.jpg", show_details=False):
        self.uploads.clear()
        self.responses = list(responses)
        message, _ = await self.bot._detect_image(data, filename, "test", show_details)
        self.assertEqual(self.responses, [])
        return message

    def assertGif(self, index, field, data=GIF):
        self.assertEqual(self.uploads[index], (field, "image.gif", "image/gif", data))

    def assertFirstFrame(self, index, field):
        name, filename, mime, data = self.uploads[index]
        self.assertEqual((name, filename, mime), (field, "image.png", "image/png"))
        with Image.open(BytesIO(data)) as frame, Image.open(BytesIO(GIF)) as source:
            self.assertEqual((frame.format, frame.n_frames), ("PNG", 1))
            self.assertEqual(frame.size, source.size)
            self.assertEqual(frame.convert("RGBA").tobytes(), source.convert("RGBA").tobytes())

    async def test_old_config_skips_sightengine_for_gif(self):
        del self.bot.config["sightengine_gif_enabled"]
        data, filename = self.bot._decode_base64(base64.b64encode(GIF).decode())
        message = await self.detect((200, NEGATIVE), data=data, filename=filename)
        self.assertGif(0, "file")
        self.assertEqual(len(self.uploads), 1)
        self.assertEqual(message, plugin.MESSAGE_OPENAI_NOT_DETECTED)

    async def test_disabled_gif_upload_skips_sightengine_after_openai_fallback(self):
        self.bot.config["sightengine_gif_enabled"] = False
        message = await self.detect((415, {}), (200, NEGATIVE), show_details=True)
        self.assertGif(0, "file")
        self.assertFirstFrame(1, "file")
        self.assertEqual(len(self.uploads), 2)
        self.assertIn(plugin.MESSAGE_DETAILS_HEADER, message)

    async def test_gif_switch_requires_sightengine(self):
        self.bot.config["sightengine_enabled"] = False
        message = await self.detect((200, NEGATIVE))
        self.assertGif(0, "file")
        self.assertEqual(message, plugin.MESSAGE_OPENAI_NOT_DETECTED)

    async def test_native_gif_for_both_providers(self):
        encoded = base64.b64encode(GIF).decode()
        for prefix in ("", "base64://", "data:image/jpeg;base64,", "data:image/gif;base64,"):
            image = SimpleNamespace(
                convert_to_file_path=AsyncMock(return_value=""),
                convert_to_base64=AsyncMock(return_value=prefix + encoded),
            )
            data, filename = await self.bot._resolve_image(image)
            with patch.object(plugin, "_gif_first_frame_png", side_effect=AssertionError):
                message = await self.detect(
                    (200, NEGATIVE), (200, SCORE), data=data, filename=filename
                )
            self.assertGif(0, "file")
            self.assertGif(1, "media")
            self.assertNotIn("首帧", message)
            self.assertIn("0.95 / 1", message)

    async def test_wrong_extension_in_quoted_message(self):
        class ImageComponent:
            async def convert_to_file_path(self):
                return str(path)

        reply = SimpleNamespace(chain=[ImageComponent()])
        event = SimpleNamespace(get_messages=lambda: [reply], plain_result=str)
        self.bot.config.update(openai_api_key="test", sightengine_enabled=False)
        self.responses = [(200, NEGATIVE)]
        with TemporaryDirectory() as directory:
            path = Path(directory, "cached.jpg")
            path.write_bytes(GIF)
            with patch.multiple(plugin, Image=ImageComponent, Reply=SimpleNamespace):
                messages = [m async for m in self.bot.on_image_check(event)]
        self.assertEqual(messages, [plugin.MESSAGE_OPENAI_NOT_DETECTED])
        self.assertGif(0, "file")

    async def test_static_gif_and_positive_short_circuit(self):
        buffer = BytesIO()
        Image.new("RGB", (12, 12), "red").save(buffer, "GIF")
        data = buffer.getvalue()
        self.assertTrue(data.startswith(b"GIF87a"))
        message = await self.detect((200, POSITIVE), data=data)
        self.assertGif(0, "file", data)
        self.assertEqual(message, plugin.MESSAGE_OPENAI_DETECTED)

    async def test_known_incompatible_gateway_skips_gif(self):
        self.bot.config["openai_gif_first_frame"] = True
        message = await self.detect((200, NEGATIVE), (200, SCORE))
        self.assertFirstFrame(0, "file")
        self.assertGif(1, "media")
        self.assertEqual(message.count("首帧"), 1)

    async def test_sightengine_three_lines_with_or_without_details(self):
        for details in (True, False):
            message = await self.detect(
                (200, NEGATIVE), (200, SCORE), show_details=details
            )
            self.assertEqual(
                message,
                "未检测到任何 OpenAI 来源水印。\n视觉模型判断：很像 AI 生成。\n模型评分：0.95 / 1",
            )

    async def test_first_frame_labels_stay_on_three_lines(self):
        self.bot.config["openai_gif_first_frame"] = True
        message = await self.detect(
            (200, NEGATIVE), (415, {}), (200, SCORE), show_details=True
        )
        self.assertEqual(len(message.splitlines()), 3)
        self.assertEqual(message.count("首帧"), 2)
        self.assertNotIn(plugin.MESSAGE_DETAILS_HEADER, message)

    async def test_openai_only_keeps_details(self):
        message = await self.detect((200, POSITIVE), show_details=True)
        self.assertIn(plugin.MESSAGE_DETAILS_HEADER, message)
        self.bot.config["sightengine_enabled"] = False
        message = await self.detect((200, NEGATIVE), show_details=True)
        self.assertIn(plugin.MESSAGE_DETAILS_HEADER, message)

    async def test_openai_format_rejection_only_changes_openai(self):
        for response in (
            (415, {}),
            (400, {"error": {"code": "unsupported_image_format"}}),
            (422, {"error": {"message": "Animated GIFs are not supported"}}),
        ):
            message = await self.detect(response, (200, NEGATIVE), (200, SCORE))
            self.assertGif(0, "file")
            self.assertFirstFrame(1, "file")
            self.assertGif(2, "media")
            self.assertIn("OpenAI 仅检测了 GIF 首帧", message)

    async def test_sightengine_rejects_gif(self):
        error = {"status": "failure", "error": {"type": "media_error", "code": 10}}
        for status in (400, 200):
            message = await self.detect((200, NEGATIVE), (status, error), (200, SCORE))
            self.assertGif(0, "file")
            self.assertGif(1, "media")
            self.assertFirstFrame(2, "media")
            self.assertIn("视觉模型判断（仅 GIF 首帧）", message)

    async def test_sightengine_size_limit_applies_before_and_after_conversion(self):
        with patch.object(plugin, "SIGHTENGINE_MAX_IMAGE_BYTES", len(GIF) - 1):
            await self.detect((200, NEGATIVE), (200, SCORE))
            self.assertGif(0, "file")
            self.assertFirstFrame(1, "media")
        with patch.object(plugin, "SIGHTENGINE_MAX_IMAGE_BYTES", 1):
            message = await self.detect((200, NEGATIVE))
            self.assertIn(plugin.MESSAGE_SIGHTENGINE_IMAGE_TOO_LARGE, message)

    async def test_unrelated_errors_do_not_retry_or_trigger_sightengine(self):
        for status in (400, 401, 403, 404, 422, 429):
            message = await self.detect((status, {"error": {"code": "other"}}))
            self.assertGif(0, "file")
            self.assertNotIn(plugin.MESSAGE_OPENAI_NOT_DETECTED, message)
        self.assertGreater(plugin.cooldown_remaining(), 0)

    async def test_only_one_png_fallback(self):
        message = await self.detect((415, {}), (415, {}))
        self.assertGif(0, "file")
        self.assertFirstFrame(1, "file")
        self.assertIn("415", message)

    async def test_sightengine_quota_error_does_not_retry(self):
        error = {"status": "failure", "error": {"type": "usage_limit", "code": 32}}
        message = await self.detect((200, NEGATIVE), (400, error))
        self.assertGif(1, "media")
        self.assertIn(plugin.MESSAGE_OPENAI_NOT_DETECTED, message)
        self.assertIn("HTTP 400", message)

    async def test_failed_first_frame_keeps_openai_result(self):
        with patch.object(plugin, "MAX_GIF_FRAME_PIXELS", 1):
            message = await self.detect((200, NEGATIVE), (415, {}))
            self.assertIn(plugin.MESSAGE_OPENAI_NOT_DETECTED, message)
            self.assertIn("像素过多", message)
        message = await self.detect((200, NEGATIVE), (415, {}), data=b"GIF89a")
        self.assertIn(plugin.MESSAGE_OPENAI_NOT_DETECTED, message)
        self.assertIn("无法读取 GIF 首帧", message)

    async def test_gif_extension_does_not_override_real_png(self):
        self.bot.config["openai_gif_first_frame"] = True
        self.bot.config["sightengine_gif_enabled"] = False
        data = plugin._gif_first_frame_png(GIF)
        message = await self.detect(
            (200, NEGATIVE), (200, SCORE), data=data, filename="wrong.gif"
        )
        self.assertNotIn("首帧", message)
        self.assertEqual(self.uploads[0], ("file", "image.png", "image/png", data))
        self.assertEqual(self.uploads[1], ("media", "image.png", "image/png", data))
