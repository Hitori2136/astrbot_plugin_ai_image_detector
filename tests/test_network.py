"""模拟 urllib 的网络异常，检查对话提示和日志。"""

import errno
import socket
import unittest
from http.client import BadStatusLine, IncompleteRead, RemoteDisconnected
from io import BytesIO
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from plugin_stub import plugin


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.bot = plugin.AIImageDetector(None, {"timeout_seconds": 17})
        self.opener = Mock()
        self.bot._get_opener = lambda: self.opener
        self.enterContext(patch.object(plugin.time, "sleep"))
        self.log = self.enterContext(patch.object(plugin.logger, "warning"))

    def failure(self, exc, attempts=plugin.TRANSIENT_RETRY_ATTEMPTS):
        self.opener.open.reset_mock()
        self.opener.open.side_effect = exc
        result = self.bot._check_image_with_http(b"GIF89a", "test.gif", "test")
        self.assertFalse(result.ok)
        self.assertEqual(self.opener.open.call_count, attempts)
        self.assertEqual(result.retry_after, 0)
        return self.bot._compose_message(result, False)

    def test_network_errors(self):
        for error, hint in (
            (URLError(socket.gaierror(-2, "lookup error")), "DNS"),
            (URLError(TimeoutError()), "连接或上传超时（17 秒）"),
            (TimeoutError(), "等待响应超时（17 秒）"),
            (TimeoutError("The read operation timed out"), "读取响应超时"),
            (URLError(TimeoutError("The write operation timed out")), "上传超时"),
            (URLError(TimeoutError("handshake operation timed out")), "TLS 握手超时"),
            (URLError(ConnectionRefusedError()), "被拒绝"),
            (URLError(OSError(errno.ENETUNREACH, "offline")), "不可达"),
            (URLError(ConnectionResetError()), "重置"),
            (BrokenPipeError(), "连接中断"),
            (RemoteDisconnected(), "返回响应前关闭"),
            (IncompleteRead(b"test"), "未接收完整"),
            (BadStatusLine("not HTTP"), "HTTP 响应格式异常"),
            (URLError(plugin.ssl.SSLError("wrong version")), "TLS 连接失败"),
        ):
            with self.subTest(hint=hint):
                self.assertIn(hint, self.failure(error))

    def test_certificate_errors_do_not_retry(self):
        error = plugin.ssl.SSLCertVerificationError("bad cert")
        for exc in (error, URLError(error)):
            self.assertEqual(self.failure(exc, 1), plugin.MESSAGE_SSL_VERIFY_FAILED)

    def test_proxy_codes(self):
        error = HTTPError("http://example.invalid", 407, "test", {}, BytesIO())
        self.assertIn("代理认证失败", self.failure(error, 1))
        for code, hint in ((407, "代理认证失败"), (502, "代理隧道建立失败")):
            error = URLError(OSError(f"Tunnel connection failed: {code} test"))
            message = self.failure(error)
            self.assertIn(hint, message)
            self.assertIn(f"HTTP {code}", message)

    def test_no_raw_error_in_reply_or_logs(self):
        detail = "http://user:password@proxy.invalid sk-abcdefghijk"
        message = self.failure(URLError(OSError(12345, detail)))
        self.assertIn("OSError", message)
        self.assertIn("12345", message)
        logs = str(self.log.call_args_list)
        self.assertIn("12345", logs)
        for secret in ("password", "proxy.invalid", "sk-abcdefghijk"):
            self.assertNotIn(secret, message + logs)
