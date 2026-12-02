"""AstrBot 插件：AI 图片检测（OpenAI 水印 + 可选 Sightengine）。

触发命令：``/AI吗``（大小写不敏感）。

* 在**同一条消息**里带上图片，发送 ``/AI吗``；
* 或者**引用**一条图片消息，再发送 ``/AI吗``。

群聊里发送 ``/AI吗`` 即可触发（``/`` 是 AstrBot 的默认唤醒前缀），无需额外 @机器人；私聊直接发送即可。

实现方式：先把图片上传到 OpenAI 的 Content Provenance API
（``POST /v1/content_provenance_checks``），根据返回的 ``c2pa`` / ``synthid``
结果判断图片是否携带 OpenAI 系（ChatGPT / DALL·E / Sora）的来源信号。
如果未检测到 OpenAI 水印、且开启了 Sightengine 补充检测，再把图片交给
Sightengine 的 genai 视觉模型，用其 AI 生成概率给出参考结论。

API 文档：
* https://developers.openai.com/api/docs/guides/content-provenance
* https://sightengine.com/docs/ai-generated-image-detection
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import mimetypes
import os
import random
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import PurePosixPath

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image, Plain, Reply
from astrbot.api.star import Context, Star

try:  # pragma: no cover - openai 是可选依赖，缺失时走内置 HTTP 兜底
    from openai import AsyncOpenAI
    from openai import RateLimitError as _OpenAIRateLimitError
except ImportError:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore[assignment]
    _OpenAIRateLimitError = None  # type: ignore[assignment]


DEFAULT_API_BASE = "https://api.openai.com/v1"
#: Sightengine 的 AI 图片检测接口（multipart 上传 + genai 模型）
SIGHTENGINE_ENDPOINT = "https://api.sightengine.com/1.0/check.json"
SIGHTENGINE_MODEL = "genai"
#: Sightengine 单张图片上限 12 MB（OpenAI 允许更大，因此两级上限分开）
SIGHTENGINE_MAX_IMAGE_BYTES = 12 * 1024 * 1024
#: 视觉模型分数 -> 结论的分界点：>=0.8 很像，>=0.4 看不出来，其余不像
SIGHTENGINE_LIKELY_THRESHOLD = 0.8
SIGHTENGINE_UNLIKELY_THRESHOLD = 0.4
#: 冷却状态按检测来源分开：OpenAI 限流不应连带阻断 Sightengine 补充检测
PROVIDER_OPENAI = "openai"
PROVIDER_SIGHTENGINE = "sightengine"
#: 触发命令。AstrBot 的指令过滤会去掉开头的 /，这里存不带 / 的形式
TRIGGER_COMMAND = "AI吗"
#: 命令的几种大小写写法（AstrBot 的指令匹配区分大小写，用别名补齐）
TRIGGER_COMMAND_ALIASES = {"ai吗", "Ai吗", "aI吗"}
DEFAULT_MAX_IMAGES = 1
DEFAULT_TIMEOUT = 30
MAX_IMAGES_HARD_LIMIT = 5
#: 单张图片的字节上限（图片解析与 base64 解码都受此限制，防止内存被打爆）
MAX_IMAGE_BYTES = 50 * 1024 * 1024

#: 插件自己发出的请求支持的代理协议
#: （标准库只支持 http/https；socks5 需要额外依赖，插件不再引入依赖）
PROXY_SCHEMES = ("http", "https")
#: 显式直连的标记（既没配代理、也不沿用系统代理时使用）
DIRECT_MARKER = "__direct__"
#: 构造好的 opener 缓存，键是代理配置
_OPENER_CACHE: dict[str, urllib.request.OpenerDirector] = {}

#: 服务端 5xx 等瞬时故障的重试次数（含首次请求）
TRANSIENT_RETRY_ATTEMPTS = 3
#: 退避基数（秒），实际等待为 base * 2**(第几次重试) + 抖动
RETRY_BACKOFF_BASE = 1.5
#: 收到 429 但响应没有 Retry-After 时的默认冷却时长（秒）
DEFAULT_RATE_LIMIT_COOLDOWN = 60.0
#: 额度耗尽 / 服务端故障的冷却时长（秒）
QUOTA_COOLDOWN = 600.0
SERVER_ERROR_COOLDOWN = 20.0
#: 冷却时长上限（秒）
MAX_COOLDOWN = 1800.0
#: 冷却状态在插件重载后依然有效，避免热重载把限流保护清零
#: 键是检测来源（PROVIDER_OPENAI / PROVIDER_SIGHTENGINE）
_COOLDOWN_UNTIL: dict[str, float] = {}
_COOLDOWN_REASON: dict[str, str] = {}

#: 命中的来源信号 -> 模型名/签发方缺省时的占位描述
_SIGNAL_LABELS = {
    "c2pa": "C2PA 内容凭证",
    "synthid": "SynthID 水印",
}
#: outcome -> 明细里给用户看的状态
_OUTCOME_LABELS = {
    "detected": "已检出",
    "not_detected": "未检出",
}

#: 这些标记说明是「额度/计费」问题而不是「短时频率」问题
_QUOTA_MARKERS = (
    "insufficient_quota",
    "exceeded your current quota",
    "billing",
    "quota",
    "credit",
)

_MSG_QUOTA_EXHAUSTED = (
    "OpenAI 账号额度不足或计费异常，检测暂时不可用。"
    "请检查账号额度后重试。"
)
_MSG_UNAUTHORIZED = "OpenAI API Key 无效或不匹配，请检查插件配置里的 Key。"
_MSG_FORBIDDEN = "OpenAI 拒绝了本次请求（可能是 Key 权限不足），暂时无法检测。"


# 下面几个提示都直接用字符串拼接生成：
# 模板一旦和调用处的关键字对不上就会抛异常，或者漏出「{wait}」这类原文。
def rate_limited_message(wait_text: str, provider: str = "OpenAI") -> str:
    return (
        provider
        + " 接口当前触发调用频率限制，暂时不可用（已自动停止重试），约 "
        + wait_text
        + "后再试。"
    )


def cooldown_message(wait_text: str) -> str:
    return "检测暂时不可用：接口限流冷却中，约 " + wait_text + "后自动恢复。"


def server_error_message(code: int, provider: str = "OpenAI") -> str:
    return provider + " 服务端暂时不可用（HTTP " + str(code) + "），请稍后再试。"


def unexpected_status_message(code: int, provider: str = "OpenAI") -> str:
    return provider + " 接口返回异常状态 HTTP " + str(code) + "，暂时无法检测。"


#: 结论文案：第一段是结论，检测明细另起一段（见 _compose_message）
#: 模型名优先用 API 返回的 model 字段，取不到时只说「OpenAI 的 AI 生成」
MESSAGE_OPENAI_DETECTED = "图片由 OpenAI 的 AI 生成。"
MESSAGE_OPENAI_DETECTED_WITH_MODEL = "图片由 OpenAI 的 {model} 生成。"
MESSAGE_OPENAI_NOT_DETECTED = "未检测到任何 OpenAI 来源水印。"
MESSAGE_NO_IMAGE = "没有识别到图片。请把图片和「/AI吗」发在同一条消息里，或者引用一条图片消息再发「/AI吗」。"
MESSAGE_DOWNLOAD_FAILED = "图片读取失败，无法进行检测，请重新发送图片后再试。"
MESSAGE_IMAGE_TOO_LARGE = (
    f"图片过大（超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MB），已跳过检测。"
    "请压缩后再发，或换一张更小的图片。"
)
MESSAGE_NO_API_KEY = (
    "插件未配置 OpenAI API Key，请在 AstrBot WebUI 的插件配置里填写。"
)
MESSAGE_SIGHTENGINE_NO_CREDENTIALS = (
    "已开启 Sightengine 补充检测，但未填写 API user 或 API secret，"
    "请在插件配置里补齐。"
)
MESSAGE_SIGHTENGINE_UNAUTHORIZED = (
    "Sightengine API user 或 API secret 校验失败，请检查插件配置。"
)
MESSAGE_SIGHTENGINE_IMAGE_TOO_LARGE = (
    f"图片超过 Sightengine 的 {SIGHTENGINE_MAX_IMAGE_BYTES // (1024 * 1024)} MB 上限，"
    "已跳过补充检测。"
)
MESSAGE_PROXY_UNSUPPORTED = (
    "代理配置无效：仅支持以 http:// 或 https:// 开头的代理地址"
    "（例如 http://127.0.0.1:7890），不支持 socks5。"
    "请改用代理软件提供的 HTTP 端口，或把代理留空。"
)
MESSAGE_PROXY_INVALID = "代理配置无效，请检查格式，例如 http://127.0.0.1:7890。"
MESSAGE_CA_BUNDLE_INVALID = (
    "CA 证书配置无效：请检查「CA 证书路径」是否为可读的 PEM 文件。"
)
MESSAGE_SSL_VERIFY_FAILED = (
    "HTTPS 证书校验失败：请检查服务器根证书，或在插件配置里填写 ca_bundle；"
    "仅临时测试可关闭 ssl_verify。"
)
MESSAGE_DETAILS_HEADER = "检测明细："

#: 把形如 sk-xxxx 的密钥从任何要落日志/回给用户的文本里抹掉
_KEY_SHAPED = re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_*\-]{8,}")

#: 带认证信息的 URL（例如代理 http://user:pass@host:port）里的密码部分
_URL_CREDENTIALS = re.compile(r"(?P<scheme>[a-zA-Z][\w+.\-]*://)[^/@\s]+@")

#: 上传文件名只保留 \w . - （见 sanitize_filename）
_FILENAME_UNSAFE = re.compile(r"[^\w.\-]", re.UNICODE)
_FILENAME_MAX_LENGTH = 120


# --------------------------------------------------------------------------- #
# 限流冷却：模块级状态，插件热重载后依然有效（否则重载即可绕过限流保护）
# --------------------------------------------------------------------------- #
def _format_wait(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{int(seconds)} 秒"
    if seconds < 3600:
        return f"{int(seconds / 60)} 分钟"
    return f"{seconds / 3600:.1f} 小时"


def cooldown_remaining(provider: str = PROVIDER_OPENAI) -> float:
    """返回指定检测来源当前限流冷却的剩余秒数（0 表示可用）。"""
    remaining = _COOLDOWN_UNTIL.get(provider, 0.0) - time.monotonic()
    return remaining if remaining > 0 else 0.0


def cooldown_reason(provider: str = PROVIDER_OPENAI) -> str:
    """返回指定检测来源当前冷却的原因（未冷却时为空串）。"""
    return (
        _COOLDOWN_REASON.get(provider, "") if cooldown_remaining(provider) > 0 else ""
    )


def start_cooldown(
    seconds: float, reason: str = "", provider: str = PROVIDER_OPENAI
) -> float:
    """开启（或延长）指定检测来源的限流冷却，返回生效的冷却秒数。"""
    seconds = max(0.0, min(float(seconds), MAX_COOLDOWN))
    if seconds <= 0:
        return 0.0
    until = time.monotonic() + seconds
    if until > _COOLDOWN_UNTIL.get(provider, 0.0):
        _COOLDOWN_UNTIL[provider] = until
        _COOLDOWN_REASON[provider] = reason
    return seconds


def clear_cooldown(provider: str | None = None) -> None:
    """清除冷却；不指定来源时清除全部。"""
    if provider is None:
        _COOLDOWN_UNTIL.clear()
        _COOLDOWN_REASON.clear()
        return
    _COOLDOWN_UNTIL.pop(provider, None)
    _COOLDOWN_REASON.pop(provider, None)


class ImageTooLargeError(Exception):
    """图片超过 :data:`MAX_IMAGE_BYTES`，不再读取/解码，避免占用大量内存。"""

    def __init__(self, size: int, limit: int = MAX_IMAGE_BYTES) -> None:
        self.size = size
        self.limit = limit
        super().__init__(f"图片大小 {size} 字节，超过上限 {limit} 字节")


def ensure_within_size_limit(size: int) -> None:
    """超出上限时抛出 :class:`ImageTooLargeError`。"""
    if size > MAX_IMAGE_BYTES:
        raise ImageTooLargeError(size)


class SSLConfigError(ValueError):
    """自定义 CA 证书无法加载。"""


def build_ssl_context(
    ca_bundle: str = "", ssl_verify: bool = True
) -> ssl.SSLContext:
    """构造 HTTPS 校验上下文。

    默认使用 certifi 的 CA 包。Windows Server 上 Python 的 OpenSSL 默认
    证书路径可能为空，直接用系统上下文会报 ``unable to get local issuer
    certificate``；certifi 随 AstrBot 依赖安装，可覆盖 OpenAI / Sightengine
    使用的公共 CA。企业代理或自建网关的 CA 通过 ``ca_bundle`` 指定。
    """
    if not ssl_verify:
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        logger.warning(
            "已关闭 HTTPS 证书校验（ssl_verify=false），存在中间人攻击风险。"
        )
        return context

    if ca_bundle:
        try:
            return ssl.create_default_context(cafile=ca_bundle)
        except (OSError, ssl.SSLError) as exc:
            raise SSLConfigError(f"unable to load CA bundle: {exc}") from exc

    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()

    try:
        context = ssl.create_default_context(cafile=certifi.where())
    except (OSError, ssl.SSLError):
        return ssl.create_default_context()

    # 同时加载系统证书，兼容企业根证书；失败时 certifi 的 CA 仍然有效
    try:
        context.load_default_certs()
    except Exception:  # pragma: no cover - 取决于系统证书存储
        pass
    return context


def _parse_retry_after(headers) -> float:
    """解析 Retry-After 响应头，支持「秒数」与「HTTP 日期」两种写法。"""
    if headers is None:
        return 0.0
    try:
        raw = headers.get("Retry-After")
    except Exception:  # pragma: no cover - 罕见的 header 实现差异
        return 0.0
    if not raw:
        return 0.0
    raw = str(raw).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(raw)
        if target.tzinfo is None:
            return 0.0
        return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return 0.0


def _looks_like_rate_limit(exc: BaseException) -> bool:
    """判断异常是否属于「限流 / 额度受限」——这类情况绝不能重试。"""
    if _OpenAIRateLimitError is not None and isinstance(exc, _OpenAIRateLimitError):
        return True
    if getattr(exc, "status_code", None) == 429:
        return True
    text = f"{exc}".lower()
    return any(
        marker in text
        for marker in ("rate limit", "rate_limit", "429", *_QUOTA_MARKERS)
    )


def is_ssl_verify_error(exc: BaseException) -> bool:
    """判断异常是否由证书链校验失败导致。"""
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, ssl.SSLCertVerificationError):
        return True
    text = str(exc)
    return (
        "CERTIFICATE_VERIFY_FAILED" in text
        or "certificate verify failed" in text
    )


def _safe_error_message(exc: urllib.error.HTTPError) -> str:
    """从错误响应体里取出接口的错误描述（脱敏、压成一行、限长）。"""
    try:
        raw = exc.read().decode("utf-8", "replace")
    except Exception:  # pragma: no cover - 读取失败时退化为空
        return ""
    # 先对整段原始报文脱敏：任何字段里出现密钥都不会被带出去
    raw = redact(raw)
    text = raw.strip()
    if not text:
        return ""
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                parts = [
                    str(error.get(key))
                    for key in ("message", "type", "code")
                    if error.get(key)
                ]
                text = " / ".join(parts)
            elif isinstance(error, str):
                text = error
    except json.JSONDecodeError:
        pass
    text = redact(text)
    text = " ".join(text.split())
    return text[:200]


def sanitize_filename(name: str, default: str = "image.jpg") -> str:
    """把文件名限制在 ``\\w``、``.``、``-`` 白名单内。

    文件名会写进 multipart 的 ``Content-Disposition`` 头，来源是平台下发的
    消息段（不可信），因此必须转义：引号、换行、路径分隔符等都可能破坏
    表单结构甚至注入额外的头部字段。

    会尽量保留扩展名，例如 ``"a/b'\\"c.png"`` -> ``"ac.png"``。
    """
    raw = str(name or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    # 拆出扩展名并分别过滤，避免扩展名里的非法字符导致整个后缀被丢掉
    stem, dot, ext = raw.rpartition(".")
    if not dot:
        stem, ext = raw, ""
    stem = _FILENAME_UNSAFE.sub("", stem)
    ext = _FILENAME_UNSAFE.sub("", ext)
    safe = f"{stem}.{ext}" if stem and ext else (stem or ext)
    if not safe or safe in {".", ".."}:
        return default
    return safe[: _FILENAME_MAX_LENGTH]


def redact(text: object) -> str:
    """抹掉文本里的密钥与 URL 认证信息。

    代理地址常写成 ``http://user:password@host:port``，这类文本会经
    「网络错误：…」「代理配置无效：…」以及日志回给用户，必须先脱敏。
    """
    cleaned = _URL_CREDENTIALS.sub(lambda m: f"{m.group('scheme')}***@", str(text))
    return _KEY_SHAPED.sub("sk-***", cleaned)


def validate_proxy(proxy: str) -> str:
    """校验代理地址，返回可用的代理 URL；格式非法时抛 :class:`ValueError`。

    只接受 http/https：标准库的 ProxyHandler 不支持 socks5，与其静默失败，
    不如给出可操作的提示。
    """
    proxy = str(proxy or "").strip()
    if not proxy:
        return ""
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    parsed = urllib.parse.urlsplit(proxy)
    if parsed.scheme.lower() not in PROXY_SCHEMES or not parsed.hostname:
        raise ValueError(f"unsupported proxy: {redact(proxy)}")
    return proxy


def get_opener(
    proxy: str, ca_bundle: str = "", ssl_verify: bool = True
) -> urllib.request.OpenerDirector:
    """按代理与证书配置返回（并缓存）一个 opener。

    - ``proxy`` 为具体地址：显式走该代理，**不**读取系统代理环境变量，
      也就不会被 NO_PROXY 之类的设置意外截断；
    - ``proxy`` 为空串：等价于 ``urlopen`` 的默认行为，沿用系统代理；
    - ``proxy`` 为 :data:`DIRECT_MARKER`：显式直连，忽略系统代理；
    - ``ca_bundle`` 非空时用指定 PEM；否则优先用 certifi 的 CA 包。
    """
    base_key = DIRECT_MARKER if proxy == DIRECT_MARKER else (proxy or "__env__")
    key = f"{base_key}|{ca_bundle}|{ssl_verify}"
    opener = _OPENER_CACHE.get(key)
    if opener is None:
        if proxy == DIRECT_MARKER:
            proxy_handler = urllib.request.ProxyHandler({})  # 显式直连
        elif proxy:
            proxy_handler = urllib.request.ProxyHandler(
                {"http": proxy, "https": proxy}
            )
        else:
            proxy_handler = urllib.request.ProxyHandler()  # 沿用系统代理
        ssl_handler = urllib.request.HTTPSHandler(
            context=build_ssl_context(ca_bundle, ssl_verify)
        )
        opener = urllib.request.build_opener(proxy_handler, ssl_handler)
        _OPENER_CACHE[key] = opener
    return opener


@dataclass
class DetectionResult:
    """一次 Content Provenance 检测的结论。"""

    #: True=检测到 OpenAI 水印；False=未检测到
    detected: bool = False
    #: API 返回的原始 results 列表
    raw_results: list[dict] = field(default_factory=list)
    #: 命中的信号类型，如 ["c2pa"]
    signals: list[str] = field(default_factory=list)
    #: 命中的模型名 / 签发方（可能为空）
    models: list[str] = field(default_factory=list)
    #: 出错的简要说明（None 表示调用成功）
    error: str | None = None
    #: 附加细节文本（show_details 时展示）
    details: str = ""
    #: 面向用户的整条提示（如限流/额度/Key 失效），优先级高于 error
    notice: str | None = None
    #: 本次失败建议的冷却秒数，>0 表示应暂停后续调用
    retry_after: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.notice is None


@dataclass
class SightengineResult:
    """一次 Sightengine genai 检测的结论。"""

    #: 模型给出的 AI 生成概率（0-1）；None 表示没有拿到有效分数
    score: float | None = None
    #: 出错的简要说明（None 表示调用成功）
    error: str | None = None
    #: 面向用户的整条提示（如限流/鉴权/未配置），优先级高于 error
    notice: str | None = None
    #: 本次失败建议的冷却秒数，>0 表示应暂停后续调用
    retry_after: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.notice is None and self.score is not None


def sightengine_verdict(score: float) -> str:
    """把 0-1 的 AI 生成概率翻译成三档结论。"""
    if score >= SIGHTENGINE_LIKELY_THRESHOLD:
        return "很像 AI 生成。"
    if score >= SIGHTENGINE_UNLIKELY_THRESHOLD:
        return "看不出来。"
    return "不像 AI 生成。"


def sightengine_confidence(score: float) -> str:
    """把 0-1 的 AI 生成概率显示成百分比（置信度）。"""
    percent = max(0.0, min(float(score), 1.0)) * 100
    return f"{percent:.0f}%"


class AIImageDetector(Star):
    """检测 OpenAI 来源水印；可选 Sightengine 视觉模型补充判断。"""

    def __init__(self, context: Context, config: dict | None = None) -> None:
        super().__init__(context)
        self.config = config or {}
        #: SDK 一旦调用失败（例如版本过旧）就不再重复尝试
        self._sdk_unusable = False
        #: 串行化检测请求：冷却检查与请求占位必须原子（见 _check_image）
        self._check_lock: asyncio.Lock | None = None
        #: Sightengine 补充检测单独一把锁，双方互不阻塞
        self._sightengine_lock: asyncio.Lock | None = None

    # ------------------------------------------------------------------ #
    # 配置读取
    # ------------------------------------------------------------------ #
    def _cfg(self, key: str, default=None):
        value = self.config.get(key, default)
        return default if value is None else value

    def _api_base(self) -> str:
        base = str(self._cfg("api_base", DEFAULT_API_BASE)).strip() or DEFAULT_API_BASE
        return base.rstrip("/")

    def _max_images(self) -> int:
        try:
            value = int(self._cfg("max_images_per_message", DEFAULT_MAX_IMAGES))
        except (TypeError, ValueError):
            value = DEFAULT_MAX_IMAGES
        return max(1, min(value, MAX_IMAGES_HARD_LIMIT))

    def _timeout(self) -> float:
        try:
            value = float(self._cfg("timeout_seconds", DEFAULT_TIMEOUT))
        except (TypeError, ValueError):
            value = DEFAULT_TIMEOUT
        return max(5.0, min(value, 300.0))

    def _proxy(self) -> str:
        """返回校验后的代理地址；格式不支持时抛 :class:`ValueError`。

        留空时返回空串，由 :func:`get_opener` 决定是沿用系统代理还是直连。
        """
        return validate_proxy(str(self._cfg("proxy", "") or ""))

    def _ca_bundle(self) -> str:
        """返回自定义 CA 证书路径；相对路径按插件目录解析。"""
        path = str(self._cfg("ca_bundle", "") or "").strip()
        if path and not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        return path

    def _ssl_verify(self) -> bool:
        """是否校验 HTTPS 证书（默认开启）。"""
        return bool(self._cfg("ssl_verify", True))

    def _get_opener(self):
        """按当前代理与证书配置取 opener；配置非法时抛 :class:`ValueError`。"""
        proxy = self._proxy()
        ca_bundle = self._ca_bundle()
        ssl_verify = self._ssl_verify()
        if not proxy and not self._cfg("use_env_proxy", True):
            # 既没配代理，也不允许沿用系统代理 -> 显式直连
            return get_opener(DIRECT_MARKER, ca_bundle, ssl_verify)
        return get_opener(proxy, ca_bundle, ssl_verify)

    def _get_api_key(self) -> str | None:
        """从插件配置里读取 API Key，未配置时返回 None。"""
        key = str(self._cfg("openai_api_key", "") or "").strip()
        return key or None

    def _sightengine_enabled(self) -> bool:
        """Sightengine 补充检测是否开启（默认关闭）。"""
        return bool(self._cfg("sightengine_enabled", False))

    def _sightengine_credentials(self) -> tuple[str, str]:
        """返回 Sightengine 的 (API user, API secret)，未填写时为空串。"""
        user = str(self._cfg("sightengine_api_user", "") or "").strip()
        secret = str(self._cfg("sightengine_api_secret", "") or "").strip()
        return user, secret

    # ------------------------------------------------------------------ #
    # 图片收集
    # ------------------------------------------------------------------ #
    def _collect_images(self, event: AstrMessageEvent) -> list[Image]:
        """优先取本条消息里的图片，其次取被引用消息里的图片。"""
        messages = event.get_messages()
        images = [item for item in messages if isinstance(item, Image)]
        if images:
            return images

        for component in messages:
            if isinstance(component, Reply) and component.chain:
                images = [item for item in component.chain if isinstance(item, Image)]
                if images:
                    return images
        return []

    async def _resolve_image(self, image: Image) -> tuple[bytes, str]:
        """把消息段里的图片解析成 (字节内容, 建议文件名)。

        返回值中的文件名只用于 multipart 表单，OpenAI 依据内容判断格式。
        """
        raw_path = getattr(image, "path", "") or ""
        try:
            path = await image.convert_to_file_path()
        except Exception as exc:
            logger.debug(f"图片转本地路径失败，回落 base64：{exc}")
            return await self._resolve_image_via_base64(image)

        if not path:
            return await self._resolve_image_via_base64(image)

        try:
            data = await asyncio.to_thread(self._read_file, path)
        except ImageTooLargeError:
            raise
        except OSError as exc:
            logger.warning(f"读取图片文件失败：{path}（{exc}）")
            return await self._resolve_image_via_base64(image)

        return data, self._guess_filename(path, raw_path)

    async def _resolve_image_via_base64(self, image: Image) -> tuple[bytes, str]:
        encoded = await image.convert_to_base64()
        if encoded.startswith("data:"):
            header, _, payload = encoded.partition(",")
            mime = header[5:].split(";")[0] or "image/jpeg"
            suffix = mimetypes.guess_extension(mime) or ".jpg"
            # 先按 base64 长度估算解码后大小，避免为超限图片分配大块内存
            ensure_within_size_limit(len(payload) * 3 // 4)
            data = base64.b64decode(payload)
            ensure_within_size_limit(len(data))
            return data, sanitize_filename(f"image{suffix}")
        if encoded.startswith("base64://"):
            encoded = encoded[len("base64://") :]
        ensure_within_size_limit(len(encoded) * 3 // 4)
        data = base64.b64decode(encoded)
        ensure_within_size_limit(len(data))
        return data, "image.jpg"

    @staticmethod
    def _read_file(path: str) -> bytes:
        """读取图片文件；超过上限时直接拒绝，不把整个文件读进内存。"""
        ensure_within_size_limit(os.path.getsize(path))
        with open(path, "rb") as handle:
            data = handle.read()
        # 文件在读取过程中变大等边界情况，以实际读到的长度为准
        ensure_within_size_limit(len(data))
        return data

    @staticmethod
    def _guess_filename(path: str, fallback: str = "") -> str:
        """从路径推断上传用的文件名（纯展示用途，非可信输入）。"""
        for candidate in (path, fallback):
            if not candidate:
                continue
            name = PurePosixPath(str(candidate).replace("\\", "/")).name
            if name and "." in name:
                return sanitize_filename(name)
        return "image.jpg"

    # ------------------------------------------------------------------ #
    # 调用 OpenAI Content Provenance API
    # ------------------------------------------------------------------ #
    def _get_check_lock(self) -> asyncio.Lock:
        """惰性创建检测用的互斥锁（只能在事件循环内首次获取）。"""
        if self._check_lock is None:
            self._check_lock = asyncio.Lock()
        return self._check_lock

    def _get_sightengine_lock(self) -> asyncio.Lock:
        """惰性创建 Sightengine 检测用的互斥锁。"""
        if self._sightengine_lock is None:
            self._sightengine_lock = asyncio.Lock()
        return self._sightengine_lock

    async def _check_image(
        self, data: bytes, filename: str, api_key: str
    ) -> DetectionResult:
        if not data:
            return DetectionResult(error="图片内容为空")

        # 冷却检查与请求占位必须原子：否则并发触发时多个调用会同时通过
        # 冷却检查、一起打向接口，既放大限流又浪费配额。整段加锁后，
        # 同一时刻只有一次检测在途，后到的调用会看到刚设置的冷却并直接返回。
        async with self._get_check_lock():
            return await self._check_image_locked(data, filename, api_key)

    async def _check_image_locked(
        self, data: bytes, filename: str, api_key: str
    ) -> DetectionResult:
        remaining = cooldown_remaining()
        if remaining > 0:
            # 双重保险：即使调用方漏了检查，也不在冷却期内浪费配额
            return DetectionResult(
                notice=cooldown_message(_format_wait(remaining)),
                error="cooldown",
                retry_after=remaining,
            )

        # SDK 无法读取插件的 ca_bundle / ssl_verify 设置；配置了自定义证书
        # 或关闭校验时直接走 HTTP 实现，避免 SDK 先失败一次。
        if (
            AsyncOpenAI is not None
            and not self._sdk_unusable
            and not self._ca_bundle()
            and self._ssl_verify()
        ):
            try:
                return await self._check_image_with_sdk(data, filename, api_key)
            except Exception as exc:  # noqa: BLE001 - 兜底到 HTTP 实现
                if _looks_like_rate_limit(exc):
                    # 限流时绝不能落到 HTTP 再打一次，否则等于双倍消耗配额
                    return self._sdk_rate_limit_result(exc)

                # 常见情况：环境里的 openai 版本较旧，没有 content_provenance_checks。
                # AstrBot 会锁定核心已安装的 openai 版本，插件不应也不能升级它，
                # 因此这里只提示一次并始终使用插件自带的实现。
                self._sdk_unusable = True
                logger.info(
                    f"环境中的 openai SDK 不可用于内容溯源接口（{exc!r}），"
                    "已改用插件自带的请求实现，功能不受影响。"
                )

        return await asyncio.to_thread(
            self._check_image_with_http, data, filename, api_key
        )

    def _sdk_rate_limit_result(self, exc: Exception) -> DetectionResult:
        """SDK 抛出的限流/额度异常 -> 与 HTTP 路径一致的提示与冷却。"""
        status = getattr(exc, "status_code", None)
        text = f"{exc}"
        lowered = text.lower()
        is_quota = status == 403 or any(m in lowered for m in _QUOTA_MARKERS)

        if is_quota:
            seconds = start_cooldown(QUOTA_COOLDOWN, "insufficient_quota")
            return DetectionResult(
                notice=_MSG_QUOTA_EXHAUSTED,
                error="sdk insufficient_quota",
                retry_after=seconds,
            )

        wait = 0.0
        response = getattr(exc, "response", None)
        if response is not None:
            wait = _parse_retry_after(getattr(response, "headers", None))
        if wait <= 0:
            wait = DEFAULT_RATE_LIMIT_COOLDOWN
        seconds = start_cooldown(wait, "rate_limited")
        logger.warning(f"OpenAI SDK 报限流，冷却 {seconds:.0f}s")
        return DetectionResult(
            notice=rate_limited_message(_format_wait(seconds)),
            error="sdk rate_limited",
            retry_after=seconds,
        )

    async def _check_image_with_sdk(
        self, data: bytes, filename: str, api_key: str
    ) -> DetectionResult:
        """通过官方 openai SDK 调用（可选路径）。

        需要 ``openai>=3.24.0``（该版本起才有 ``content_provenance_checks``）。
        关掉 SDK 自带的自动重试，避免限流时重复消耗配额；瞬时故障由
        ``_check_image_with_http`` 的退避逻辑负责，SDK 失败也会回落到那里。

        客户端持有 httpx 连接池，必须关闭：既要在正常路径关闭，也要在
        抛异常（例如版本过旧没有该接口）时关闭，否则每次调用都会泄漏连接。
        """
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=self._api_base(),
            timeout=self._timeout(),
            max_retries=0,
        )
        try:
            # SDK 的 multipart 上传依赖文件对象的 name 作为 filename
            stream = io.BytesIO(data)
            stream.name = filename
            response = await client.content_provenance_checks.create(file=stream)
            payload = (
                response.model_dump() if hasattr(response, "model_dump") else response
            )
        finally:
            await client.close()
        return self._parse_response(payload)

    def _build_request(self, data: bytes, filename: str, api_key: str):
        """构造一次 Content Provenance multipart 请求。"""
        boundary = f"----AstrBotAIImageDetector{uuid.uuid4().hex}"
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        body = b"".join(
            [
                f"--{boundary}\r\n".encode(),
                (
                    'Content-Disposition: form-data; name="file"; '
                    f'filename="{filename}"\r\n'
                ).encode(),
                f"Content-Type: {content_type}\r\n\r\n".encode(),
                data,
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        return urllib.request.Request(  # noqa: S310 - 端点来自配置，默认 https
            f"{self._api_base()}/content_provenance_checks",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )

    def _check_image_with_http(
        self, data: bytes, filename: str, api_key: str
    ) -> DetectionResult:
        """不依赖 openai SDK 的 multipart 实现（默认路径，标准库即可）。

        瞬时故障（5xx / 网络错误）最多重试 ``TRANSIENT_RETRY_ATTEMPTS`` 次；
        限流（429）与额度、鉴权问题**不重试**，直接返回带冷却建议的提示，
        避免在额度已经受限时继续消耗配额。

        请求经 :func:`get_opener` 发出的 opener，代理配置在进入线程池前就
        完成了校验，因此这里不会因为配置问题抛异常。
        """
        last_result: DetectionResult | None = None
        opener = self._get_opener()

        for attempt in range(TRANSIENT_RETRY_ATTEMPTS):
            request = self._build_request(data, filename, api_key)
            try:
                with opener.open(  # noqa: S310 - 端点来自配置，默认 https
                    request, timeout=self._timeout()
                ) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return self._parse_response(payload)
            except urllib.error.HTTPError as exc:
                result = self._http_error_result(exc)
                if exc.code < 500:
                    return result
                last_result = result
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if is_ssl_verify_error(exc):
                    return DetectionResult(
                        notice=MESSAGE_SSL_VERIFY_FAILED,
                        error="ssl_verify_failed",
                    )
                last_result = DetectionResult(
                    error=f"网络错误：{redact(exc)}"[:200]
                )
            except json.JSONDecodeError as exc:
                last_result = DetectionResult(error=f"响应解析失败：{exc}")

            if attempt < TRANSIENT_RETRY_ATTEMPTS - 1:
                wait = RETRY_BACKOFF_BASE * (2**attempt) + random.uniform(0, 0.5)
                error_hint = last_result.error if last_result else ""
                logger.warning(
                    f"Content Provenance 调用失败，{wait:.1f}s 后重试"
                    f"（{attempt + 1}/{TRANSIENT_RETRY_ATTEMPTS - 1}）：{error_hint}"
                )
                time.sleep(wait)

        assert last_result is not None
        if last_result.error and last_result.error.startswith("网络错误"):
            return last_result
        last_result.retry_after = SERVER_ERROR_COOLDOWN
        start_cooldown(SERVER_ERROR_COOLDOWN, "server_error")
        return last_result

    def _http_error_result(self, exc: urllib.error.HTTPError) -> DetectionResult:
        """把 HTTP 错误码翻译成「用户看得懂的提示 + 冷却建议」。

        401/403/429 属于不会因为重试而好转的情况，一律不重试。
        """
        code = int(exc.code)
        detail = _safe_error_message(exc)
        lowered = detail.lower()
        is_quota = any(marker in lowered for marker in _QUOTA_MARKERS)
        suffix = f"（{detail}）" if detail else ""

        if code == 401:
            return DetectionResult(notice=_MSG_UNAUTHORIZED + suffix, error=f"HTTP 401")

        if code == 403 and is_quota:
            seconds = start_cooldown(QUOTA_COOLDOWN, "insufficient_quota")
            return DetectionResult(
                notice=_MSG_QUOTA_EXHAUSTED + suffix,
                error="HTTP 403 insufficient_quota",
                retry_after=seconds,
            )

        if code == 403:
            return DetectionResult(notice=_MSG_FORBIDDEN + suffix, error="HTTP 403")

        if code == 429:
            wait = _parse_retry_after(exc.headers)
            if wait <= 0:
                wait = DEFAULT_RATE_LIMIT_COOLDOWN
            seconds = start_cooldown(wait, "rate_limited")
            logger.warning(f"Content Provenance 接口限流，冷却 {seconds:.0f}s")
            return DetectionResult(
                notice=rate_limited_message(_format_wait(seconds)) + suffix,
                error="HTTP 429 rate_limited",
                retry_after=seconds,
            )

        if code >= 500:
            return DetectionResult(
                notice=server_error_message(code) + suffix,
                error=f"HTTP {code}",
                retry_after=SERVER_ERROR_COOLDOWN,
            )

        return DetectionResult(
            notice=unexpected_status_message(code) + suffix,
            error=f"HTTP {code}",
        )

    def _parse_response(self, payload) -> DetectionResult:
        """把 API 响应翻译成「是否检测到 OpenAI 水印」。"""
        if not isinstance(payload, dict):
            return DetectionResult(error=f"响应格式异常：{payload!r}"[:200])

        raw_results = payload.get("results") or []
        if not isinstance(raw_results, list):
            raw_results = []

        detected_signals: list[str] = []
        models: list[str] = []
        blocks: list[str] = []

        for item in raw_results:
            if not isinstance(item, dict):
                continue
            signal = str(item.get("type") or "unknown")
            outcome = str(item.get("outcome") or "unknown")
            label = _SIGNAL_LABELS.get(signal, signal)

            model = item.get("model")
            issuer = item.get("issuer")
            validation = item.get("validation_state")
            generated_at = item.get("generated_at")

            is_detected = outcome == "detected"
            if is_detected and signal not in detected_signals:
                detected_signals.append(signal)
            # 只收 model：issuer 是签发方（例如 "OpenAI"），拿它当模型名会错
            if model and str(model) not in models:
                models.append(str(model))

            # 每个来源信号单独成块，字段缺失就整行省略，不写「未知」
            lines = [
                f"来源：{label}",
                f"状态：{_OUTCOME_LABELS.get(outcome, outcome)}",
            ]
            if model:
                lines.append(f"模型：{model}")
            if issuer:
                lines.append(f"签发方：{issuer}")
            if validation:
                lines.append(f"校验：{validation}")
            if generated_at:
                lines.append(f"生成时间：{generated_at}")
            blocks.append("\n".join(lines))

        details = "\n\n".join(blocks)
        if not blocks:
            details = "API 未返回任何来源信号结果"

        return DetectionResult(
            detected=bool(detected_signals),
            raw_results=[item for item in raw_results if isinstance(item, dict)],
            signals=detected_signals,
            models=models,
            details=details,
        )

    # ------------------------------------------------------------------ #
    # 调用 Sightengine AI 图像检测 API（补充检测，默认关闭）
    # ------------------------------------------------------------------ #
    async def _check_image_with_sightengine(
        self, data: bytes, filename: str
    ) -> SightengineResult:
        """把图片交给 Sightengine 的 genai 视觉模型。"""
        if not data:
            return SightengineResult(error="图片内容为空")

        if len(data) > SIGHTENGINE_MAX_IMAGE_BYTES:
            return SightengineResult(notice=MESSAGE_SIGHTENGINE_IMAGE_TOO_LARGE)

        api_user, api_secret = self._sightengine_credentials()
        if not api_user or not api_secret:
            return SightengineResult(notice=MESSAGE_SIGHTENGINE_NO_CREDENTIALS)

        # 与 OpenAI 一样：冷却检查与请求占位必须原子，避免并发时一起打向接口
        async with self._get_sightengine_lock():
            remaining = cooldown_remaining(PROVIDER_SIGHTENGINE)
            if remaining > 0:
                return SightengineResult(
                    notice=cooldown_message(_format_wait(remaining)),
                    error="cooldown",
                    retry_after=remaining,
                )
            return await asyncio.to_thread(
                self._check_sightengine_with_http,
                data,
                filename,
                api_user,
                api_secret,
            )

    def _build_sightengine_request(
        self, data: bytes, filename: str, api_user: str, api_secret: str
    ):
        """构造一次 Sightengine multipart 请求（凭据放在表单字段里）。"""
        boundary = f"----AstrBotSightengine{uuid.uuid4().hex}"
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        fields = (
            ("models", SIGHTENGINE_MODEL),
            ("api_user", api_user),
            ("api_secret", api_secret),
        )

        chunks: list[bytes] = []
        for name, value in fields:
            chunks.append(f"--{boundary}\r\n".encode())
            chunks.append(
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
            )
            chunks.append(str(value).encode())
            chunks.append(b"\r\n")
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                (
                    'Content-Disposition: form-data; name="media"; '
                    f'filename="{filename}"\r\n'
                ).encode(),
                f"Content-Type: {content_type}\r\n\r\n".encode(),
                data,
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )

        return urllib.request.Request(  # noqa: S310 - 固定官方 https 端点
            SIGHTENGINE_ENDPOINT,
            data=b"".join(chunks),
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

    def _check_sightengine_with_http(
        self, data: bytes, filename: str, api_user: str, api_secret: str
    ) -> SightengineResult:
        """标准库实现的 Sightengine 请求；瞬时故障重试，限流/鉴权不重试。"""
        last_result: SightengineResult | None = None
        opener = self._get_opener()

        for attempt in range(TRANSIENT_RETRY_ATTEMPTS):
            request = self._build_sightengine_request(
                data, filename, api_user, api_secret
            )
            try:
                with opener.open(  # noqa: S310 - 固定官方 https 端点
                    request, timeout=self._timeout()
                ) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return self._parse_sightengine_response(payload)
            except urllib.error.HTTPError as exc:
                result = self._sightengine_http_error_result(exc)
                if exc.code < 500:
                    return result
                last_result = result
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if is_ssl_verify_error(exc):
                    return SightengineResult(
                        notice=MESSAGE_SSL_VERIFY_FAILED,
                        error="ssl_verify_failed",
                    )
                last_result = SightengineResult(
                    error=f"网络错误：{redact(exc)}"[:200]
                )
            except json.JSONDecodeError as exc:
                last_result = SightengineResult(error=f"响应解析失败：{exc}")

            if attempt < TRANSIENT_RETRY_ATTEMPTS - 1:
                wait = RETRY_BACKOFF_BASE * (2**attempt) + random.uniform(0, 0.5)
                error_hint = last_result.error if last_result else ""
                logger.warning(
                    f"Sightengine 调用失败，{wait:.1f}s 后重试"
                    f"（{attempt + 1}/{TRANSIENT_RETRY_ATTEMPTS - 1}）：{error_hint}"
                )
                time.sleep(wait)

        assert last_result is not None
        if last_result.error and last_result.error.startswith("网络错误"):
            return last_result
        last_result.retry_after = SERVER_ERROR_COOLDOWN
        start_cooldown(SERVER_ERROR_COOLDOWN, "server_error", PROVIDER_SIGHTENGINE)
        return last_result

    def _sightengine_http_error_result(
        self, exc: urllib.error.HTTPError
    ) -> SightengineResult:
        """把 Sightengine 的 HTTP 错误码翻译成用户提示与冷却建议。"""
        code = int(exc.code)
        detail = _safe_error_message(exc)
        suffix = f"（{detail}）" if detail else ""

        if code in (401, 403):
            return SightengineResult(
                notice=MESSAGE_SIGHTENGINE_UNAUTHORIZED + suffix,
                error=f"HTTP {code}",
            )

        if code == 429:
            wait = _parse_retry_after(exc.headers)
            if wait <= 0:
                wait = DEFAULT_RATE_LIMIT_COOLDOWN
            seconds = start_cooldown(wait, "rate_limited", PROVIDER_SIGHTENGINE)
            logger.warning(f"Sightengine 接口限流，冷却 {seconds:.0f}s")
            return SightengineResult(
                notice=rate_limited_message(_format_wait(seconds), "Sightengine")
                + suffix,
                error="HTTP 429 rate_limited",
                retry_after=seconds,
            )

        if code >= 500:
            return SightengineResult(
                notice=server_error_message(code, "Sightengine") + suffix,
                error=f"HTTP {code}",
                retry_after=SERVER_ERROR_COOLDOWN,
            )

        return SightengineResult(
            notice=unexpected_status_message(code, "Sightengine") + suffix,
            error=f"HTTP {code}",
        )

    def _parse_sightengine_response(self, payload) -> SightengineResult:
        """从响应里取 AI 生成概率。

        当前官方响应把分数放在 ``type.ai_generated``；这里同时兼容
        ``genai.score`` / 顶层 ``ai_generated``，避免接口结构微调后直接失效。
        """
        if not isinstance(payload, dict):
            return SightengineResult(error=f"响应格式异常：{payload!r}"[:200])

        if payload.get("status") == "failure":
            error_block = payload.get("error")
            if isinstance(error_block, dict):
                detail = str(
                    error_block.get("message")
                    or error_block.get("type")
                    or "Sightengine 返回失败"
                )
            elif error_block:
                detail = str(error_block)
            else:
                detail = "Sightengine 返回失败"
            return SightengineResult(error=redact(detail)[:200])

        score = None
        type_block = payload.get("type")
        if isinstance(type_block, dict):
            score = type_block.get("ai_generated")
        if score is None:
            genai_block = payload.get("genai")
            if isinstance(genai_block, dict):
                score = genai_block.get("score", genai_block.get("ai_generated"))
        if score is None:
            score = payload.get("ai_generated")
        # 个别版本会把分数包成 {"score": ...}，统一取出数值
        if isinstance(score, dict):
            score = score.get("score", score.get("ai_generated"))

        try:
            value = float(score)
        except (TypeError, ValueError):
            return SightengineResult(error="响应中缺少 AI 生成概率")

        # 概率理应落在 0-1；异常值直接夹紧，避免显示层出现 120% 之类的数字
        return SightengineResult(score=max(0.0, min(value, 1.0)))

    # ------------------------------------------------------------------ #
    # 结果文案
    # ------------------------------------------------------------------ #
    def _compose_message(self, result: DetectionResult, show_details: bool) -> str:
        """组 OpenAI 水印结论：第一段是结论，第二段（可选）是检测明细。

        结论文案是固定模板，不再读配置：用户自定义文案会和「来源 / 模型 /
        明细」这些占位内容打架。
        """
        if result.notice:
            # 限流 / 额度 / Key 失效等：提示本身就是完整句子
            return result.notice

        if not result.ok:
            return "检测失败：" + str(result.error)

        if result.detected:
            model = next((item for item in result.models if item), "")
            if model:
                head = MESSAGE_OPENAI_DETECTED_WITH_MODEL.format(model=model)
            else:
                head = MESSAGE_OPENAI_DETECTED
        else:
            head = MESSAGE_OPENAI_NOT_DETECTED

        if show_details and result.details:
            return head + "\n\n" + MESSAGE_DETAILS_HEADER + "\n" + result.details
        return head

    def _compose_sightengine_message(self, result: SightengineResult) -> str:
        """组 Sightengine 结论：固定两行，不带检测明细。"""
        if result.notice:
            return result.notice

        if not result.ok:
            return "检测失败：" + str(result.error)

        assert result.score is not None
        return (
            f"视觉模型判断：{sightengine_verdict(result.score)}\n"
            f"置信度：{sightengine_confidence(result.score)}"
        )

    def _message_id(self, event: AstrMessageEvent) -> str:
        """取触发这条消息的 id，用于引用回复；取不到就返回空串。"""
        message_obj = getattr(event, "message_obj", None)
        return str(getattr(message_obj, "message_id", "") or "").strip()

    def _reply_result(self, event: AstrMessageEvent, text: str):
        """构造回复结果。

        - ``quote_reply`` 开启时，引用用户那条发「/AI吗」的消息
        - ``reply_with_at`` 开启时，在正文前 @ 提问者
        - 两者都关就是普通纯文本回复
        """
        body = text
        if self._cfg("reply_with_at", False):
            body = "@" + str(event.get_sender_name()) + " " + text

        chain: list = []
        if self._cfg("quote_reply", True):
            message_id = self._message_id(event)
            if message_id:
                chain.append(Reply(id=message_id))
        chain.append(Plain(body))

        builder = getattr(event, "chain_result", None)
        if callable(builder):
            return builder(chain)
        # 极端情况下平台事件没有 chain_result，退化成纯文本
        return event.plain_result(body)

    @staticmethod
    def _config_error_message(exc: ValueError) -> str:
        """把配置类异常翻译成给用户看的提示。"""
        if isinstance(exc, SSLConfigError):
            return MESSAGE_CA_BUNDLE_INVALID
        if "unsupported proxy" in str(exc) or "socks" in str(exc).lower():
            return MESSAGE_PROXY_UNSUPPORTED
        return MESSAGE_PROXY_INVALID

    # ------------------------------------------------------------------ #
    # 事件入口
    # ------------------------------------------------------------------ #
    async def _resolve_image_or_notice(self, image: Image) -> tuple[bytes, str, str]:
        """解析图片；失败时返回 ``(b"", "", 提示文案)``，由调用方直接回复。"""
        try:
            data, filename = await self._resolve_image(image)
            return data, filename, ""
        except ImageTooLargeError as exc:
            logger.info(f"图片超过大小上限，已跳过：{exc}")
            return b"", "", MESSAGE_IMAGE_TOO_LARGE
        except Exception as exc:  # noqa: BLE001 - 任何图片解析异常都提示用户
            logger.error(f"读取图片失败：{exc!r}")
            return b"", "", MESSAGE_DOWNLOAD_FAILED

    async def _detect_image(
        self,
        data: bytes,
        filename: str,
        api_key: str,
        show_details: bool,
    ) -> tuple[str, float]:
        """检测一张图片，返回 ``(回复文案, 建议冷却秒数)``。

        OpenAI 水印优先：检测到就直接回复；未检测到且开启 Sightengine 时，
        再用视觉模型补充判断。OpenAI 调用失败时不改用 Sightengine，避免把
        鉴权、额度等问题掩盖成一次普通的视觉检测。
        """
        result = await self._check_image(data, filename, api_key)
        if not result.ok or result.detected:
            return self._compose_message(result, show_details), result.retry_after
        if not self._sightengine_enabled():
            return self._compose_message(result, show_details), result.retry_after

        sightengine_result = await self._check_image_with_sightengine(data, filename)
        return (
            self._compose_sightengine_message(sightengine_result),
            sightengine_result.retry_after,
        )

    # 指令由 AstrBot 的 CommandFilter 匹配：群聊发送 /AI吗 时会命中 / 唤醒前缀，
    # 不需要额外 @机器人；这里不检查 At 消息段。
    @filter.command(TRIGGER_COMMAND, alias=TRIGGER_COMMAND_ALIASES)
    async def on_image_check(self, event: AstrMessageEvent):
        """收到 /AI吗 指令时检测图片水印。"""
        # 指令本身不会被交给默认 LLM；这两句是双保险，防止某些管道仍然续接
        should_call_llm = getattr(event, "should_call_llm", None)
        if callable(should_call_llm):
            should_call_llm(False)
        stop_event = getattr(event, "stop_event", None)
        if callable(stop_event):
            stop_event()

        images = self._collect_images(event)
        if not images:
            yield self._reply_result(event, MESSAGE_NO_IMAGE)
            return

        max_images = self._max_images()
        if len(images) > max_images:
            logger.info(f"消息包含 {len(images)} 张图片，只检测前 {max_images} 张")
            images = images[:max_images]

        api_key = self._get_api_key()
        if not api_key:
            yield self._reply_result(event, MESSAGE_NO_API_KEY)
            return

        # 处于限流/额度冷却期内：直接告知，不再发起请求（避免继续消耗配额）
        remaining = cooldown_remaining(PROVIDER_OPENAI)
        if remaining > 0:
            logger.info(
                f"OpenAI 接口冷却中（剩余 {remaining:.0f}s，"
                f"原因 {cooldown_reason(PROVIDER_OPENAI)}），跳过本次检测"
            )
            yield self._reply_result(
                event, cooldown_message(_format_wait(remaining))
            )
            return

        show_details = bool(self._cfg("show_details", False))
        if self._cfg("notify_on_start", False):
            yield self._reply_result(
                event, f"正在检测 {len(images)} 张图片，请稍候…"
            )

        for position, image in enumerate(images):
            data, filename, notice = await self._resolve_image_or_notice(image)
            if notice:
                yield self._reply_result(event, notice)
                continue

            try:
                text, retry_after = await self._detect_image(
                    data, filename, api_key, show_details
                )
            except ValueError as exc:
                # 代理等配置问题：提示用户改配置，不要当成"检测失败"的原始报错
                logger.warning(f"插件配置有误：{exc}")
                yield self._reply_result(event, self._config_error_message(exc))
                break
            except Exception as exc:  # noqa: BLE001 - 兜底，避免插件崩溃
                logger.error(f"图片检测失败：{exc!r}")
                safe = redact(f"{type(exc).__name__}: {exc}")
                yield self._reply_result(event, "检测失败：" + safe[:200])
                continue

            yield self._reply_result(event, text)

            if retry_after > 0:
                # 已进入冷却：剩余图片不再尝试，避免把配额浪费在注定失败的请求上
                logger.info(
                    f"接口限流/不可用（建议冷却 {retry_after:.0f}s），"
                    f"跳过本批剩余 {len(images) - position - 1} 张图片"
                )
                break

    async def terminate(self) -> None:
        """插件卸载 / 重载时调用。"""
        logger.debug("astrbot_plugin_ai_image_detector 已卸载")
