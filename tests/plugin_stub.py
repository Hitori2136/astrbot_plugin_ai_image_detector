"""只替代加载插件所需的 AstrBot API。"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock


class Star:
    def __init__(self, context):
        pass


stubs = {
    "astrbot.api": SimpleNamespace(logger=Mock()),
    "astrbot.api.event": SimpleNamespace(
        AstrMessageEvent=object,
        filter=SimpleNamespace(command=lambda *a, **kw: lambda fn: fn),
    ),
    "astrbot.api.message_components": Mock(),
    "astrbot.api.star": SimpleNamespace(Context=object, Star=Star),
}
# 只还原 AstrBot 模块，确保插件与测试使用同一份标准库异常类型。
previous = {name: sys.modules[name] for name in stubs if name in sys.modules}
sys.modules.update(stubs)
try:
    import main as plugin
finally:
    for name in stubs:
        sys.modules.pop(name, None)
    sys.modules.update(previous)
