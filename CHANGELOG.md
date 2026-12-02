# Changelog

## [0.2.2] - 2026-12-02

- Sightengine 回复中的「置信度」改为「模型评分」。

## [0.2.1] - 2026-12-02

- 修复部分服务器上 HTTPS 证书校验失败的问题。

## [0.2.0] - 2026-12-02

- 增加可选的 Sightengine 检测，默认关闭；OpenAI 未检出时补充判断，需填写 API user / secret。
- 调整回复结构。

## [0.1.0] - 2026-11-10

- `/AI吗` 指令，支持同条消息图片或引用图片。
- 调用 OpenAI Content Provenance API 检测 C2PA / SynthID 水印。
- 回复结论与可选检测明细。
