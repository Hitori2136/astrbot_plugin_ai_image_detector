# astrbot_plugin_ai_image_detector

发送 `/AI吗` + 图片，检测 OpenAI 来源水印；可选 Sightengine 补充判断。

## 使用

| 方式 | 操作 |
| --- | --- |
| 同条消息 | 图片与 `/AI吗` 一起发送 |
| 引用消息 | 引用图片消息后发送 `/AI吗` |

GIF 默认只用 OpenAI 检测，接口不支持时只检测首帧。

## 配置

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `openai_api_key` | 空 | OpenAI API Key |
| `api_base` | `https://api.openai.com/v1` | OpenAI 接口地址 |
| `openai_gif_first_frame` | 否 | OpenAI 只检测 GIF 首帧 |
| `proxy` | 空 | 代理，例如 `http://127.0.0.1:7890` |
| `use_env_proxy` | 是 | 代理留空时沿用系统代理 |
| `ca_bundle` | 空 | 自定义 CA 证书（PEM）路径 |
| `ssl_verify` | 是 | 校验 HTTPS 证书 |
| `sightengine_enabled` | 否 | 启用 Sightengine 补充检测 |
| `sightengine_gif_enabled` | 否 | 允许上传 GIF 到 Sightengine，需开启补充检测 |
| `sightengine_api_user` | 空 | Sightengine API user |
| `sightengine_api_secret` | 空 | Sightengine API secret |
| `quote_reply` | 是 | 引用触发消息 |
| `reply_with_at` | 否 | 回复时 @ 提问者 |
| `max_images_per_message` | `1` | 最多检测几张（1–5） |
| `timeout_seconds` | `30` | 请求超时（5–300 秒） |
| `notify_on_start` | 否 | 检测前先发提示 |
| `show_details` | 否 | 仅 OpenAI：附检测明细 |

### 调用额度

Sightengine API key 可在 [Sightengine 控制台](https://dashboard.sightengine.com/api-credentials) 申请。

| 项目 | 免费套餐 |
| --- | --- |
| 每月上限 | 2000 次操作（约 400 次检测） |
| 每日上限 | 500 次操作（约 100 次检测） |
| 单张静态图检测 | 5 次操作 |

以上按静态图估算，动图可能消耗大量额度。

OpenAI Content Provenance API 无调用次数上限，但有速率限制。

## 回复

| 情况 | 回复 |
| --- | --- |
| 检测到 OpenAI 水印 | `图片由 OpenAI 的 AI 生成。` |
| 检测到且有模型名 | `图片由 OpenAI 的 {模型} 生成。` |
| 未检测到 | `未检测到任何 OpenAI 来源水印。` |

OpenAI 未检出且 Sightengine 补充检测成功时：

```text
未检测到任何 OpenAI 来源水印。
视觉模型判断：很像 AI 生成。
模型评分：0.99 / 1
```

| 模型评分 | 判断 |
| --- | --- |
| ≥ 0.8 | 很像 AI 生成。 |
| 0.4–0.8 | 看不出来。 |
| < 0.4 | 不像 AI 生成。 |

模型评分越高，越可能是 AI 生成。

## 注意

- OpenAI 连接失败时，按提示检查网络、代理或接口地址。
- 被审查文件会上传到对应服务器，请勿上传涉密、涉及隐私、违法违规等的文件。
- 回复「未检测到」或 「不像 AI 生成」等不完全代表不是 AI 生成，结论仅供参考。

## 致谢

本项目的灵感来自 [@linyuchen](https://github.com/linyuchen) 的 [lucky-lillia-plugin-aiimgdetector](https://github.com/linyuchen/lucky-lillia-plugin-aiimgdetector)，感谢原作者。

## 许可证

MIT
