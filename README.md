# 智慧树 OCS × 多模型 AI 答题与核对控制台

基于 **Flask + SQLite + 原生 Web** 的本地答题辅助与人工核对系统。配合浏览器中的 **OCS 网课助手（OCS v5.9.0）**，将题目发送给所选 AI 服务商，并提供人工介入、选项乱序匹配、答题记录、旗舰模型重算和 Markdown 报告导出。

支持 **DeepSeek、阿里云百炼（通义千问）、智谱 GLM、小米 MiMo**，四家平台分别保存配置，无需修改 OCS 即可切换。

> 请在提交前逐题核对 AI 答案与解析，并关闭 OCS 自动提交功能，最终由你本人确认后手动提交作业。

## 功能特性

- **多服务商接入**：四家 AI 平台使用独立适配器，分别处理认证、接口地址和请求参数。
- **同步最新模型**：内置推荐模型，支持在线刷新模型列表，也允许直接输入未来发布的新模型 ID。
- **思考能力适配**：支持思考开关、DeepSeek 推理力度、强制思考模型，以及 MiMo SSE 流式响应聚合。
- **可靠的答案匹配**：选择题返回选项内容而非字母；缓存命中时会按当前选项顺序重新映射索引。
- **自动图片题识别**：复用 OCS 图片题优化，自动上传题干/选项图片与 `[图片N]` 占位符，支持图片缓存、预览和携带原图重算。
- **人工介入保护**：AI 不确定时暂停等待人工确认，或直接跳过并标红；支持声音提醒和网页置顶提示。
- **明确的错误分类**：API Key 无效、限流、超时、网络错误和响应解析失败会明确提示，不会误入人工等待。
- **多平台缓存隔离**：按题目、服务商、模型和课程提示隔离缓存，切换平台后不会沿用旧平台答案。
- **提交前完整核对**：记录题干、选项、答案、置信度、服务商、模型和思考过程，支持人工修改与旗舰模型重算。
- **旧版本平滑升级**：自动迁移旧 DeepSeek 配置和 SQLite 数据表，保留原有答题记录。

## 工作流程

```text
OCS 搜题请求
    ↓
检查同题缓存（服务商 + 模型 + 课程提示）
    ↓
调用所选 AI 服务商
    ↓
答案 JSON 解析与选项索引校验
    ↓
高置信度：返回 OCS
低置信度：等待人工确认 / 跳过并标红
技术故障：返回明确错误
    ↓
SQLite 保存记录 → Web 控制台核对 → 导出报告 → 手动提交
```

## 支持的服务商与模型

模型信息核对日期：**2026-12-15**。

| 服务商 | 内置推荐模型 | 默认 Base URL |
| --- | --- | --- |
| DeepSeek | `deepseek-flash`、`deepseek-v4-pro` | `https://api.deepseek.com` |
| 阿里百炼 | `qwen4-max`、`qwen3.7-plus`、`qwen3.8-flash` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| 智谱 GLM | `glm-5.4`、`glm-5.3`、`glm-5.3-flash`、`glm-5.3-flashx`、`glm-4.7-flash` | `https://open.bigmodel.cn/api/paas/v4` |
| 小米 MiMo | `mimo-v2.6-pro`、`mimo-v2.6-flash`、`mimo-v2.6-pro-ultraspeed` | `https://api.xiaomimimo.com/v1` |

### 模型使用建议

| 使用需求 | 建议选择 |
| --- | --- |
| DeepSeek 日常快速答题 | `deepseek-flash` |
| DeepSeek 复杂题目重算 | `deepseek-v4-pro` |
| 阿里百炼均衡答题 | `qwen3.7-plus` |
| 阿里百炼效果优先 | `qwen4-max` |
| GLM 日常答题 | `glm-5.3-flash` |
| GLM 复杂推理 | `glm-5.4` |
| MiMo 日常答题 | `mimo-v2.6-flash` |
| MiMo 复杂题目或极速重算 | `mimo-v2.6-pro` / `mimo-v2.6-pro-ultraspeed` |

**DeepSeek 更新说明：**2026-12-14 发布的 V4.1-Flash-1214 仍使用 `deepseek-flash` 作为 API 模型名，不要填写不存在的 `deepseek-flash-1214`。项目已同步版本说明，并支持 `low / high / max` 推理力度。

平台刚发布的新模型可以直接填写模型 ID，也可以先点击控制台的“刷新模型列表”。在线刷新依赖平台是否开放模型列表接口，失败时会保留内置模型。

## 快速开始

### 1. 环境要求

- Python 3.10+
- OCS 网课助手 v5.9.0
- 至少一家 AI 服务商的 API Key
- 无需 Node.js、npm 或前端构建

### 2. 下载并安装依赖

```bash
git clone https://github.com/nanyaozhi/zhihuishu-ocs-ai.git
cd zhihuishu-ocs-ai
python -m pip install -r requirements.txt
```

### 3. 启动服务

```bash
python app.py
```

Windows 用户也可以直接双击 `start.bat`。

默认控制台地址：

```text
http://127.0.0.1:8765
```

### 4. 配置 AI 服务商

在控制台顶部完成以下操作：

1. 选择 **AI 服务商**。
2. 填写对应的 **API Key**。
3. Base URL 通常保持默认；使用代理或特殊地域地址时再修改。
4. 选择推荐模型，或直接输入模型 ID。
5. 根据需要设置思考模式、推理力度、课程提示和置信度阈值。
6. 点击 **保存配置**，再点击 **测试当前服务连通**。

四家平台的 Key、Base URL 和模型分别保存，切换服务商时不会互相覆盖。

也可以使用环境变量：复制 `.env.example` 为 `.env`，然后填写对应配置。

| 服务商 | API Key 环境变量 | 模型环境变量 |
| --- | --- | --- |
| DeepSeek | `DEEPSEEK_API_KEY` | `DEEPSEEK_MODEL` |
| 阿里百炼 | `DASHSCOPE_API_KEY` | `DASHSCOPE_MODEL` |
| 智谱 GLM | `GLM_API_KEY`（也支持 `ZAI_API_KEY`） | `GLM_MODEL` |
| 小米 MiMo | `MIMO_API_KEY` | `MIMO_MODEL` |

通过 `AI_PROVIDER` 设置默认服务商，可选值为 `deepseek / qwen / glm / mimo`。网页中已有保存配置时，以 `data/settings.json` 为准。

## 配置 OCS v5.9.0

1. 在控制台点击 **复制 OCS 题库配置**，也可以直接使用项目中的 `ocs_answerer_config.json`。
2. 打开智慧树页面左侧的 OCS 悬浮面板，将 JSON 粘贴到 **题库配置** 并保存。
3. 在作业/考试设置中：
   - **关闭自动提交/自动交卷**，仅保存答案和进入下一题。
   - 可将 OCS 答题间隔设置为 `2~4` 秒，与服务端随机间隔配合。
   - 使用“暂停挂起等待人工确认”时，将 OCS 搜题超时调大到 `120` 秒以上；否则可改用“直接跳过并标红”。
4. 首次请求本地服务时，如果篡改猴弹出跨域确认，请允许访问。
5. 全部题目完成后，在控制台逐题核对，最后由你本人在智慧树页面点击“提交作业”。

## 图片题和图表题

项目已接入 OCS 原生图片题优化，无需手动截图或上传：

1. 在 OCS 设置中开启 **图片题优化**。
2. 在控制台重新点击 **复制 OCS 题库配置**，替换旧配置并保存。
3. 选择模型时确认下方能力提示包含“支持图片题”。
4. OCS 会自动提取题干和选项图片，转换为 Base64，并把图片 URL 替换为 `[图片1]`、`[图片2]` 等占位符。
5. 后端将文字、图片和占位对应关系一起发送给视觉模型，控制台可查看缩略图、点击放大，并在重算时自动携带原图。

处理限制与保护：

- 每题最多 4 张图片，支持 PNG、JPEG、WebP；单张最大 5MB，总计最大 15MB。
- 未收到完整图片、图片格式不匹配、选项数量不一致或模型不支持视觉时，会明确返回错误，不会静默丢图作答。
- 缓存包含图片 SHA-256，同文不同图不会共用答案；选项乱序仍会重新映射索引。
- 图片按内容摘要保存在 `data/media/`，不会进入 Git，也不会把账号 Cookie 传给后端。
- 图表识别仍受图片清晰度和模型能力影响，请人工核对坐标轴、单位、图例和数值。

## 控制台使用说明

- **刷新模型列表**：在线获取当前服务商模型，失败不影响内置模型使用。
- **推理力度**：当前主要用于支持的 DeepSeek 模型，普通答题建议 `high`。
- **思考模式**：强制思考的模型会自动锁定，例如 `glm-5.4`。
- **课程提示**：可填写 `数据结构`、`高等数学` 等课程背景，并参与缓存隔离。
- **重问 AI**：使用题目所属服务商的当前配置重新作答。
- **旗舰模型深度重算**：根据题目所属服务商自动选择对应旗舰模型。
- **修改答案**：人工填写最终答案；多选和多空答案使用 `#` 分隔。
- **导出核对报告**：导出包含服务商、模型、答案和解析的 Markdown 文件。

## 项目结构

```text
zhihuishu-ocs-ai/
├── app.py                    # Flask 入口、OCS API、控制台 API 与人工介入流程
├── providers.py              # 服务商目录、模型能力和厂商请求适配
├── solver.py                 # 提示词、多模态请求、SSE 解析与答案校验
├── media.py                  # Base64 图片校验、缺失检测与图片缓存摘要
├── config.py                 # 四家独立配置、环境变量和旧配置迁移
├── storage.py                # SQLite 记录、媒体文件、缓存与 Markdown 导出
├── intervention.py           # 本地线程事件与人工介入等待
├── web/
│   └── index.html            # 无构建依赖的单文件 Web 控制台
├── tests/
│   ├── test_app.py           # 原主流程和人工介入测试
│   ├── test_providers.py     # 多服务商、SSE、迁移和缓存隔离测试
│   └── test_media.py         # 图片校验、视觉请求、媒体读取和图片缓存测试
├── requirements.txt          # Python 依赖
├── .env.example              # 四家平台环境变量示例
├── ocs_answerer_config.json  # OCS 题库配置（含图片字段）
└── start.bat                 # Windows 启动脚本
```

## 主要接口

| 接口 | 方法 | 用途 |
| --- | --- | --- |
| `/api/search` | `GET / POST` | 接收 OCS 文字、图片和占位符并返回答案 |
| `/api/providers` | `GET` | 获取内置服务商和模型能力目录 |
| `/api/models` | `POST` | 在线刷新当前服务商模型列表 |
| `/api/media/<file>` | `GET` | 查看题目对应的本地图片 |
| `/api/settings` | `GET / POST` | 获取脱敏配置或保存配置 |
| `/api/test-connection` | `POST` | 测试当前服务商连通性 |
| `/api/records` | `GET / DELETE` | 查询或清空答题记录 |
| `/api/records/<id>/resolve` | `POST` | 人工确认、修改或跳过答案 |
| `/api/records/<id>/reask` | `POST` | 使用当前或旗舰模型重新计算（自动携带原图） |
| `/api/export/markdown` | `GET` | 导出 Markdown 核对报告 |
| `/api/ocs-config` | `GET` | 获取 OCS 题库配置 |

## 运行测试

全部测试使用 `httpx.MockTransport` 和临时数据库，不调用真实收费 API，也不会读写正式 `data/` 数据：

```bash
python -m unittest discover -s tests -p "test*.py" -v
```

测试覆盖四家请求差异、模型能力、SSE 流式解析、错误分类、旧配置迁移、数据库迁移、缓存隔离、乱序索引重映射、人工介入、跨服务商重算，以及图片校验、多模态请求、媒体读取、图片重算和同文不同图缓存隔离。

真实平台的连通性需要你在控制台填入自己的 Key 后手动验证。

## 本地数据与安全

- `data/settings.json`：保存四家平台配置，API Key 为本地明文，请勿分享。
- `data/records.db`：保存答题记录与核对状态。
- `.env` 和 `data/` 已被 `.gitignore` 排除。
- API Key 在网页接口中仅以掩码返回，不会写入应用日志。
- 默认仅监听 `127.0.0.1`；当前接口没有鉴权，不要直接暴露到公网。
- 人工介入依赖单进程线程事件，重启服务会丢失尚未完成的等待状态，但数据库记录会保留。
