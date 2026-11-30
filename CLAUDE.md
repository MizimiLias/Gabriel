# Gabriel 工程规则

个人项目。允许破坏性变更；整洁优先，不写向后兼容代码。

## 分层与依赖方向

- `app/controllers/`：只做 HTTP 绑定、请求 schema 校验、响应映射。不写业务逻辑，不碰 SQL。
- `app/services/`：渠道无关的领域编排。**不得出现 `SessionSource`、sender、平台 id、web/qq/dingtalk/discord 分支。**
- `app/repositories/`：只做 SQL 与事务。信任上游已校验的数据，不重复业务校验。
- `app/integrations/`：唯一允许知道平台、SDK、sender 的层。
- `app/schemas/`：只做外部边界校验。内部已产生的数据不再二次校验。
- `app/entities/`：只描述持久化形状，不导入 LangChain。
- 依赖方向：`controllers/integrations → services → repositories/entities`；`domain` 不被 repository 反向依赖。

## 渠道中立

- turn 服务接收 `TurnOptions` / `SessionBinding` 值对象；策略由调用方选择。
- service 内不做渠道分支，不读取 `SessionSource` 来决定预算、标题或 MCP。
- reminder/sender 由 adapter 组装，service 原样存储。

## 禁止向后兼容

- 不留旧字段名、旧别名、旧子类。
- 不写双格式解析（除非是外部 SDK 真实存在且当前版本需要）。
- 不保留"历史行为"分支。接口与数据可直接破坏性变更。
- 删除旧代码时同步更新测试与文档。

## 禁止冗余防御

- 同一字段只在边界校验一次。schema 校验过的，service/repository 不再校验。
- 不为自己代码里的类型写 `getattr` / `hasattr` / `isinstance` 兜底。
- 不用 `except Exception` 掩盖 bug；外部 I/O 与 SDK 边界除外，且必须记录日志。
- 不写不可达的 fallback、`or "unknown"`、永远不触发的 None 检查。

## 性能规则

- async 路径不做阻塞 CPU（token 编码、文件 I/O 等）。
- DB 连接不得跨 LLM 调用或 SSE 流持有；读完历史后结束读事务。
- 同一行 JSON 不重复解析；token 数在写入时计算并存库。
- 模块级缓存必须有界，且不得用可能被 GC 的弱引用锁。

## 质量门

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy app
uv run pytest
```

/home/cacc/Repositories/Gabriel/app/configs/llm.py 由于 opencode API 网关的特殊要求，已经在这个文件下添加了X-Opencode-Session 请求头
