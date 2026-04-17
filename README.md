# Memory + Chat Backend（v2.0）

一个可运行的“长期记忆 + 对话编排”后端，现已实现：

- `Persona`（长期稳定规则）层；
- 最近 3 轮原文保留；
- 4 轮分块 + 语义相似度门控的滚动摘要；
- 日记写入流水线（>10K token 才触发 judge + write）；
- Diary/Tag RAG 检索注入（非整本强灌）。

---

## 1. 上下文注入分层（当前实现）

每轮发给主对话模型的顺序：

1. `Persona`（可选，长期固定，不参与折叠）
2. `Rolling Summary`（只注入“仍相关”的早期块摘要）
3. `Diary / Semantic Retrieval`（`memory.search()` 命中的 diary/tag 片段）
4. `Recent Dialogue`（最近 3 轮 user+assistant 原文）
5. 当前 user 输入

这对应你的目标：不是每轮塞全量历史或整本日记，而是分层、门控、按需注入。

---

## 2. 关键能力总览

### 2.1 Rolling Summary（4轮一块）

- 分块：按 turn 切成 4 轮一个 block。
- anchor：每轮用“最近两轮对话 + 最新 user_input”计算查询向量。
- 门控：`cosine(anchor, block) > 0.5` 才触发该 block 摘要。
- 摘要长度：目标 50~100 tokens。
- 时间窗：最多回看最近 40 轮，更早不再做 rolling summary。

### 2.2 Diary Pipeline（自动写日记）

- 触发：仅当“可写区（不含最近 3 轮）”累计 token >= `DIARY_TOKEN_THRESHOLD`（默认 10000）。
- 两阶段：
  - `judge`：判断是否值得写（importance + reason）；
  - `writer`：产出结构化日记并自动补标准 Tag。
- 入库：自动调用 `MemoryService.ingest_file()` 进入 SQL + Milvus。
- 去重边界：`diary_covered_until_turn` 防止重复写同一段。

### 2.3 Tag 规范化

`TagNormalizer` 支持并统一以下格式：

- `Tag: 科技, 生活`
- `Tag: [科技, 生活]`
- `Tag: list[科技, 生活]`
- `Tag: ["科技","生活"]`
- `Tags: ...`

内部统一抽取为 `list[str]`，写回标准行为 `Tag: a, b, c`。

---

## 3. 代码结构（新增/重构）

- `app/core/config.py`：新增 summary/diary LLM、Persona、rolling summary、diary threshold 配置。
- `infrastructure/storage/sql_store.py`：新增
  - `conversations.persona_text`
  - `conversations.diary_covered_until_turn`
  - `conversation_blocks`
  - `diary_write_jobs`
- `infrastructure/text/token_counter.py`：token 计数器。
- `domain/chat/services/tag_normalizer.py`：Tag 格式归一化。
- `domain/chat/services/folding_service.py`：滚动摘要服务。
- `domain/chat/services/diary_pipeline.py`：自动写日记流水线。
- `domain/chat/services/context_builder.py`：Persona + RollingSummary + MemoryHits + Recent3 注入构建器。
- `domain/chat/services/chat_service.py`：已重构接入上述各层。
- `domain/memory/services/memory_service.py`：Tag 提取改为 `TagNormalizer`。
- `app/api/routes/chat.py` / `schemas/chat.py`：新增 `persona` 输入与 `/chat/memory-status`。
- `app/main.py`：装配 `chat_client` / `summary_client` / `diary_client` 与新服务。

---

## 4. 环境变量配置

## 4.1 基础

- `LLM_API_URL`（OpenAI 兼容 base_url，通常以 `/v1` 结尾）
- `LLM_API_KEY`
- `MILVUS_URI`
- `MEMORY_SQLITE_PATH`

## 4.2 模型分层（可独立）

- 主对话模型：
  - `CHAT_API_URL` / `CHAT_API_KEY` / `CHAT_MODEL`
  - `CHAT_TEMPERATURE` / `CHAT_MAX_TOKENS` / `CHAT_TIMEOUT_SEC`
- 摘要模型：
  - `SUMMARY_API_URL` / `SUMMARY_API_KEY` / `SUMMARY_MODEL`
  - `SUMMARY_TEMPERATURE` / `SUMMARY_MAX_TOKENS` / `SUMMARY_TIMEOUT_SEC`
- 日记模型：
  - `DIARY_API_URL` / `DIARY_API_KEY` / `DIARY_MODEL`
  - `DIARY_TEMPERATURE` / `DIARY_MAX_TOKENS` / `DIARY_TIMEOUT_SEC`
- 向量模型（统一）：
  - `EMBEDDING_API_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL`
  - `VECTORDB_DIMENSION`

## 4.3 上下文与记忆策略

- `CHAT_RECENT_TURNS`（默认 `3`）
- `CHAT_MEMORY_TOP_K`（默认 `6`）
- `PERSONA_DEFAULT`（可选）
- `ROLLING_BLOCK_SIZE`（默认 `4`）
- `ROLLING_SIM_THRESHOLD`（默认 `0.5`）
- `ROLLING_SUMMARY_TOKEN_MIN`（默认 `50`）
- `ROLLING_SUMMARY_TOKEN_MAX`（默认 `100`）
- `ROLLING_MAX_TURNS_BACK`（默认 `40`）
- `DIARY_TOKEN_THRESHOLD`（默认 `10000`）
- `DIARY_IMPORTANCE_MIN`（默认 `0.55`）
- `DIARY_AUTO_PREFIX`（默认 `auto`）

---

## 5. 启动

```bash
cd python_memory_module
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

set -a; source .env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- UI: `http://127.0.0.1:8000/ui/`
- OpenAPI: `http://127.0.0.1:8000/docs`

---

## 6. API 使用

## 6.1 写入记忆

```bash
curl -X POST http://127.0.0.1:8000/memories/index \
  -H "Content-Type: application/json" \
  -d '{
    "diary_name":"工作日记",
    "file_path":"/abs/path/example.md",
    "content":"Tag: list[科技, 生活]\n今天讨论了 Milvus 迁移。"
  }'
```

## 6.2 对话（支持 persona）

```bash
curl -X POST http://127.0.0.1:8000/chat/complete \
  -H "Content-Type: application/json" \
  -d '{
    "session_key":"s_demo",
    "message":"继续我们上次的迁移方案",
    "diary_name":"工作日记",
    "core_tags":["Milvus","迁移"],
    "persona":"你要保持工程化、简明、可执行。"
  }'
```

响应字段重点：

- `memory_hits`：本轮命中的长期记忆
- `rolling_summary`：本轮滚动摘要处理结果
- `diary_result`：是否触发并完成自动写日记
- `persona_active`：当前会话是否有 persona 生效

## 6.3 查看会话记忆状态

```bash
curl "http://127.0.0.1:8000/chat/memory-status?session_key=s_demo"
```

可看到：

- 当前 turn、persona 状态
- 活跃滚动摘要块
- 最近 diary jobs（written/judged_no/failed）

---

## 7. 说明与边界

- 本项目默认无鉴权；`session_key` 仅作会话标识。
- 前端是最小示例，当前未做流式输出。
- 高并发场景建议后续迁移到 Postgres + 异步队列。
