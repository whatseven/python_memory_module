# Memory Module 架构与数据流总览

> 目标：仅复现 memory 核心模块，不扩展整套系统。  
> 技术组合：**Python + SQLite + Milvus + OpenAI-compatible Embedding API**。

---

## 1. 架构分层

### 1.1 接口层

- `app/main.py`
  - 提供 FastAPI HTTP 接口；
  - 负责服务生命周期（初始化/释放 MemoryService）；
  - 为上层应用提供标准化后端 API。
- `app/api/routes/*`
  - 路由拆分（health / memories）；
  - API 与业务解耦。
- `app/api/schemas/*`
  - 请求/响应模型定义。

### 1.2 编排层

- `domain/memory/services/memory_service.py`
  - 统一编排索引和检索链路；
  - 负责 SQL 与 Milvus 的写入顺序与一致性策略；
  - 负责 query/tag/context/fused 的检索流程控制。

### 1.3 能力层

- `domain/memory/algorithms/*`
  - EPA / Residual / TagMemo / 去重算法；
  - 作为领域逻辑核心。
- `infrastructure/text/chunker.py`
  - 文本切块；
  - 超长句强制切分；
  - overlap 保持上下文连续。
- `infrastructure/embedding/embedding_client.py`
  - 批量 embedding；
  - 请求重试；
  - 返回顺序对齐输入顺序。

### 1.4 存储层

- `infrastructure/storage/sql_store.py`（关系存储）
  - `diaries/files/tags/file_tags`；
  - 负责结构化关系和补查能力（如 core tag 精确查）。
- `infrastructure/storage/milvus_store.py`（向量存储）
  - `tags_collection`：tag 向量检索；
  - `chunks_collection`：chunk 向量检索；
  - `diary_name -> partition_name` 映射。

### 1.5 配置层

- `app/core/config.py`
  - 环境变量加载；
  - `rag_params.json` 读取；
  - 全局参数统一入口。

---

## 2. 数据模型（当前实现）

## 2.1 Milvus Collections

### `tags_collection`

- `tag_id` (INT64, PK)
- `tag_name` (VARCHAR)
- `tag_vector` (FLOAT_VECTOR)

### `chunks_collection`

- `chunk_id` (INT64, PK)
- `diary_id` (INT64)
- `diary_name` (VARCHAR)
- `file_id` (INT64)
- `chunk_index` (INT64)
- `content` (VARCHAR)
- `created_at` (INT64)
- `chunk_vector` (FLOAT_VECTOR)

## 2.2 SQL 关系表

- `diaries(diary_id, diary_name, agent_id, path)`
- `files(file_id, diary_id, file_path, checksum, created_at, updated_at)`
- `tags(tag_id, tag_name UNIQUE)`
- `file_tags(file_id, tag_id, weight, rank, PRIMARY KEY(file_id, tag_id))`

---

## 3. 索引链路（Indexing Flow）

1. 接收 `diary_name + file_path + content`。  
2. 计算 `checksum`，写入/更新 SQL `diaries/files`。  
3. 若 checksum 不变，直接跳过（避免重复 embedding）。  
4. 提取 `Tag:` 行并切分 chunk。  
5. 调 embedding API：
   - tags -> tag vectors
   - chunks -> chunk vectors
6. 写 SQL：
   - upsert tags
   - replace file_tags
7. 写 Milvus：
   - upsert tags_collection
   - 先按 `file_id` 删除旧 chunks
   - 再 upsert 新 chunks 到对应 diary partition

---

## 4. 检索链路（Search Flow）

1. `query -> query_vector`。  
2. `tags_collection` ANN 检索 top-k。  
3. 对 `core_tags` 做缺失补回（SQL 精确按 tag_name 查）。  
4. 聚合 tag 向量得到 `contextVec`（core tag 加权）。  
5. 生成 `fused_query`（query/context 融合 + 归一化）。  
6. 按 diary 分区（可选）执行 `chunks_collection` ANN。  
7. rerank：
   - 原始 ANN 分数
   - 文件 tag 重叠率
8. dedup：
   - `(file_id, chunk_index)` 去重
   - 文本归一化去重
9. 返回 top-k chunk。

---

## 5. 一致性策略（当前版本）

- **文件重建策略**：同 `file_id` 先删旧 chunk 向量，再写新 chunk 向量。  
- **Tag 关系策略**：`replace_file_tags` 全量替换，避免关系残留。  
- **边界说明**：当前尚未提供“目录级增量同步命令”和“删除事件统一处理命令”，见 TODO。

---

## 6. 关键配置项

- `MILVUS_URI` / `MILVUS_DB_NAME`
- `MILVUS_TAGS_COLLECTION` / `MILVUS_CHUNKS_COLLECTION`
- `EMBEDDING_API_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL`
- `VECTORDB_DIMENSION`
- `CHUNK_TOKEN_LIMIT` / `CHUNK_OVERLAP_TOKENS`
- `MEMORY_SQLITE_PATH`
- `--rag-params`（默认 `../rag_params.json`）

---

## 7. 当前边界总结

- 已实现后端化能力：FastAPI + MemoryService。  
- 已支持单文件索引、目录批量索引、目录同步删除。  
- 已支持 diary 维度分区检索。  
- 已接入 EPA / Residual / TagMemo / geodesic / SVD 去重链路。  
- 尚未实现一致性审计接口（见 Roadmap）。

---

## 8. Roadmap（下一步建议）

### 8.1 已完成：按目录批量索引

- API 示例：`POST /memories/index-dir`
- 关键能力：
  - 扫描 `.md/.txt`；
  - 增量判定（checksum）；
  - 批处理并发（可控）；
  - 失败重试和结果报告。

### 8.2 已完成：文件更新/删除同步清理

- API 示例：`POST /memories/sync-dir`
- 关键能力：
  - 新文件 -> 自动索引；
  - 更新文件 -> 重建向量；
  - 删除文件 -> 清理 SQL `files/file_tags` + Milvus chunks；
  - 生成 sync 报告，确保长期一致性可审计。

### 8.3 待实现：一致性自检接口（建议）

- API 示例：`POST /memories/audit-consistency`
- 目标：
  - 检查 SQL `files` 与 Milvus chunks 数量偏差；
  - 定位 orphan chunks / dangling file_tags；
  - 给出可自动修复选项。

---

## 9. 版本说明

- 文档对应目录：`python_memory_module`
- 状态：可用（MVP）
- 定位：memory 模块复现版（非完整系统复现）
