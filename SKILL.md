---
name: rag-knowledge
version: 1.0.0
description: "本地 RAG 知识库技能，基于 ONNX Embedding + FAISS 实现语义检索。无需 PyTorch，轻量级部署。"
metadata:
  openclaw:
    requires:
      python: ">=3.8"
      pip_packages:
        - faiss-cpu
        - onnxruntime
        - tokenizers
        - numpy
---

# RAG Knowledge Base

本地 RAG（Retrieval-Augmented Generation）知识库技能，基于 ONNX Embedding + FAISS 实现语义检索。

## 特性

- 🔍 **语义检索** — 理解意思，不只匹配关键词
- 📦 **轻量级** — 基于 ONNX Runtime，无需 PyTorch（~150MB vs ~2GB）
- 🚀 **自动下载** — 首次运行自动下载模型，无需手动配置
- 📂 **增量更新** — 支持重新构建，自动去重
- 📊 **统计信息** — 查看知识库状态

## 何时激活

当用户需要：
- 在本地知识库中搜索相关内容
- 构建或更新知识库索引
- 查看知识库统计信息

## 使用方法

```bash
cd /path/to/rag-knowledge

# 构建索引
python3 rag_core.py build

# 语义检索
python3 rag_core.py query "你的问题"

# 查看统计
python3 rag_core.py stats
```

## 知识源

自动扫描以下内容：
- `memory/` — 日常记忆文件
- `MEMORY.md`, `AGENTS.md`, `SOUL.md` 等 — 工作区核心文件
- `skills/*/SKILL.md` — 技能文档
- `.learnings/` — 学习记录
- `knowledge-base/documents/` — 外部导入文档

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| Embedding 模型 | all-MiniLM-L6-v2 | ONNX 格式，384 维 |
| 向量数据库 | FAISS | 本地持久化 |
| 推理引擎 | ONNX Runtime | 无需 PyTorch |
| 模型缓存 | `.cache/rag-models/` | 首次运行自动下载 |

## 性能对比

| 方案 | 相似度范围 | 语义理解 | 内存占用 |
|------|-----------|---------|---------|
| TF-IDF | 0~0.25 | ❌ 字面匹配 | ~50MB |
| ONNX Embedding | 0~0.6+ | ✅ 语义理解 | ~150MB |

## 配置

默认工作区自动检测，也可通过环境变量覆盖：

```bash
export RAG_WORKSPACE="/path/to/your/workspace"
python3 rag_core.py build
```

## 依赖安装

```bash
pip install faiss-cpu onnxruntime tokenizers numpy
```
