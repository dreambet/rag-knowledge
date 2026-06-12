# 🔍 RAG Knowledge Base — OpenClaw Skill

本地 RAG 知识库技能，基于 ONNX Embedding + FAISS 实现语义检索。

> 无需 PyTorch，轻量级部署，首次运行自动下载模型。

---

## ✨ 特性

- **语义检索** — 理解意思，不只匹配关键词
- **轻量级** — 基于 ONNX Runtime，内存占用 ~150MB
- **零配置** — 首次运行自动下载模型
- **持久化** — FAISS 索引本地存储，重启不丢失
- **多源扫描** — 自动索引 memory、skills、learnings 等

---

## 📦 安装

### 通过 ClawHub（推荐）

```bash
clawhub install rag-knowledge
```

### 通过 GitHub

```bash
git clone https://github.com/dreambet/rag-knowledge.git ~/.openclaw/workspace/skills/rag-knowledge
```

### 安装依赖

```bash
pip install faiss-cpu onnxruntime tokenizers numpy
```

---

## 🚀 使用

### 构建索引

```bash
cd ~/.openclaw/workspace/skills/rag-knowledge
python3 rag_core.py build
```

首次运行会自动下载 Embedding 模型（~90MB），后续使用本地缓存。

### 语义检索

```bash
python3 rag_core.py query "你的问题"
```

示例输出：
```
🔍 找到 5 条相关结果:

  [1] memory/2026-06-12.md (相似度: 0.5823)
      自我进化能力测试，完成以下验证...

  [2] AGENTS.md (相似度: 0.4211)
      记忆文件结构说明...
```

### 查看统计

```bash
python3 rag_core.py stats
```

---

## 📂 知识源

自动扫描以下内容：

| 类型 | 路径 | 说明 |
|------|------|------|
| 日常记忆 | `memory/*.md` | 每日记录 |
| 核心文件 | `MEMORY.md`, `AGENTS.md`, `SOUL.md` 等 | 工作区配置 |
| 技能文档 | `skills/*/SKILL.md` | 技能说明 |
| 学习记录 | `.learnings/*.md` | 自我进化日志 |
| 外部文档 | `knowledge-base/documents/` | 导入的文档 |

---

## 🛠️ 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| Embedding | all-MiniLM-L6-v2 | ONNX 格式，384 维向量 |
| 向量数据库 | FAISS | Facebook 开源，本地持久化 |
| 推理引擎 | ONNX Runtime | 微软出品，无需 PyTorch |
| 分词器 | tokenizers | HuggingFace 出品 |

---

## 📊 性能对比

| 方案 | 相似度范围 | 语义理解 | 内存占用 | 安装大小 |
|------|-----------|---------|---------|---------|
| TF-IDF | 0~0.25 | ❌ | ~50MB | ~10MB |
| **ONNX Embedding** | **0~0.6+** | **✅** | **~150MB** | **~100MB** |
| OpenAI API | 0~0.8+ | ✅ | ~0MB | 0（需付费） |

---

## ⚙️ 配置

### 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `RAG_WORKSPACE` | 工作区路径 | 自动检测 |

### 目录结构

```
your-workspace/
├── knowledge-base/
│   ├── vectors/          # FAISS 索引和元数据
│   ├── documents/        # 导入的外部文档
│   └── index/            # 备用索引目录
├── .cache/
│   └── rag-models/       # ONNX 模型缓存
│       └── all-MiniLM-L6-v2/
│           ├── model.onnx
│           └── tokenizer.json
└── skills/
    └── rag-knowledge/    # 本技能
```

---

## 📄 License

MIT License — 自由使用、修改、分发。

---

## 🤝 贡献

欢迎 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建功能分支：`git checkout -b feature/amazing-feature`
3. 提交更改：`git commit -m 'Add amazing feature'`
4. 推送分支：`git push origin feature/amazing-feature`
5. 创建 Pull Request

---

## 🙏 致谢

- [sentence-transformers](https://www.sbert.net/) — Embedding 模型
- [FAISS](https://github.com/facebookresearch/faiss) — 向量检索引擎
- [ONNX Runtime](https://onnxruntime.ai/) — 推理引擎
- [OpenClaw](https://openclaw.ai) — AI Agent 平台
