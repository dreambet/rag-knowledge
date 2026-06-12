#!/usr/bin/env python3
"""
RAG Knowledge Base - Core Module
本地 RAG 知识库，基于 ONNX Embedding + FAISS
轻量级，不依赖 PyTorch
"""

import os
import json
import hashlib
import pickle
import sys
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import faiss

# ============ 配置 ============
# 自动检测工作区：向上查找包含 AGENTS.md 的目录
# 支持环境变量覆盖: RAG_WORKSPACE
def find_workspace():
    """查找 OpenClaw 工作区根目录"""
    env_ws = os.environ.get("RAG_WORKSPACE")
    if env_ws:
        return Path(env_ws)
    
    # 从脚本位置向上查找
    current = Path(__file__).resolve().parent
    for _ in range(5):
        if (current / "AGENTS.md").exists():
            return current
        current = current.parent
    
    # 回退到当前目录
    return Path.cwd()

WORKSPACE = find_workspace()
KB_DIR = WORKSPACE / "knowledge-base"
VECTORS_DIR = KB_DIR / "vectors"
DOCUMENTS_DIR = KB_DIR / "documents"
INDEX_DIR = KB_DIR / "index"

INDEX_FILE = VECTORS_DIR / "faiss.index"
METADATA_FILE = VECTORS_DIR / "metadata.pkl"
CONFIG_FILE = VECTORS_DIR / "config.json"

# ONNX 模型缓存目录（首次运行自动下载）
CACHE_DIR = WORKSPACE / ".cache" / "rag-models"
ONNX_MODEL_DIR = CACHE_DIR / "all-MiniLM-L6-v2"
ONNX_MODEL_FILE = ONNX_MODEL_DIR / "model.onnx"
TOKENIZER_FILE = ONNX_MODEL_DIR / "tokenizer.json"


class ONNXEmbedder:
    """轻量级 ONNX Embedding，不依赖 PyTorch"""

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        import urllib.request

        # 首次使用自动下载模型
        if not ONNX_MODEL_FILE.exists():
            print("📥 首次运行，下载 Embedding 模型 (~90MB)...")
            ONNX_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            
            model_url = "https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx"
            tokenizer_url = "https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json"
            
            print("  下载 model.onnx...")
            urllib.request.urlretrieve(model_url, str(ONNX_MODEL_FILE))
            print("  下载 tokenizer.json...")
            urllib.request.urlretrieve(tokenizer_url, str(TOKENIZER_FILE))
            print("  ✅ 模型下载完成")

        # 加载 ONNX 模型
        self.session = ort.InferenceSession(
            str(ONNX_MODEL_FILE),
            providers=['CPUExecutionProvider']
        )

        # 加载 tokenizer
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
        self.max_length = 256
        self.dimension = 384

    def encode(self, texts: list, batch_size: int = 32) -> np.ndarray:
        """批量编码文本为向量"""
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = [self._tokenize(t) for t in batch]

            input_ids = np.array([e[0] for e in encoded], dtype=np.int64)
            attention_mask = np.array([e[1] for e in encoded], dtype=np.int64)
            token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self.session.run(None, {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            })

            # Mean pooling
            token_embeddings = outputs[0]
            input_mask_expanded = np.expand_dims(attention_mask, -1)
            sum_embeddings = np.sum(token_embeddings * input_mask_expanded, axis=1)
            sum_mask = np.clip(input_mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            embeddings = sum_embeddings / sum_mask

            # Normalize
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, a_min=1e-9, a_max=None)

            all_embeddings.append(embeddings)

        return np.concatenate(all_embeddings, axis=0).astype('float32')

    def _tokenize(self, text: str):
        """Tokenize 单条文本"""
        encoded = self.tokenizer.encode(text)
        ids = encoded.ids[:self.max_length]
        mask = encoded.attention_mask[:self.max_length]

        # Padding
        pad_len = self.max_length - len(ids)
        ids = ids + [0] * pad_len
        mask = mask + [0] * pad_len

        return ids, mask


# 全局 embedder 实例
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = ONNXEmbedder()
    return _embedder


def compute_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """将文本切分为重叠的块"""
    lines = text.split("\n")
    chunks = []
    current_chunk = ""
    current_len = 0

    for line in lines:
        line_len = len(line)
        if current_len + line_len > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = overlap_text + "\n" + line
            current_len = len(current_chunk)
        else:
            current_chunk += "\n" + line if current_chunk else line
            current_len += line_len

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def scan_knowledge_sources() -> list:
    """扫描所有可索引的知识源"""
    sources = []

    memory_dir = WORKSPACE / "memory"
    if memory_dir.exists():
        for f in memory_dir.glob("*.md"):
            sources.append({"path": str(f), "type": "memory", "category": "daily"})

    for name in ["MEMORY.md", "AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md", "IDENTITY.md"]:
        f = WORKSPACE / name
        if f.exists():
            sources.append({"path": str(f), "type": "workspace", "category": "core"})

    skills_dir = WORKSPACE / "skills"
    if skills_dir.exists():
        for f in skills_dir.glob("*/SKILL.md"):
            sources.append({"path": str(f), "type": "skill", "category": "skill_doc"})

    learnings_dir = WORKSPACE / ".learnings"
    if learnings_dir.exists():
        for f in learnings_dir.glob("*.md"):
            sources.append({"path": str(f), "type": "learning", "category": "learning"})

    docs_dir = DOCUMENTS_DIR
    if docs_dir.exists():
        for f in docs_dir.glob("**/*"):
            if f.is_file() and f.suffix in [".md", ".txt", ".json"]:
                sources.append({"path": str(f), "type": "document", "category": "imported"})

    return sources


def load_file(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception:
        return ""


def build_index():
    """构建完整索引"""
    sources = scan_knowledge_sources()
    print(f"📂 发现 {len(sources)} 个知识源文件\n")

    all_chunks = []
    all_metadata = []

    for src in sources:
        path = Path(src["path"])
        content = load_file(src["path"])
        if not content.strip():
            print(f"  ⏭️ {path.name} → 跳过（空）")
            continue

        chunks = chunk_text(content)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadata.append({
                "source": str(path),
                "source_name": path.name,
                "type": src["type"],
                "category": src["category"],
                "chunk_index": i,
                "total_chunks": len(chunks),
                "indexed_at": datetime.now().isoformat(),
            })
        print(f"  ✅ {path.name} → {len(chunks)} 个文本块")

    if not all_chunks:
        print("\n❌ 没有有效内容可索引")
        return

    # 使用 ONNX Embedding
    print(f"\n🔧 加载 ONNX Embedding 模型...")
    embedder = get_embedder()
    print(f"  ✅ 模型加载成功: all-MiniLM-L6-v2 (ONNX)")
    print(f"  📊 生成向量中...")
    embeddings = embedder.encode(all_chunks)
    dimension = embeddings.shape[1]

    # 构建 FAISS 索引
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # 保存
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    with open(METADATA_FILE, 'wb') as f:
        pickle.dump(all_metadata, f)

    config = {
        "backend": "onnx_embedding",
        "model": "all-MiniLM-L6-v2",
        "last_build": datetime.now().isoformat(),
        "total_files": len(set(m["source"] for m in all_metadata)),
        "total_chunks": len(all_chunks),
        "dimension": dimension,
        "sources": [s["path"] for s in sources],
    }
    CONFIG_FILE.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    print(f"\n📊 索引完成: {len(all_chunks)} 个文本块, 维度={dimension}, 后端=ONNX Embedding")


def query(question: str, top_k: int = 5) -> list:
    """语义检索"""
    if not INDEX_FILE.exists():
        return [{"error": "索引未构建，请先运行 build"}]

    index = faiss.read_index(str(INDEX_FILE))
    with open(METADATA_FILE, 'rb') as f:
        metadata = pickle.load(f)

    # 使用 ONNX Embedding 编码查询
    embedder = get_embedder()
    q_vector = embedder.encode([question])

    k = min(top_k, len(metadata))
    scores, indices = index.search(q_vector, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
        if idx < 0 or idx >= len(metadata):
            continue
        meta = metadata[idx]
        content = load_file(meta["source"])
        chunks = chunk_text(content)
        chunk_content = chunks[meta["chunk_index"]] if meta["chunk_index"] < len(chunks) else ""

        results.append({
            "rank": rank,
            "content": chunk_content,
            "source": meta["source_name"],
            "source_path": meta["source"],
            "type": meta["type"],
            "similarity": round(float(score), 4),
        })

    return results


def get_stats() -> dict:
    """获取知识库统计信息"""
    config = {}
    if CONFIG_FILE.exists():
        config = json.loads(CONFIG_FILE.read_text())

    has_index = INDEX_FILE.exists()
    return {
        "index_ready": has_index,
        "backend": config.get("backend", "unknown"),
        "model": config.get("model", "unknown"),
        "total_chunks": config.get("total_chunks", 0),
        "total_files": config.get("total_files", 0),
        "dimension": config.get("dimension", 0),
        "last_build": config.get("last_build", "never"),
    }


# ============ CLI ============
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法:")
        print("  python rag_core.py build          # 构建索引")
        print("  python rag_core.py query '问题'    # 语义检索")
        print("  python rag_core.py stats           # 统计信息")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "build":
        build_index()

    elif cmd == "query":
        if len(sys.argv) < 3:
            print("❌ 请提供查询问题")
            sys.exit(1)
        question = " ".join(sys.argv[2:])
        results = query(question)
        if not results:
            print("🔍 未找到相关内容")
        elif "error" in results[0]:
            print(f"❌ {results[0]['error']}")
        else:
            print(f"🔍 找到 {len(results)} 条相关结果:\n")
            for r in results:
                print(f"  [{r['rank']}] {r['source']} (相似度: {r['similarity']})")
                preview = r['content'][:200].replace('\n', ' ')
                print(f"      {preview}...")
                print()

    elif cmd == "stats":
        stats = get_stats()
        print(f"📊 知识库统计:")
        print(f"  索引状态: {'✅ 就绪' if stats['index_ready'] else '❌ 未构建'}")
        print(f"  向量化后端: {stats['backend']}")
        print(f"  模型: {stats['model']}")
        print(f"  文本块总数: {stats['total_chunks']}")
        print(f"  索引文件数: {stats['total_files']}")
        print(f"  向量维度: {stats['dimension']}")
        print(f"  最后构建: {stats['last_build']}")

    else:
        print(f"❌ 未知命令: {cmd}")
        sys.exit(1)
