#!/bin/bash
# 每日知识库同步脚本
# 用法: bash daily_summary.sh
# 可通过环境变量 RAG_WORKSPACE 覆盖工作区路径

set -e

# 自动检测工作区
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKSPACE="${RAG_WORKSPACE:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
RAG_DIR="$SCRIPT_DIR"
TODAY=$(date +%Y-%m-%d)
MEMORY_FILE="$WORKSPACE/memory/$TODAY.md"

echo "📅 日期: $TODAY"
echo "📂 工作区: $WORKSPACE"

# 1. 重建 RAG 索引
echo -e "\n🔧 重建 RAG 索引..."
cd "$RAG_DIR" && python3 rag_core.py build 2>&1 | grep -E "📂|✅|📊|⏭️"

# 2. 检查今天的 memory 文件
if [ -f "$MEMORY_FILE" ]; then
    echo -e "\n📝 今日记忆文件已存在: $MEMORY_FILE"
    if grep -q "## 每日总结" "$MEMORY_FILE"; then
        echo "  ✅ 已有每日总结"
    else
        echo "  ⚠️ 需要补充每日总结（由 AI 在心跳中完成）"
    fi
else
    echo -e "\n📝 今日记忆文件不存在，跳过总结"
fi

echo -e "\n✅ 同步完成"
