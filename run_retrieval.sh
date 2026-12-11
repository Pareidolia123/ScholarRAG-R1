#!/bin/bash
# 阶段 1 检索层实验，在 GPU 服务器的仓库根目录下运行：bash run_retrieval.sh
# 结果写到 results/retrieval/（小文本文件，跑完提交）；索引在 data/ 下，不进 git
set -eo pipefail
OUT=results/retrieval
mkdir -p $OUT
git rev-parse --short HEAD > $OUT/commit.txt

python build_index.py | tee $OUT/build.log
python test_retrieval.py | tee $OUT/test_hybrid.log
python test_retrieval.py --reranker BAAI/bge-reranker-v2-m3 | tee $OUT/test_rerank.log
