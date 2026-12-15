#!/bin/bash
# 建索引并测试检索层，在仓库根目录下运行：bash run_retrieval.sh
# 结果写到 results/retrieval/，索引写到 data/airqa_index/
set -eo pipefail
OUT=results/retrieval
mkdir -p $OUT

python build_index.py | tee $OUT/build.log
python test_retrieval.py | tee $OUT/test_hybrid.log
python test_retrieval.py --reranker BAAI/bge-reranker-v2-m3 | tee $OUT/test_rerank.log
