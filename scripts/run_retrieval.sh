#!/bin/bash
# 建索引并测试检索层：bash scripts/run_retrieval.sh
# 结果写到 results/retrieval/，索引写到 data/airqa_index/
set -eo pipefail
cd "$(dirname "$0")/.."

OUT=results/retrieval
mkdir -p $OUT

python -m scholarrag.retrieval.index | tee $OUT/build.log
python -m scholarrag.retrieval.test_retrieval | tee $OUT/test_hybrid.log
python -m scholarrag.retrieval.test_retrieval --reranker BAAI/bge-reranker-v2-m3 | tee $OUT/test_rerank.log
