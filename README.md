# ScholarRAG-R1：面向 AI 论文问答的引用约束检索智能体

由混合检索 + 多步检索（ChainOfRAG）+ 带校验的引用组成，并通过 SFT + GRPO 训练 Qwen2.5-7B。数据集为 [AirQA](https://github.com/OpenDFM/AirQA)（ICLR 2026）。方案与进度见 [docs/PLAN.md](docs/PLAN.md)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `airqa_data.py` | 读取 AirQA、清洗文本、构建论文级和章节块级文档 |
| `hybrid_retriever.py` | BM25 + 稠密检索 + RRF 融合 + 可选重排 |
| `build_index.py` | 建索引 |
| `test_retrieval.py` | 检索层测试 |
| `run_retrieval.sh` | 一键运行阶段 1 实验，结果写到 `results/retrieval/` |

## 运行阶段 1

```bash
pip install -r requirements.txt
git clone https://github.com/OpenDFM/AirQA.git data/AirQA
(cd data/AirQA && python utils/download_utils.py --datatype metadata processed_data)
bash run_retrieval.sh
```
