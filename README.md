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
| `llm.py` | 调用 DeepSeek 或 GLM-5.3（OpenAI 兼容接口，支持函数调用，`LLM_PROVIDER` 切换） |
| `tools.py` | agent 的工具和证据库：search_papers（带作者、页数等元数据）/ search_fulltext（全文找论文）/ search_chunks / read_section（含 PDF 首页、超链接、带 paper_id 的参考文献）/ find_in_paper（关键词精确查找） |
| `pdf_text.py` | 从 AirQA 的 HuggingFace 数据集下载 PDF，取每页文字和超链接并缓存到 `data/pdf_text/` |
| `ref_links.py` | 参考文献条目按标题对应到语料里的论文 |
| `agent.py` | agent 循环（函数调用）+ 作答 + 引用校验 |
| `run_agent.py` | 批量运行 agent，用 AirQA 官方判分函数评测（主观题用 GLM-5.3 判分），结果写到 `results/agent/` |
| `analyze_errors.py` | 错误归因：规则信号 + LLM 读轨迹，统计各类错误占比 |
| `judge.py` | AirQA 官方判分；主观题 LLM 判分改用 `llm.py` 的模型（GLM-5.3 默认思考）并记录判分 token |
| `make_sft_data.py`、`train_sft.sh` | DeepSeek 答对的轨迹 → SFT 数据；Qwen2.5-7B LoRA 训练 |
| `make_grpo_data.py`、`train_grpo.sh` | GRPO 题目数据；多轮调用工具的 GRPO 训练 |
| `serve_tools.py`、`grpo_plugin.py` | GRPO 采样用的检索工具 HTTP 服务；ms-swift 的多轮调度和奖励（AirQA 官方判分） |
| `split_scores.py` | 按留出题的口径汇总各模型的客观题准确率 |
| `web_app.py`、`web/` | 网页演示：选题、填写模型接口，实时展示每一步检索、判断和作答过程 |

## 运行阶段 1

```bash
pip install -r requirements.txt
git clone https://github.com/OpenDFM/AirQA.git data/AirQA
(cd data/AirQA && python utils/download_utils.py --datatype metadata processed_data)
bash run_retrieval.sh
```

## 运行阶段 2

需要先完成阶段 1 的建索引，并设置环境变量 `DEEPSEEK_API_KEY`。

```bash
python run_agent.py --counts 15 15 10 10 --workers 8 --out results/agent/stage2_dev50.jsonl
```

`--counts` 依次是 single / multiple / retrieval / comprehensive 各抽几道（固定随机种子 0，只抽 text / metadata 的客观题）。

## 运行阶段 3

还需要设置 `GLM_API_KEY`（主观题判分用 GLM-5.3 默认思考，错误归因用低思考等级）。

```bash
python run_agent.py --counts 96 94 288 85 --workers 8 --out results/agent/stage3_full563.jsonl              # 563 道客观题
python run_agent.py --counts 65 73 0 32 --subjective --workers 8 --out results/agent/stage3_subjective170.jsonl  # 170 道主观题
LLM_PROVIDER=glm python analyze_errors.py results/agent/stage3_full563.jsonl                                 # 错误归因（GLM 低思考等级即可）
python pdf_text.py   # 可选：预下载 733 道题涉及的 890 篇论文的 PDF（否则第一次用到时下载）
```

563 道客观题：基线 0.750 → 元数据 + 读章节 0.792 → 检索改进 0.829；170 道主观题 0.806 → 0.824。详见 `docs/PLAN.md` 阶段 3。

## 阶段 4：SFT + GRPO 训练 Qwen2.5-7B

用 DeepSeek 答对的轨迹做 SFT，合并 LoRA 后再做 GRPO（8 轮以内多步调用检索工具，奖励为 AirQA 官方判分）。训练用 ms-swift 4.1.1，推理用 vLLM。

```bash
python make_sft_data.py sft.jsonl <DeepSeek 轨迹 jsonl>...
bash train_sft.sh sft.jsonl <SFT 输出目录>
swift export --adapters <SFT 检查点> --merge_lora true --output_dir <合并后的模型>
python make_grpo_data.py grpo.jsonl <DeepSeek 轨迹 jsonl>...
CUDA_VISIBLE_DEVICES=5 python serve_tools.py   # 检索工具服务，GRPO 训练期间保持运行
bash train_grpo.sh <合并后的模型> grpo.jsonl <GRPO 输出目录>
```

没有参与训练的 419 道客观题上的准确率（288 道 retrieval 题中有 144 道用于训练，不计入）：

| 模型 | single | multiple | retrieval | comprehensive | 合计 |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B 原始 | 0.594 | 0.128 | 0.778 | 0.506 | 0.535 |
| Qwen2.5-7B SFT + GRPO | 0.646 | 0.170 | 0.854 | 0.624 | **0.606** |

各版本的设置和结果见 `docs/PLAN.md` 阶段 4。

## 网页演示

```bash
pip install fastapi uvicorn
CUDA_VISIBLE_DEVICES=0 python web_app.py --port 8501   # 加载索引约 2.5 分钟
```

浏览器打开 http://localhost:8501（在远程服务器上运行时，用 VS Code 或 `ssh -L 8501:localhost:8501` 转发端口）。左侧选题，顶部选模型并填写 API key（预设模型留空则用服务器环境变量里的 key；key 不会保存），点"运行"后逐步显示工具调用、子问题和"已知 / 还缺"、检索结果、思考过程、证据库、最终答案、引用校验和官方判分。
