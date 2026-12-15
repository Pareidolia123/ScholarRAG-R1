# ScholarRAG-R1：面向 AI 论文问答的多步检索智能体

在约 1.4 万篇 AI 会议论文（ACL、ICLR、NeurIPS 等）上回答问题：agent 自己拆解子问题、选择检索工具、判断证据够不够，答案附证据编号，并单独校验证据能否支撑答案。先用 DeepSeek 搭出完整的检索 agent，再用它的轨迹对 Qwen2.5-7B 做 SFT + GRPO，让 7B 模型在本地完成同样的多步检索。

数据集和评测脚本来自 [AirQA](https://github.com/OpenDFM/AirQA)（ICLR 2026）。

![运行过程：逐步检索、作答、引用校验和官方判分](assets/web_run.png)

## 结果

**训练 Qwen2.5-7B**：没有参与训练的 419 道客观题上的准确率（%），AirQA 官方判分，最多 8 步。

| 模型 | 单篇 | 跨论文 | 找论文 | 综合 | 合计 |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B 原始 | 59.4 | 12.8 | 77.8 | 50.6 | 53.5 |
| **Qwen2.5-7B SFT + GRPO** | **64.6** | **17.0** | **85.4** | **62.4** | **60.6** |
| DeepSeek（训练轨迹的来源） | 85.4 | 58.5 | 93.8 | 77.6 | 80.7 |

**改进检索工具**（DeepSeek，全部 563 道客观题）：75.0 → 加入论文元数据和按章节阅读 79.2 → 加入全文检索、PDF 原文和参考文献链接 **82.9**。170 道主观题由 GLM-5.3 判分，得分 82.4；判分模型与 AirQA 论文不同，不能直接比较。

**混合检索**（288 道找论文题，在题目给定的会议范围内）：

| 方法 | R@1 | R@5 | R@10 |
| --- | --- | --- | --- |
| BM25 | 63.9 | 83.3 | 87.5 |
| 向量（bge-base-en-v1.5） | 62.2 | 81.9 | 86.8 |
| BM25 + 向量，RRF 融合 | **69.8** | **87.5** | **93.4** |

<details>
<summary>评测口径</summary>

- 只用 AirQA 里只涉及文本和元数据的 733 道题：客观 563 道、主观 170 道。题型对应 AirQA 的 single、multiple、retrieval、comprehensive。
- 训练题是其余涉及表格、图片、公式的题。这些题里没有"找论文"题型，所以从评测集的 288 道里随机抽一半（144 道）用于训练，另一半留作评测，切分见 `results/retrieval_split.json`。训练前后对比用的 419 道 = 563 − 144。
- 每道题的得分和答案在 `results/*_scores.jsonl`，运行 `python split_scores.py results/*_objective_scores.jsonl` 可以重新算出上面的训练对比表。

</details>

## 工作方式

```mermaid
flowchart LR
    Q[问题] --> M[模型：写出子问题和已知 / 还缺，选一个工具]
    M -->|检索或阅读| T[工具]
    T --> E[证据库 E1、E2…]
    E --> M
    M -->|证据足够，或到第 8 步| A[答案 + 证据编号]
    A --> C[引用校验：证据能否支撑答案]
```

| 工具 | 作用 |
| --- | --- |
| `search_papers` | 在标题、摘要中混合检索，返回前 10 篇及作者、页数等元数据 |
| `search_fulltext` | 在所有论文的正文里检索，按论文汇总 |
| `search_chunks` | 在一篇论文内检索段落，用 bge-reranker-v2-m3 重排 |
| `read_section` | 读整个章节；也可以读参考文献、PDF 首页和超链接 |
| `find_in_paper` | 在 PDF 原文中精确查找关键词 |

**训练流程**

1. DeepSeek 在训练题上多次采样，只留答对的轨迹；每题取工具调用最少的一条，且不超过 6 步。
2. 用这些轨迹做 LoRA SFT，再合并进基座模型。
3. 在合并后的模型上做多轮 GRPO：模型在采样时真实调用检索工具，奖励是 AirQA 官方判分。

## 网页演示

**不需要 GPU，直接看录制好的例子**：6 道答对的例题，播放 SFT + GRPO 模型的真实运行过程。

```bash
python -m http.server 8000 -d web   # 打开 http://localhost:8000
```

**实时运行**：需要先建好索引（见下）。可以选 733 道题中的任意一道，模型可选 DeepSeek、GLM、本地 Qwen 或任何 OpenAI 兼容接口。页面上填写的 API key 不会保存。

```bash
CUDA_VISIBLE_DEVICES=0 python web_app.py --port 8501   # 加载索引约 2.5 分钟，打开 http://localhost:8501
```

![首页：题目列表、工具说明和训练前后对比](assets/web_home.png)

## 复现

### 1. 安装、下载数据、建索引

```bash
pip install -r requirements.txt
git clone https://github.com/OpenDFM/AirQA.git data/AirQA
(cd data/AirQA && python utils/download_utils.py --datatype metadata processed_data)
bash run_retrieval.sh   # 建索引并测试检索层
python pdf_text.py      # 可选：预下载评测题涉及的 PDF，否则第一次用到时下载
```

全量索引有 13,956 篇论文、约 100 万个段落，在一张 A100 上约需 2 小时，内存峰值约 36 GB。

### 2. 运行和评测 agent

在环境变量或仓库根目录的 `.env` 里设置 `DEEPSEEK_API_KEY`；主观题判分和错误归因还需要 `GLM_API_KEY`。

```bash
# 563 道客观题。--counts 依次是 single / multiple / retrieval / comprehensive 的题数
python run_agent.py --counts 96 94 288 85 --workers 8 --out results/agent/objective563.jsonl
# 170 道主观题
python run_agent.py --counts 65 73 0 32 --subjective --workers 8 --out results/agent/subjective170.jsonl
# 错误归因
LLM_PROVIDER=glm python analyze_errors.py results/agent/objective563.jsonl
```

### 3. 训练 Qwen2.5-7B

训练和推理用单独的环境：`pip install ms-swift==4.1.1 vllm==0.19.0 trl==0.29.1`。下面的 `swift`、`vllm` 和两个训练脚本在这个环境里运行，其余命令在第 1 步的环境里运行。

```bash
# 采样训练轨迹（实验中采了 3 遍，每遍换一个输出文件）
LLM_PROVIDER=deepseek-sample python run_agent.py --counts 120 102 0 101 --train --workers 12 --out data/train/sample1.jsonl

# SFT。评测轨迹里只会用到划入训练的那 144 道找论文题，其余自动跳过
python make_sft_data.py data/train/sft.jsonl data/train/sample*.jsonl results/agent/objective563.jsonl
bash train_sft.sh data/train/sft.jsonl output/sft
swift export --adapters output/sft/<版本>/<检查点> --merge_lora true --output_dir output/sft_merged

# GRPO。工具服务在训练期间保持运行
python make_grpo_data.py data/train/grpo.jsonl data/train/sample*.jsonl
CUDA_VISIBLE_DEVICES=1 python serve_tools.py
bash train_grpo.sh output/sft_merged data/train/grpo.jsonl output/grpo
```

在两张 A100 80GB 上，SFT 约 45 分钟，GRPO 约 10 小时。

评测训练后的模型：

```bash
export VLLM_API_KEY=local   # 本地服务的口令，服务端和客户端一致即可
vllm serve output/sft_merged --enable-lora --max-lora-rank 32 --lora-modules qwen-lora=output/grpo/<版本>/<检查点> \
    --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 65536 \
    --hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000.0}}'
LLM_PROVIDER=qwen-lora python run_agent.py --counts 96 94 288 85 --workers 8 --out results/agent/qwen_sft_grpo.jsonl
```

## 代码结构

| 部分 | 文件 |
| --- | --- |
| 检索 | `airqa_data.py` 读取、清洗、切块；`build_index.py` 建索引；`hybrid_retriever.py` 混合检索；`pdf_text.py` PDF 原文和超链接；`ref_links.py` 参考文献对应到语料论文；`test_retrieval.py`、`run_retrieval.sh` 检索测试 |
| Agent | `agent.py` 主循环和引用校验；`agent_prompts.py` 提示词和工具定义；`tools.py` 检索工具和证据库；`llm.py` 模型接口 |
| 评测 | `run_agent.py` 批量评测；`judge.py` 官方判分；`analyze_errors.py` 错误归因；`split_scores.py` 训练前后对比 |
| 训练 | `make_sft_data.py`、`train_sft.sh`；`make_grpo_data.py`、`train_grpo.sh`；`grpo_plugin.py` 多轮采样和奖励；`serve_tools.py` 采样时调用的工具服务 |
| 网页 | `web_app.py` 后端；`web/` 页面；`record_demo.py` 录制回放数据 |
| 结果 | `results/` 每道题的得分和答案，以及训练 / 评测切分 |
