# ScholarRAG-R1: A Multi-Step Retrieval Agent for AI-Paper Question Answering

Answer questions over roughly 14k AI conference papers (ACL, ICLR, NeurIPS, etc.). The agent decomposes questions into sub-questions, selects retrieval tools, decides whether the evidence is sufficient, answers with evidence IDs, and then separately verifies that the cited evidence supports the answer. We first build a complete retrieval agent with DeepSeek, then use its trajectories for SFT + GRPO on Qwen2.5-7B so that the 7B model can perform the same multi-step retrieval locally.

The dataset and evaluation scripts come from [AirQA](https://github.com/OpenDFM/AirQA) (ICLR 2026).

![Run in progress: step-by-step retrieval, answer, citation check, and official scoring](assets/web_run.png)

## Results

**Training Qwen2.5-7B**: accuracy (%) on the 419 held-out objective questions, scored by the official AirQA evaluator, with at most 8 steps.

| Model | Single-paper | Cross-paper | Paper retrieval | Comprehensive | Overall |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B original | 59.4 | 12.8 | 77.8 | 50.6 | 53.5 |
| **Qwen2.5-7B SFT + GRPO** | **91.7** | **70.2** | **94.4** | **89.4** | **87.3** |
| DeepSeek (source of the training trajectories) | 85.4 | 58.5 | 93.8 | 77.6 | 80.7 |

The 170 subjective questions are scored by GLM-5.3: Qwen2.5-7B SFT + GRPO scores **85.9** (DeepSeek 82.4).

**Improving the retrieval tools** (DeepSeek, all 563 objective questions): 75.0 → 79.2 with paper metadata and section-level reading → **82.9** with full-text search, PDF text, and reference links.

**Hybrid retrieval** (288 paper-retrieval questions, within each question's conference scope):

| Method | R@1 | R@5 | R@10 |
| --- | --- | --- | --- |
| BM25 | 63.9 | 83.3 | 87.5 |
| Dense (bge-base-en-v1.5) | 62.2 | 81.9 | 86.8 |
| BM25 + dense, RRF fusion | **69.8** | **87.5** | **93.4** |

<details>
<summary>Evaluation details</summary>

- We use only the 733 AirQA questions involving text and metadata: 563 objective and 170 subjective. Question types follow AirQA's single, multiple, retrieval, and comprehensive categories.
- Training questions are the remaining questions involving tables, images, or formulas. These contain no paper-retrieval questions, so we randomly sample half of the 288 retrieval questions from the evaluation set (144) for training and hold out the other half. The split is stored in `results/retrieval_split.json`. The 419-question before/after comparison set is 563 − 144.
- Per-question evaluation records and the training / evaluation split are in `results/`.

</details>

## How it works

```mermaid
flowchart LR
    Q[Question] --> M[Model: sub-question and known / missing, choose a tool]
    M -->|retrieve or read| T[Tool]
    T --> E[Evidence store E1, E2...]
    E --> M
    M -->|enough evidence, or step 8| A[Answer + evidence IDs]
    A --> C[Citation check: does the evidence support the answer?]
```

| Tool | Purpose |
| --- | --- |
| `search_papers` | Hybrid search over titles and abstracts; returns the top 10 papers with authors, page counts, etc. |
| `search_fulltext` | Searches the main text of all papers and aggregates results by paper |
| `search_chunks` | Searches passages within a paper, reranked with bge-reranker-v2-m3 |
| `read_section` | Reads a full section, or the references, first PDF page, and hyperlinks |
| `find_in_paper` | Exact keyword search in the original PDF text |

**Training pipeline**

1. DeepSeek samples the training questions multiple times; only correct trajectories are kept. For each question, we keep the trajectory with the fewest tool calls, up to 6 steps.
2. We run LoRA SFT on these trajectories and merge the adapter into the base model.
3. We then run multi-turn GRPO on the merged model: the model actually calls retrieval tools during sampling, and the reward is the official AirQA score.

## Web demo

**No GPU required to view recorded examples**: 6 correctly answered examples replay the real run of the SFT + GRPO model.

```bash
python -m http.server 8000 -d web   # then open http://localhost:8000
```

**Live run**: build the index first (see below). You can select any of the 733 questions and choose DeepSeek, GLM, local Qwen, or any OpenAI-compatible endpoint. API keys entered on the page are not saved.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scholarrag.web.app --port 8501   # index loading takes ~2.5 min; open http://localhost:8501
```

**Screenshot tour** (recorded replay, no backend required):

<table>
  <tr>
    <td width="50%"><img src="assets/web_home.png" alt="Home page: question list, tool documentation, and before/after training comparison"></td>
    <td width="50%"><img src="assets/web_question.png" alt="Question detail: answer format, anchor paper, retrieval scope, and training scores"></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/web_answer.png" alt="Final answer: cited evidence, citation verification, and official AirQA score"></td>
    <td width="50%"><img src="assets/web_evidence.png" alt="Evidence store with an expanded supporting passage"></td>
  </tr>
</table>

## Reproduction

Run all commands below from the repository root.

### 1. Install, download data, and build the index

```bash
pip install -r requirements.txt
git clone https://github.com/OpenDFM/AirQA.git data/AirQA
(cd data/AirQA && python utils/download_utils.py --datatype metadata processed_data)
bash scripts/run_retrieval.sh   # build the index and test the retrieval layer
python -m scholarrag.retrieval.pdf   # optional: pre-download PDFs for evaluation questions; otherwise fetched on first use
```

The full index has 13,956 papers and about 1 million passages. On one A100 it takes about 2 hours and peaks at about 36 GB of memory.

### 2. Run and evaluate the agent

Set `DEEPSEEK_API_KEY` in the environment or in `.env` at the repository root; subjective scoring and error attribution also need `GLM_API_KEY`.

```bash
# 563 objective questions. --counts is single / multiple / retrieval / comprehensive
python -m scholarrag.eval.run --counts 96 94 288 85 --workers 8 --out results/agent/objective563.jsonl
# 170 subjective questions
python -m scholarrag.eval.run --counts 65 73 0 32 --subjective --workers 8 --out results/agent/subjective170.jsonl
# Error attribution
LLM_PROVIDER=glm python -m scholarrag.eval.errors results/agent/objective563.jsonl
```

### 3. Train Qwen2.5-7B

Training and inference use a separate environment: `pip install ms-swift==4.1.1 vllm==0.19.0 trl==0.29.1`. The `swift`, `vllm`, and two training scripts below run in this environment; all other commands run in the environment from step 1.

```bash
# Sample training trajectories (we sampled 3 passes in the experiments, each to a different output file)
LLM_PROVIDER=deepseek-sample python -m scholarrag.eval.run --counts 120 102 0 101 --train --workers 12 --out data/train/sample1.jsonl

# SFT. Only the 144 retrieval questions assigned to training are used from evaluation trajectories; the rest are skipped automatically.
python -m scholarrag.training.sft_data data/train/sft.jsonl data/train/sample*.jsonl results/agent/objective563.jsonl
bash scripts/train_sft.sh data/train/sft.jsonl output/sft
swift export --adapters output/sft/<version>/<checkpoint> --merge_lora true --output_dir output/sft_merged

# GRPO. Keep the tool service running during training.
python -m scholarrag.training.grpo_data data/train/grpo.jsonl data/train/sample*.jsonl
CUDA_VISIBLE_DEVICES=1 python -m scholarrag.training.serve_tools
bash scripts/train_grpo.sh output/sft_merged data/train/grpo.jsonl output/grpo
```

On two A100 80GB GPUs, SFT takes about 45 minutes and GRPO about 10 hours.

Evaluate the trained model:

```bash
export VLLM_API_KEY=local   # the local service password; just keep it consistent between server and client
vllm serve output/sft_merged --enable-lora --max-lora-rank 32 --lora-modules qwen-lora=output/grpo/<version>/<checkpoint> \
    --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 65536 \
    --hf-overrides '{"rope_parameters": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000.0}}'
LLM_PROVIDER=qwen-lora python -m scholarrag.eval.run --counts 96 94 288 85 --workers 8 --out results/agent/qwen_sft_grpo.jsonl
```

## Code structure

| Component | Files |
| --- | --- |
| Retrieval | `scholarrag/retrieval/`: `airqa.py` loads, cleans, and chunks AirQA data; `index.py` builds the index; `hybrid.py` implements hybrid retrieval; `pdf.py` extracts PDF text and hyperlinks; `refs.py` maps references to corpus papers; `test_retrieval.py` tests the retrieval layer. `scripts/run_retrieval.sh` builds the index and runs the retrieval tests. |
| Agent | `scholarrag/agent/`: `loop.py` runs the agent loop and citation verification; `prompts.py` defines prompts and tools; `tools.py` implements the retrieval tools and evidence store; `llm.py` provides model interfaces. |
| Evaluation | `scholarrag/eval/`: `run.py` runs batch evaluation; `judge.py` wraps the official AirQA scorer; `errors.py` performs error attribution; `scores.py` compares results before and after training. |
| Training | `scholarrag/training/`: `sft_data.py` and `grpo_data.py` build training data; `grpo_plugin.py` implements multi-turn sampling and rewards; `serve_tools.py` runs the tool service used during sampling. The training scripts are in `scripts/`. |
| Web | `scholarrag/web/app.py` is the backend; `scholarrag/web/record_demo.py` records replay data; `web/` contains the frontend. |
| Results | `results/` contains per-question scores and answers, along with the training / evaluation split. |
