"""
批量运行 agent，用 AirQA 官方判分函数评测只涉及 text / metadata 的题目（默认客观题）。在仓库根目录下运行：

    python run_agent.py --counts 1 1 1 1 --out results/agent/smoke4.jsonl
    python run_agent.py --counts 15 15 10 10 --workers 8 --out results/agent/stage2_dev50.jsonl
    python run_agent.py --counts 65 73 0 32 --subjective --workers 8 --out results/agent/subjective170.jsonl

主观题用 AirQA 的 LLM 判分函数，判分模型固定为 GLM-5.3（默认思考），与论文用的 gpt-5-mini 不同。

输出：<out>（每题一条完整轨迹）和 <out 去掉 .jsonl>_summary.md（按题型汇总）
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from agent import MAX_STEPS, run
from airqa_data import load_questions
from build_index import AIRQA_DIR
from llm import MODEL, PROVIDER, PROVIDERS

sys.path.insert(0, "data/AirQA")  # 官方评测代码 data/AirQA/evaluation

TYPES = ["single", "multiple", "retrieval", "comprehensive"]


def sample(questions, counts, kind):
    """每种题型用固定种子 0 抽题，只取 text / metadata 的题（不涉及 table / image / formula）；kind 为 objective 或 subjective"""
    picked = []
    for qtype, n in zip(TYPES, counts):
        pool = [q for q in questions if qtype in q["tags"] and kind in q["tags"]
                and not set(q["tags"]) & {"table", "image", "formula"}]
        picked += random.Random(0).sample(pool, n)
    return picked


def run_and_score(q):
    r = run(q)
    r["score"] = evaluate_airqa(r["answer"], q)
    return r


def avg(values):
    values = list(values)
    return sum(values) / len(values)


def summarize(records, elapsed, judge):
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    lines = [f"- commit `{commit}`；命令 `python {' '.join(sys.argv)}`",
             f"- 模型 {MODEL}（LLM_PROVIDER={PROVIDER}，额外参数 {PROVIDERS[PROVIDER][3]}），temperature=0，最多 {MAX_STEPS} 步；准确率用 AirQA 官方 evaluate_airqa 判分{judge}",
             "",
             "| 题型 | 题数 | 准确率 | 引用支撑率 | 平均工具调用 | 平均 token |",
             "| --- | --- | --- | --- | --- | --- |"]
    for qtype in TYPES + ["全部"]:
        rs = [r for r in records if qtype in r["tags"] or qtype == "全部"]
        if not rs:
            continue
        lines.append(f"| {qtype} | {len(rs)} | {avg(r['score'] for r in rs):.3f} | {avg(r['supported'] for r in rs):.3f} "
                     f"| {avg(r['tool_calls'] for r in rs):.1f} | {avg(sum(r['usage'].values()) for r in rs):,.0f} |")
    prompt = sum(r["usage"]["prompt"] for r in records)
    completion = sum(r["usage"]["completion"] for r in records)
    lines.append(f"\n总 token：{prompt + completion:,}（输入 {prompt:,}，输出 {completion:,}）；总耗时 {elapsed / 60:.1f} 分钟")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=int, nargs=4, default=[1, 1, 1, 1],
                        metavar=("SINGLE", "MULTIPLE", "RETRIEVAL", "COMPREHENSIVE"), help="每种题型抽几道")
    parser.add_argument("--subjective", action="store_true", help="测主观题（默认测客观题）")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数")
    parser.add_argument("--out", required=True, help="轨迹输出路径，例如 results/agent/stage2_dev50.jsonl")
    args = parser.parse_args()

    judge = ""
    if args.subjective:
        # AirQA 的 LLM 判分函数从环境变量读取接口地址和 key，并在导入时读取 DEFAULT_LLM_MODEL，所以要在导入之前设置
        base_url, judge_model, key_env, _ = PROVIDERS["glm-think"]
        os.environ.update(OPENAI_BASE_URL=base_url, OPENAI_API_KEY=os.environ[key_env], DEFAULT_LLM_MODEL=judge_model)
        judge = f"，主观题判分模型 {judge_model}（默认思考）"
    from evaluation.evaluator import evaluate_airqa

    questions = sample(load_questions(AIRQA_DIR), args.counts, "subjective" if args.subjective else "objective")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    records, start = [], time.time()
    with open(args.out, "w") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_and_score, q) for q in questions]  # 判分也在线程里做：LLM 判分较慢
        for future in as_completed(futures):
            r = future.result()
            records.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            qtype = next(t for t in TYPES if t in r["tags"])
            print(f"[{len(records)}/{len(questions)}] {r['uuid'][:8]} {qtype:13s} score={r['score']:.2g} "
                  f"supported={r['supported']} calls={r['tool_calls']} {r['seconds']}s | {r['answer'][:100]}", flush=True)

    summary = summarize(records, time.time() - start, judge)
    with open(args.out.removesuffix(".jsonl") + "_summary.md", "w") as f:
        f.write(f"# {os.path.basename(args.out).removesuffix('.jsonl')}\n\n" + summary)
    print(summary)
