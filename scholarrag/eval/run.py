"""
批量运行 agent，用 AirQA 官方判分函数评测只涉及 text / metadata 的题目（默认客观题）。在仓库根目录下运行：

    python -m scholarrag.eval.run --counts 1 1 1 1 --out results/agent/smoke.jsonl
    python -m scholarrag.eval.run --counts 96 94 288 85 --workers 8 --out results/agent/objective563.jsonl
    python -m scholarrag.eval.run --counts 65 73 0 32 --subjective --workers 8 --out results/agent/subjective170.jsonl
    LLM_PROVIDER=deepseek-sample python -m scholarrag.eval.run --counts 120 102 0 101 --train --workers 12 --out <训练轨迹>.jsonl

主观题用 AirQA 的 LLM 判分函数，判分模型见 judge.py（GLM-5.3 默认思考），与论文用的 GPT-4o-mini（官方代码现默认 gpt-5-mini）不同。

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

from scholarrag.agent.loop import MAX_STEPS, run
from scholarrag.retrieval.airqa import load_questions
from scholarrag.retrieval.index import AIRQA_DIR
from scholarrag.agent.llm import MODEL, PROVIDER, PROVIDERS

TYPES = ["single", "multiple", "retrieval", "comprehensive"]


def sample(questions, counts, kind, train):
    """
    每种题型用固定种子 0 抽题；kind 为 objective 或 subjective。
    评测题只取 text / metadata 的题（733 道）；train 时取其余涉及 table / image / formula 的 513 道，作为训练题。
    """
    picked = []
    for qtype, n in zip(TYPES, counts):
        pool = [q for q in questions if qtype in q["tags"] and kind in q["tags"]
                and bool(set(q["tags"]) & {"table", "image", "formula"}) == train]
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
    parser.add_argument("--train", action="store_true", help="用训练题（涉及 table / image / formula 的 513 道）")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数")
    parser.add_argument("--out", required=True, help="轨迹输出路径，例如 results/agent/objective563.jsonl")
    args = parser.parse_args()

    from scholarrag.eval.judge import JUDGE_NAME, evaluate_airqa, usage as judge_usage  # 导入时替换 AirQA 判分调用的模型

    questions = sample(load_questions(AIRQA_DIR), args.counts, "subjective" if args.subjective else "objective", args.train)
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

    judge = (f"，主观题判分模型 {JUDGE_NAME}，判分 token：输入 {judge_usage['prompt']:,}，输出 {judge_usage['completion']:,}"
             if args.subjective else "")
    summary = summarize(records, time.time() - start, judge)
    with open(args.out.removesuffix(".jsonl") + "_summary.md", "w") as f:
        f.write(f"# {os.path.basename(args.out).removesuffix('.jsonl')}\n\n" + summary)
    print(summary)
