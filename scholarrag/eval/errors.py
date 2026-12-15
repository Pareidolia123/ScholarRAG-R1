"""
错误归因：先用规则算三个信号，再让 LLM 读轨迹，把规则判不了的错题分到四类里。在仓库根目录下运行：

    LLM_PROVIDER=glm python -m scholarrag.eval.errors <轨迹 jsonl>

用 glm（reasoning_effort=low）即可：抽查的 16 道错题里 15 道与思考模式归因相同，费用约为五分之一。

信号：证据库里有没有标准答案（标准答案的所有字符串部分都原样出现）；有没有找到 reference 论文；是否用满 8 步。
规则：标准答案在证据库里 -> 找到了但答案没用上；没找到 reference 论文且用满 8 步 -> 检索没找到证据；其余交给 LLM。
输出：<轨迹去掉 .jsonl>_errors.jsonl（每道错题的信号和类别）和 _errors.md（各类占比）
每判完一题就追加写入 _errors.jsonl；GLM 偶尔很久不返回，中断后重跑会跳过已判过的题。
"""
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from scholarrag.retrieval.airqa import load_questions
from scholarrag.retrieval.index import AIRQA_DIR
from scholarrag.agent.llm import MODEL, PROVIDER, chat

# 与 scholarrag/agent/loop.py / scholarrag/eval/run.py 一致；不直接导入它们，因为导入 agent 会加载检索索引
MAX_STEPS = 8
TYPES = ["single", "multiple", "retrieval", "comprehensive"]

CATEGORIES = {
    "retrieval_miss": "检索没找到证据",
    "unused": "找到了但答案没用上",
    "early_stop": "过早停止搜索",
    "wrong_paper": "跨论文用错证据",
    "other": "其他（格式或标准答案问题）",
}

CLASSIFY = """An agent answered a question about AI research papers by searching a paper corpus, and its answer was graded wrong. Read its trajectory and classify the main cause of the error.

Categories:
- retrieval_miss: the agent searched for the needed evidence, but the searches never returned it (the right paper or passage is not in any search result).
- unused: the needed evidence is in the search results, but the final answer ignores, misreads or miscomputes it.
- early_stop: the agent answered before gathering the needed evidence while it still had steps left, e.g. it accepted a paper that only partly matches the description, or guessed.
- wrong_paper: the answer uses evidence from a different paper than the one the question asks about (e.g. the anchor paper instead of the cited work, or one candidate paper instead of another).
- other: the answer is semantically correct but failed the format check, or the gold answer itself is wrong or unanswerable.

Question: {question}
Answer format: {answer_format}
Gold answer (grading function {eval_func}): {gold}
Agent's answer: {answer}

Rule-based signals: gold answer verbatim in the evidence: {gold_in_store}; reference papers {refs} found in the evidence: {ref_found}; steps used: {steps} of {max_steps}.

Trajectory (each search result truncated):
{trajectory}

Reply with a JSON object: {{"category": one of {names}, "reason": "one sentence, without double quotes inside"}}"""


def gold_strings(kwargs):
    """评测参数里标准答案的字符串部分；数字、布尔值和太短的字符串在原文里查找不可靠，不计入"""
    out = []

    def walk(x):
        if isinstance(x, str) and len(x.strip()) >= 4:
            out.append(x)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    walk(kwargs.get("gold"))
    walk(kwargs.get("reference_answer"))
    for sub in kwargs.get("eval_kwargs_list", []):
        out += gold_strings(sub)
    return out


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def signals(r, q):
    store = " ".join(norm(json.dumps(e, ensure_ascii=False)) for e in r["evidence_store"])
    golds = gold_strings(q["evaluator"]["eval_kwargs"])
    found = {e["paper_id"] for e in r["evidence_store"]}
    return {
        "gold_in_store": all(norm(g) in store for g in golds) if golds else None,
        "ref_found": set(q["reference_pdf"]) <= found if q["reference_pdf"] else None,
        "used_all_steps": r["steps"] == MAX_STEPS,
    }


def rule(s):
    if s["gold_in_store"]:
        return "unused"
    if s["ref_found"] is False and s["used_all_steps"]:
        return "retrieval_miss"
    return None


def trajectory(messages):
    lines = []
    for m in messages[1:]:
        if m["role"] == "user":
            lines.append(f"USER: {m['content']}")
        elif m["role"] == "assistant":
            lines += [f"CALL {tc['function']['name']}: {tc['function']['arguments']}" for tc in m.get("tool_calls", [])]
        else:
            lines.append("RESULT:\n" + "\n\n".join(block[:400] for block in m["content"].split("\n\n")))
    return "\n\n".join(lines)


def classify(r, q, s):
    prompt = CLASSIFY.format(
        question=q["question"], answer_format=q["answer_format"], eval_func=q["evaluator"]["eval_func"],
        gold=json.dumps(q["evaluator"]["eval_kwargs"], ensure_ascii=False), answer=r["answer"] or "(no answer)",
        gold_in_store=s["gold_in_store"], refs=q["reference_pdf"], ref_found=s["ref_found"],
        steps=r["steps"], max_steps=MAX_STEPS, trajectory=trajectory(r["messages"]), names=list(CATEGORIES))
    msg, _ = chat([{"role": "user", "content": prompt}], json_mode=True)
    return json.loads(msg["content"])


def analyze(r, q):
    s = signals(r, q)
    category = rule(s)
    verdict = {"category": category, "reason": "rule"} if category else classify(r, q, s)
    return {"uuid": r["uuid"], "type": next(t for t in TYPES if t in r["tags"]), "answer": r["answer"],
            "gold": q["evaluator"]["eval_kwargs"], **s, "source": "rule" if category else "llm",
            "category": verdict["category"], "reason": verdict["reason"]}  # 只取这两项：模型偶尔在 JSON 里多写别的键


def report(errors, n_total, path):
    lines = [f"# 错误归因：{path}", "",
             f"- 共 {n_total} 题，错 {len(errors)} 题；规则判定 {sum(e['source'] == 'rule' for e in errors)} 题，"
             f"其余由 {MODEL}（LLM_PROVIDER={PROVIDER}）读轨迹判定（命令 `python {' '.join(sys.argv)}`）",
             f"- 信号：标准答案在证据库里 {sum(e['gold_in_store'] is True for e in errors)} 题；"
             f"没找到 reference 论文 {sum(e['ref_found'] is False for e in errors)} 题；用满 {MAX_STEPS} 步 {sum(e['used_all_steps'] for e in errors)} 题",
             "", "| 类别 | " + " | ".join(TYPES) + " | 合计 | 占错题 |", "| --- " * (len(TYPES) + 3) + "|"]
    counts = Counter((e["category"], e["type"]) for e in errors)
    for c, name in CATEGORIES.items():
        total = sum(counts[c, t] for t in TYPES)
        lines.append(f"| {name} | " + " | ".join(str(counts[c, t]) for t in TYPES) + f" | {total} | {total / len(errors):.1%} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = sys.argv[1]
    out = path.removesuffix(".jsonl")
    questions = {q["uuid"]: q for q in load_questions(AIRQA_DIR)}
    records = [json.loads(line) for line in open(path)]
    done = {json.loads(line)["uuid"] for line in open(out + "_errors.jsonl")} if os.path.exists(out + "_errors.jsonl") else set()
    wrong = [r for r in records if r["score"] < 1 and r["uuid"] not in done]
    with open(out + "_errors.jsonl", "a") as f, ThreadPoolExecutor(8) as pool:
        for future in as_completed([pool.submit(analyze, r, questions[r["uuid"]]) for r in wrong]):
            f.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
            f.flush()
    errors = [json.loads(line) for line in open(out + "_errors.jsonl")]
    summary = report(errors, len(records), path)
    with open(out + "_errors.md", "w") as f:
        f.write(summary)
    print(summary)
