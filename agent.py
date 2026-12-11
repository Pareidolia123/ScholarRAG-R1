"""
论文问答 agent：模型通过函数调用自己决定每一步检索什么，最后调用 answer 作答，再单独做一次引用校验。

    每次检索都要写 sub_question（这一步要解决的子问题）和 missing（已经知道什么、还缺什么），
    相当于把 ChainOfRAG 的拆解和充分性判断交给模型自己写在工具参数里，阶段 4 的学生模型学的也是这一步。
"""
import json
import time

from llm import chat
from tools import EvidenceStore, format_item, paper_meta, search_chunks, search_papers

MAX_STEPS = 8  # 最后一步提示模型作答，只提供 answer 工具并按名字强制调用
FORCE_ANSWER = {"type": "function", "function": {"name": "answer"}}

SYSTEM = """You answer questions about AI research papers (ACL, ICLR, NeurIPS, ...) by searching a corpus of about 14,000 papers with tools.

Rules:
1. Decompose the question into sub-questions and solve them one at a time, calling exactly one tool per step. In every search call, fill `sub_question` (what this step resolves) and `missing` (what the evidence already tells you, and what is still missing).
2. "This paper" in the question refers to the anchor paper given in the user message: read it with search_chunks using its paper_id. To find any other paper, use search_papers, then read it with search_chunks. If the anchor paper only mentions another work (a method, dataset, tool or cited paper) and the question needs details of that work, find that work's own paper with search_papers and read it.
3. When looking for a paper from a description, the paper must match every detail of the description. If no candidate clearly matches, search again with different wording before answering.
4. Every search result is saved as evidence with an id such as E3. Answer only from the evidence. If the evidence is insufficient, keep searching; if a search only returns evidence you already have, change your strategy instead of rephrasing the same query.
5. The `answer` field is graded verbatim and must strictly follow the answer format, with no explanation. Write a string answer without surrounding quotes; write lists and dicts as Python literals. When the answer is a paper title, copy the title exactly as shown in the search_papers results.
6. In `evidence`, list only the ids that actually support the answer.
7. You have at most 8 steps; at the last step you must call answer."""

NUDGE = "Call a tool: keep searching, or call answer if the evidence is sufficient."
LAST_STEP = "This is the last step: call answer now with the best answer the evidence supports."

CHECK = """Decide whether the cited evidence supports the answer to the question.

Question: {question}
Answer: {answer}

Cited evidence:
{evidence}

The answer is supported only if every part of it can be derived from the cited evidence.
Reply with a JSON object: {{"supported": true or false, "reason": "one sentence"}}"""


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


STEP_ARGS = {
    "sub_question": {"type": "string", "description": "The sub-question this search resolves."},
    "missing": {"type": "string", "description": "What the evidence so far already tells you, and what is still missing."},
    "query": {"type": "string", "description": "The search query."},
}
SEARCH_PAPERS = tool("search_papers", "Search papers by title, abstract and keywords. Returns the top 10 papers.", {
    **STEP_ARGS,
    "conference": {"type": "string", "description": "Restrict the search to one conference, e.g. acl2023. Omit to search all papers."},
}, ["sub_question", "missing", "query"])
SEARCH_CHUNKS = tool("search_chunks", "Search passages inside one paper. Returns the top 3 passages.", {
    **STEP_ARGS,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to search in."},
}, ["sub_question", "missing", "query", "paper_id"])
ANSWER = tool("answer", "Submit the final answer.", {
    "answer": {"type": "string", "description": "The final answer, strictly in the required answer format, without explanation."},
    "evidence": {"type": "array", "items": {"type": "string"}, "description": 'Ids of the evidence supporting the answer, e.g. ["E2", "E5"].'},
}, ["answer", "evidence"])


def user_message(q):
    anchors = "\n".join(f"- paper_id={p} | {paper_meta[p]['title']} | {paper_meta[p]['conference']}"
                        for p in q["anchor_pdf"]) or "none"
    scope = f"conference={q['conference'][0]}" if q["conference"] else "all conferences (omit the conference argument)"
    return (f"Question: {q['question']}\nAnswer format: {q['answer_format']}\n"
            f"Anchor paper (\"this paper\"):\n{anchors}\nSearch scope for search_papers: {scope}")


def call_tool(store, name, args):
    if name == "search_papers":
        return search_papers(store, args["query"], args.get("conference"))
    return search_chunks(store, args["query"], args["paper_id"])


def check_support(question, answer, items):
    """引用校验：被引用的证据是否支撑答案。只记录结果，不改答案"""
    evidence = "\n\n".join(format_item(e) for e in items) or "(none)"
    msg, usage = chat([{"role": "user", "content": CHECK.format(question=question, answer=answer, evidence=evidence)}],
                      json_mode=True)
    return json.loads(msg["content"]), usage


def run(q):
    start = time.time()
    store = EvidenceStore()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(q)}]
    usage = {"prompt": 0, "completion": 0}
    n_calls = 0
    for step in range(1, MAX_STEPS + 1):
        last = step == MAX_STEPS
        if last:
            messages.append({"role": "user", "content": LAST_STEP})
        msg, u = chat(messages, [ANSWER] if last else [SEARCH_PAPERS, SEARCH_CHUNKS, ANSWER],
                      tool_choice=FORCE_ANSWER if last else None)
        usage = {k: usage[k] + u[k] for k in usage}
        messages.append(msg)
        calls = msg.get("tool_calls", [])
        n_calls += len(calls)
        final = next((tc for tc in calls if tc["function"]["name"] == "answer"), None)
        if final or last:
            break
        if not calls:
            messages.append({"role": "user", "content": NUDGE})
        for tc in calls:
            result = call_tool(store, tc["function"]["name"], json.loads(tc["function"]["arguments"]))
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    # DeepSeek 不严格遵守 tool_choice，最后一步仍可能不调用 answer：记为未作答（空答案，判 0 分）
    args = json.loads(final["function"]["arguments"]) if final else {"answer": "", "evidence": []}
    answer, evidence = str(args["answer"]), args["evidence"]
    verdict, u = check_support(q["question"], answer, [store.items[e] for e in evidence if e in store.items])
    usage = {k: usage[k] + u[k] for k in usage}
    return {
        "uuid": q["uuid"], "tags": q["tags"], "messages": messages,
        "answer": answer, "evidence": evidence, "evidence_store": list(store.items.values()),
        "supported": verdict["supported"], "support_reason": verdict["reason"],
        "tool_calls": n_calls, "steps": step, "usage": usage, "seconds": round(time.time() - start, 1),
    }
