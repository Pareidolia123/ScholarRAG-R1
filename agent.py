"""
论文问答 agent：模型通过函数调用自己决定每一步检索什么，最后调用 answer 作答，再单独做一次引用校验。

    每次检索都要写 sub_question（这一步要解决的子问题）和 missing（已经知道什么、还缺什么），
    相当于把 ChainOfRAG 的拆解和充分性判断交给模型自己写在工具参数里，阶段 4 的学生模型学的也是这一步。
"""
import json
import re
import time

from openai import BadRequestError

from llm import chat
from tools import (EvidenceStore, add_paper, find_in_paper, format_item, format_results, read_section, search_chunks,
                   search_fulltext, search_papers)

MAX_STEPS = 8  # 最后一步提示模型作答，只提供 answer 工具并按名字强制调用
FORCE_ANSWER = {"type": "function", "function": {"name": "answer"}}

SYSTEM = """You answer questions about AI research papers (ACL, ICLR, NeurIPS, ...) by searching a corpus of about 14,000 papers with tools.

Rules:
1. Decompose the question into sub-questions and solve them one at a time, calling exactly one tool per step. In every search or read call, fill `sub_question` (what this step resolves) and `missing` (what the evidence already tells you, and what is still missing).
2. "This paper" in the question refers to the anchor paper given in the user message: read it with search_chunks, read_section or find_in_paper using its paper_id. To find any other paper, use search_papers, then read it. If the anchor paper only mentions another work (a method, dataset, tool or cited paper) and the question needs details of that work, find that work's own paper with search_papers and read it.
3. Pick the tool that fits. search_chunks returns a few passages relevant to a query. read_section reads a whole section, e.g. to list every item of a kind or to see a full table of results described in text; it also has three special sections: "References" (the numbered reference list; cited papers that are in the corpus come with their paper_id, so you can read them directly), "First page (PDF)" (the PDF's first page with authors, affiliations, emails and first-page footnotes) and "Hyperlinks (PDF)". find_in_paper returns every sentence of the PDF, including footnotes and hyperlinks, that contains an exact keyword: use it for URLs ("github", "http"), emails ("@"), numbers and names that passage search misses. Authors, venue, page count and PDF link of a paper are shown with it in search_papers results and for the anchor paper.
4. search_papers only matches titles, abstracts and keywords. If a paper is described by details of its content (method, experiments, datasets, numbers) and search_papers does not find a paper matching every detail, use search_fulltext, which searches the full text of all papers.
5. When looking for a paper from a description, the paper must match every detail of the description. If no candidate clearly matches, search again with different wording before answering. The answer must be a corpus paper, i.e. one listed with a paper_id in search results: a title only mentioned inside a passage or a reference entry without paper_id is a cited work, not a candidate; look it up with search_papers first.
6. Every search result is saved as evidence with an id such as E3. Answer only from the evidence. If the evidence is insufficient, keep searching; if a search only returns evidence you already have, change your strategy instead of rephrasing the same query.
7. The `answer` field is graded verbatim and must strictly follow the answer format, with no explanation. Write a string answer without surrounding quotes; write lists and dicts as Python literals. When the answer is a paper title, copy the title exactly as shown in the search results.
8. In `evidence`, list only the ids that actually support the answer.
9. You have at most 8 steps; at the last step you must call answer."""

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
    "sub_question": {"type": "string", "description": "The sub-question this step resolves."},
    "missing": {"type": "string", "description": "What the evidence so far already tells you, and what is still missing."},
}
QUERY = {"query": {"type": "string", "description": "The search query."}}
SEARCH_PAPERS = tool("search_papers", "Search papers by title, abstract and keywords. Returns the top 10 papers with their metadata.", {
    **STEP_ARGS, **QUERY,
    "conference": {"type": "string", "description": "Restrict the search to one conference, e.g. acl2023. Omit to search all papers."},
}, ["sub_question", "missing", "query"])
SEARCH_FULLTEXT = tool("search_fulltext", "Search the full text of all papers. Returns the 10 papers with the best-matching "
                       "passages, one passage each.", {
    **STEP_ARGS, **QUERY,
    "conference": {"type": "string", "description": "Restrict the search to one conference, e.g. acl2023. Omit to search all papers."},
}, ["sub_question", "missing", "query"])
SEARCH_CHUNKS = tool("search_chunks", "Search passages inside one paper. Returns the top 3 passages.", {
    **STEP_ARGS, **QUERY,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to search in."},
}, ["sub_question", "missing", "query", "paper_id"])
READ_SECTION = tool("read_section", "Read a whole section of one paper, including its subsections (at most 3,000 words). "
                    "If no section matches, returns the paper's section titles.", {
    **STEP_ARGS,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to read."},
    "section": {"type": "string", "description": 'Section title or part of it, e.g. "Experiments", "4.2" or "References".'},
}, ["sub_question", "missing", "paper_id", "section"])
FIND_IN_PAPER = tool("find_in_paper", "Find every sentence in one paper's PDF (including footnotes and hyperlinks) that "
                     "contains a keyword, case-insensitive. Returns up to 15 sentences.", {
    **STEP_ARGS,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to search in."},
    "keyword": {"type": "string", "description": 'A word or short phrase, e.g. "github", "@", "Table 3" or "CIFAR-10".'},
}, ["sub_question", "missing", "paper_id", "keyword"])
ANSWER = tool("answer", "Submit the final answer.", {
    "answer": {"type": "string", "description": "The final answer, strictly in the required answer format, without explanation."},
    "evidence": {"type": "array", "items": {"type": "string"}, "description": 'Ids of the evidence supporting the answer, e.g. ["E2", "E5"].'},
}, ["answer", "evidence"])


TOOLS = [SEARCH_PAPERS, SEARCH_FULLTEXT, SEARCH_CHUNKS, READ_SECTION, FIND_IN_PAPER, ANSWER]


def user_message(store, q):
    """锚点论文连同元数据一起编入证据库，"这篇论文有几页"之类的问题可以直接引用"""
    anchors = format_results([add_paper(store, p) for p in q["anchor_pdf"]]) if q["anchor_pdf"] else "none"
    scope = f"conference={q['conference'][0]}" if q["conference"] else "all conferences (omit the conference argument)"
    return (f"Question: {q['question']}\nAnswer format: {q['answer_format']}\n"
            f"Anchor paper (\"this paper\"), already saved as evidence:\n{anchors}\nSearch scope for search_papers: {scope}")


def parse_args(tc):
    """DeepSeek 偶尔给出不合法的 JSON 参数，此时返回 None：检索工具回一条错误让模型重发，answer 记为未作答"""
    try:
        return json.loads(tc["function"]["arguments"])
    except json.JSONDecodeError:
        return None


def call_tool(store, name, args):
    if name == "search_papers":
        return search_papers(store, args["query"], args.get("conference"))
    if name == "search_fulltext":
        return search_fulltext(store, args["query"], args.get("conference"))
    if name == "read_section":
        return read_section(store, args["paper_id"], args["section"])
    if name == "find_in_paper":
        return find_in_paper(store, args["paper_id"], args["keyword"])
    return search_chunks(store, args["query"], args["paper_id"])


def check_support(question, answer, items, chat=chat):
    """引用校验：被引用的证据是否支撑答案。只记录结果，不改答案"""
    evidence = "\n\n".join(format_item(e) for e in items) or "(none)"
    msg, usage = chat([{"role": "user", "content": CHECK.format(question=question, answer=answer, evidence=evidence)}],
                      json_mode=True)
    return json.loads(msg["content"]), usage


def steps(q, chat=chat):
    """
    逐步解一道题，每次模型回复、每次工具调用之后产出一个事件，网页演示用它实时展示过程：
        start  开题时编入证据库的锚点论文
        model  一次模型回复：思考过程（思考模型才有）、文字说明、决定调用的工具和参数
        tool   一次工具调用返回的证据条目（没有条目时给出工具返回的原文，如章节列表）
        done   完整记录，与 run 的返回值相同
    chat 是调用模型的函数，默认用 llm.py 里按环境变量选的模型。
    """
    start = time.time()
    store = EvidenceStore()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(store, q)}]
    yield {"event": "start", "evidence": list(store.items.values())}
    usage = {"prompt": 0, "completion": 0}
    n_calls = 0
    final = None
    for step in range(1, MAX_STEPS + 1):
        last = step == MAX_STEPS
        if last:
            messages.append({"role": "user", "content": LAST_STEP})
        try:
            msg, u = chat(messages, [ANSWER] if last else TOOLS, tool_choice=FORCE_ANSWER if last else None)
        except BadRequestError:  # 本地模型（vLLM）的上下文超过 max-model-len：停止，按未作答处理
            break
        thinking = msg.pop("reasoning", "")
        usage = {k: usage[k] + u[k] for k in usage}
        messages.append(msg)
        calls = msg.get("tool_calls", [])
        n_calls += len(calls)
        parsed = [parse_args(tc) for tc in calls]
        yield {"event": "model", "step": step, "last": last, "thinking": thinking, "content": msg["content"], "usage": u,
               "calls": [{"id": tc["id"], "name": tc["function"]["name"], "args": a or {}}
                         for tc, a in zip(calls, parsed)]}
        final = next((tc for tc in calls if tc["function"]["name"] == "answer"), None)
        if final or last:
            break
        if not calls:
            messages.append({"role": "user", "content": NUDGE})
        for tc, a in zip(calls, parsed):
            result = (call_tool(store, tc["function"]["name"], a) if a is not None
                      else "Error: the tool arguments are not valid JSON. Call the tool again.")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            ids = re.findall(r"^\[(E\d+)\]", result, re.M)
            yield {"event": "tool", "step": step, "id": tc["id"], "evidence": [store.items[i] for i in ids],
                   "text": "" if ids else result}

    # DeepSeek 不严格遵守 tool_choice，最后一步仍可能不调用 answer：记为未作答（空答案，判 0 分）
    args = (final and parse_args(final)) or {"answer": "", "evidence": []}
    answer, evidence = str(args["answer"]), args["evidence"]
    verdict, u = check_support(q["question"], answer, [store.items[e] for e in evidence if e in store.items], chat)
    usage = {k: usage[k] + u[k] for k in usage}
    yield {"event": "done", "record": {
        "uuid": q["uuid"], "tags": q["tags"], "messages": messages,
        "answer": answer, "evidence": evidence, "evidence_store": list(store.items.values()),
        "supported": verdict["supported"], "support_reason": verdict["reason"],
        "tool_calls": n_calls, "steps": step, "usage": usage, "seconds": round(time.time() - start, 1),
    }}


def run(q):
    return list(steps(q))[-1]["record"]
