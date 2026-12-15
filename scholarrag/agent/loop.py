"""
论文问答 agent：模型通过函数调用自己决定每一步检索什么，最后调用 answer 作答，再单独做一次引用校验。

    每次检索都要写 sub_question（这一步要解决的子问题）和 missing（已经知道什么、还缺什么），
    相当于把 ChainOfRAG 的拆解和充分性判断交给模型自己写在工具参数里，SFT + GRPO 训练的 Qwen2.5-7B 学的也是这一步。
"""
import json
import re
import time

from openai import BadRequestError

from scholarrag.agent.prompts import (ANSWER, CHECK, FORCE_ANSWER, LAST_STEP, MAX_STEPS, NUDGE, SYSTEM,  # noqa: F401
                                     TOOLS)
from scholarrag.agent.llm import chat
from scholarrag.agent.tools import (EvidenceStore, add_paper, find_in_paper, format_item, format_results, read_section,
                                    search_chunks, search_fulltext, search_papers)


def user_message(store, q):
    """锚点论文连同元数据一起编入证据库，"这篇论文有几页"之类的问题可以直接引用"""
    anchors = format_results([add_paper(store, p) for p in q["anchor_pdf"]]) if q["anchor_pdf"] else "none"
    scope = f"conference={q['conference'][0]}" if q["conference"] else "all conferences (omit the conference argument)"
    return (f"Question: {q['question']}\nAnswer format: {q['answer_format']}\n"
            f"Anchor paper (\"this paper\"), already saved as evidence:\n{anchors}\nSearch scope for search_papers: {scope}")


def parse_args(tc):
    """参数不是合法的 JSON 对象（DeepSeek 偶尔、7B 小模型常见）时返回 None：检索工具回一条错误让模型重发，answer 记为未作答"""
    try:
        args = json.loads(tc["function"]["arguments"])
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


def run_tool(store, name, args):
    """
    agent 环境要接住模型的任何输出：参数不合法、缺参数、工具名或 paper_id 不存在时，把错误作为工具结果返回给模型，
    而不是让整批评测崩掉（7B 小模型常见，GRPO 采样时也一样）。
    """
    if args is None:
        return "Error: the tool arguments are not a valid JSON object. Call the tool again."
    try:
        return call_tool(store, name, args)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}. Check the tool name and its arguments, then call again."


def call_tool(store, name, args):
    if name == "search_papers":
        return search_papers(store, args["query"], args.get("conference"))
    if name == "search_fulltext":
        return search_fulltext(store, args["query"], args.get("conference"))
    if name == "read_section":
        return read_section(store, args["paper_id"], args["section"])
    if name == "find_in_paper":
        return find_in_paper(store, args["paper_id"], args["keyword"])
    if name == "search_chunks":
        return search_chunks(store, args["query"], args["paper_id"])
    raise ValueError(f"unknown tool {name}")


def check_support(question, answer, items, chat=chat):
    """引用校验：被引用的证据是否支撑答案。只记录结果，不改答案"""
    evidence = "\n\n".join(format_item(e) for e in items) or "(none)"
    msg, usage = chat([{"role": "user", "content": CHECK.format(question=question, answer=answer, evidence=evidence)}],
                      json_mode=True)
    try:  # json_mode 下 DeepSeek 偶尔在 JSON 对象后多输出内容，只取第一个对象；小模型可能漏字段或给不出 JSON
        verdict = json.JSONDecoder().raw_decode(msg["content"].strip())[0]
    except json.JSONDecodeError:
        verdict = {}
    return {"supported": verdict.get("supported") is True, "reason": str(verdict.get("reason", ""))}, usage


def steps(q, chat=chat):
    """
    逐步解一道题，每次模型回复、每次工具调用之后产出一个事件，网页演示用它实时展示过程：
        start  开题时编入证据库的锚点论文
        model  一次模型回复：思考过程（思考模型才有）、文字说明、决定调用的工具和参数
        tool   一次工具调用返回的证据条目（没有条目时给出工具返回的原文，如章节列表）
        done   完整记录，与 run 的返回值相同
    chat 是调用模型的函数，默认用 scholarrag/agent/llm.py 里按环境变量选的模型。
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
            result = run_tool(store, tc["function"]["name"], a)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            ids = re.findall(r"^\[(E\d+)\]", result, re.M)
            yield {"event": "tool", "step": step, "id": tc["id"], "evidence": [store.items[i] for i in ids],
                   "text": "" if ids else result}

    # DeepSeek 不严格遵守 tool_choice，最后一步仍可能不调用 answer：记为未作答（空答案，判 0 分）
    args = (final and parse_args(final)) or {}
    answer = str(args.get("answer", ""))
    evidence = [str(e) for e in args.get("evidence", [])] if isinstance(args.get("evidence"), list) else []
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
