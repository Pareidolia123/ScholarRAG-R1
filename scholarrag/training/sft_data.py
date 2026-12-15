"""
把 DeepSeek 在训练题上的轨迹转成 ms-swift 的 SFT 数据（jsonl，每行 {"tools", "messages"}）。在仓库根目录下运行：

    python -m scholarrag.training.sft_data <输出 jsonl> <轨迹 jsonl>...

只保留答对的轨迹（score == 1）且不超过 MAX_STEPS 步，每题最多 PER_QUESTION 条，工具调用少的优先；工具参数不是合法 JSON 的轨迹丢掉。
只留最短的正确轨迹，是为了让模型学会找到证据就作答，而不是把步数用满。
评测题的轨迹自动跳过，只有划入训练的那一半 retrieval 题（results/retrieval_split.json）例外。
assistant 的工具调用直接写成 Qwen2.5 原生的 hermes 格式（<tool_call>{"name", "arguments"}</tool_call>），
与 vLLM 推理时 Qwen 的对话模板一致；工具返回用 role=tool，ms-swift 的 hermes 模板会把连续的工具返回合并成一轮。
ms-swift 要求 user / assistant 交替，工具返回算 user 轮，所以紧跟在工具返回后的用户消息（最后一步的"现在作答"提示）去掉。
"""
import json
import sys
from collections import defaultdict

from scholarrag.agent.prompts import TOOLS

PER_QUESTION = 1
MAX_STEPS = 6
train_retrieval = set(json.load(open("results/retrieval_split.json"))["train"])


def assistant_text(m):
    calls = [json.dumps({"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])},
                        ensure_ascii=False) for tc in m.get("tool_calls", [])]
    return "\n".join(([m["content"]] if m["content"] else []) + [f"<tool_call>\n{c}\n</tool_call>" for c in calls])


def convert(record):
    messages = []
    for m in record["messages"]:
        if m["role"] == "user" and messages[-1]["role"] == "tool":
            continue
        if m["role"] == "assistant":
            messages.append({"role": "assistant", "content": assistant_text(m)})
        else:
            messages.append({"role": m["role"], "content": m["content"]})
    return {"tools": TOOLS, "messages": messages}


def for_training(record):
    """训练题是涉及 table / image / formula 的题，加上一半 retrieval 题"""
    return bool(set(record["tags"]) & {"table", "image", "formula"}) or record["uuid"] in train_retrieval


def valid(record):
    try:
        for m in record["messages"]:
            for tc in m.get("tool_calls", []):
                json.loads(tc["function"]["arguments"])
    except json.JSONDecodeError:
        return False
    return True


if __name__ == "__main__":
    by_question = defaultdict(list)
    for path in sys.argv[2:]:
        for line in open(path):
            r = json.loads(line)
            if r["score"] == 1 and r["steps"] <= MAX_STEPS and for_training(r) and valid(r):
                by_question[r["uuid"]].append(r)
    with open(sys.argv[1], "w") as f:
        n = 0
        for rs in by_question.values():
            for r in sorted(rs, key=lambda r: r["tool_calls"])[:PER_QUESTION]:
                f.write(json.dumps(convert(r), ensure_ascii=False) + "\n")
                n += 1
    print(f"{len(by_question)} 道题有答对的轨迹，写出 {n} 条到 {sys.argv[1]}")
