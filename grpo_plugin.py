"""
ms-swift GRPO 插件（llm-eda 环境，--external_plugins grpo_plugin.py 加载）：

    airqa 多轮调度：模型每轮输出 hermes 格式的 <tool_call>，交给 serve_tools.py 执行，工具返回作为 role=tool 接回对话；
        调用 answer、没有工具调用或到达 --max_turns 时结束
    airqa 奖励：最后一轮 answer 的答案用 AirQA 官方 evaluate_airqa 判分（0 或 1），没有作答记 0

数据每行 {"messages", "tools", "qid"}，见 make_grpo_data.py；qid 是题目 uuid（ms-swift 自己占用了 uuid 这一列名）。
"""
import json
import re
import uuid

import requests
from swift.rewards import ORM, orms
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns

TOOLS_URL = "http://127.0.0.1:8100"
MAX_CHARS = 40000  # 超过后不再接工具结果，只让模型作答。60000 时有对话超过 --vllm_max_model_len（24576），vLLM 报 max_tokens=0 崩溃：系统提示里的工具定义不计入，有的文本约 2.5 字符一个 token
OUT_OF_BUDGET = "The context budget is used up: call answer now with the evidence you have."


def tool_calls(text):
    """解析不了的调用记为 (None, None)，工具服务会回一条错误让模型重发"""
    calls = []
    for raw in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S):
        try:
            call = json.loads(raw)
            calls.append((call["name"], call["arguments"]))
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append((None, None))
    return calls


class AirQAScheduler(MultiTurnScheduler):
    def check_finished(self, infer_request, response_choice, current_turn):
        calls = tool_calls(response_choice.message.content)
        return (super().check_finished(infer_request, response_choice, current_turn)
                or not calls or any(name == "answer" for name, _ in calls))

    def step(self, infer_request, response_choice, current_turn):
        data = infer_request.data_dict
        data.setdefault("sid", uuid.uuid4().hex)
        results = [requests.post(f"{TOOLS_URL}/tool", json={"sid": data["sid"], "uuid": data["qid"], "name": name,
                                                            "args": args}).json()["result"]
                   for name, args in tool_calls(response_choice.message.content)]
        if sum(len(m["content"] or "") for m in infer_request.messages) + sum(map(len, results)) > MAX_CHARS:
            results = [OUT_OF_BUDGET] * len(results)
        infer_request.messages += [{"role": "tool", "content": r} for r in results]
        return {"infer_request": infer_request}


class AirQAReward(ORM):
    def __call__(self, completions, qid, **kwargs):
        scores = []
        for text, q in zip(completions, qid):
            answer = next((args for name, args in tool_calls(text) if name == "answer"), None)
            if not isinstance(answer, dict) or "answer" not in answer:
                scores.append(0.0)
                continue
            r = requests.post(f"{TOOLS_URL}/score", json={"uuid": q, "answer": str(answer["answer"])})
            scores.append(float(r.json()["score"]))
        return scores


multi_turns["airqa"] = AirQAScheduler
orms["airqa"] = AirQAReward
