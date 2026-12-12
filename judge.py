"""
AirQA 官方判分 evaluate_airqa，其中主观题 LLM 判分调用模型的那一步换成 llm.py 的模型，usage 累计判分用掉的 token。
判分模型用 glm-think（GLM-5.3 默认思考，每题输出约 2 千 token、约 0.01 美元）。试过 glm（reasoning_effort=low）：
重判 170 道主观题只有 86% 与思考模式一致，分数 0.806 → 0.688，判得明显偏严，不用。
"""
import functools
import sys

sys.path.insert(0, "data/AirQA")  # 官方评测代码 data/AirQA/evaluation

from evaluation import llm_functions
from evaluation.evaluator import evaluate_airqa  # noqa: F401  供调用方导入
from llm import PROVIDERS, from_provider

JUDGE = "glm-think"
JUDGE_NAME = f"{PROVIDERS[JUDGE][1]}（{JUDGE}，额外参数 {PROVIDERS[JUDGE][3]}）"
usage = {"prompt": 0, "completion": 0}


@functools.cache
def judge_llm():
    """第一次判分时才建模型：只测客观题时不需要 GLM 的 key"""
    return from_provider(JUDGE)


def call_judge(messages, model, temperature):
    msg, u = judge_llm().chat(messages)
    for k in usage:
        usage[k] += u[k]
    return msg["content"].strip()


llm_functions.call_llm_with_message = call_judge
