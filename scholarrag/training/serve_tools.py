"""
GRPO 采样用的工具服务：训练进程通过 HTTP 调用检索工具和判分，索引只在这里加载一份。在仓库根目录下运行：

    CUDA_VISIBLE_DEVICES=5 python -m scholarrag.training.serve_tools   # 端口 8100

    POST /tool   {"sid", "uuid", "name", "args"} -> {"result"}：sid 是一条轨迹的编号，第一次出现时按题目建证据库
                 （锚点论文先编入，与 agent.user_message 一致，证据编号和提示里的对得上）
    POST /score  {"uuid", "answer"} -> {"score"}：AirQA 官方 evaluate_airqa（只用客观题，不调用判分模型）
"""
from collections import OrderedDict

import torch
import uvicorn
from fastapi import FastAPI

from scholarrag.agent.loop import run_tool, user_message
from scholarrag.retrieval.airqa import load_questions
from scholarrag.retrieval.index import AIRQA_DIR
from scholarrag.eval.judge import evaluate_airqa
from scholarrag.agent.tools import EvidenceStore

MAX_SESSIONS = 5000  # 只保留最近的轨迹，避免长时间训练时内存一直涨
# 和训练共用一张卡：重排遇到长文本时显存峰值高，PyTorch 缓存不归还，不设上限会越涨越多，把训练挤到 OOM
torch.cuda.set_per_process_memory_fraction(0.25)

questions = {q["uuid"]: q for q in load_questions(AIRQA_DIR)}
sessions = OrderedDict()
app = FastAPI()


@app.post("/tool")
def tool(req: dict):
    if req["sid"] not in sessions:
        store = EvidenceStore()
        user_message(store, questions[req["uuid"]])
        sessions[req["sid"]] = store
        if len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
    return {"result": run_tool(sessions[req["sid"]], req["name"], req["args"])}


@app.post("/score")
def score(req: dict):
    return {"score": evaluate_airqa(req["answer"], questions[req["uuid"]])}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8100)
