"""
网页演示：选一道 AirQA 题目、填写模型接口，实时展示 agent 每一步的检索、判断和作答过程。在仓库根目录下运行：

    CUDA_VISIBLE_DEVICES=0 python -m scholarrag.web.app --port 8501

启动时加载检索索引（约 2.5 分钟），之后在浏览器打开 http://localhost:8501（VS Code 远程连接会自动转发端口）。
页面在 web/ 目录；接口：
    GET  /api/questions  733 道 text / metadata 题目，附标准答案和各模型全量评测的得分
    GET  /api/results    各模型在没参与训练的客观题上的准确率
    GET  /api/providers  预设的模型，以及服务器是否已配置对应的 key
    POST /api/run        运行一道题，按行返回 agent.steps 产出的事件（NDJSON）

没有后端时（python -m http.server -d web），页面回放 web/demo.json 里录好的运行过程，由 scholarrag/web/record_demo.py 生成。
"""
import argparse
import json
import os
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from scholarrag.agent.loop import MAX_STEPS, steps
from scholarrag.retrieval.airqa import load_questions
from scholarrag.retrieval.index import AIRQA_DIR
from scholarrag.agent.llm import LLM, PROVIDERS, from_provider
from scholarrag.eval.run import TYPES
from scholarrag.agent.tools import paper_docs

sys.path.insert(0, "data/AirQA")  # 官方评测代码 data/AirQA/evaluation
from evaluation.evaluator import evaluate_airqa  # noqa: E402

# 各模型全量评测的每题得分：题目详情里标出对错，首页画准确率对比
EVALS = {
    "qwen_base": ["results/qwen_base_objective_scores.jsonl"],
    "qwen_sft_grpo": ["results/qwen_sft_grpo_objective_scores.jsonl", "results/qwen_sft_grpo_subjective_scores.jsonl"],
    "deepseek": ["results/deepseek_objective_scores.jsonl", "results/deepseek_subjective_scores.jsonl"],
}

questions = {q["uuid"]: q for q in load_questions(AIRQA_DIR) if not set(q["tags"]) & {"table", "image", "formula"}}
scores = {model: {r["uuid"]: r["score"] for path in paths for r in map(json.loads, open(path))}
          for model, paths in EVALS.items()}
with open("results/retrieval_split.json") as f:
    trained = set(json.load(f)["train"])  # 参与训练的一半 retrieval 题，不计入准确率对比
app = FastAPI()


def brief(q):
    return {
        "uuid": q["uuid"], "question": q["question"], "answer_format": q["answer_format"],
        "type": next(t for t in TYPES if t in q["tags"]), "subjective": "subjective" in q["tags"],
        "metadata": "metadata" in q["tags"], "conference": q["conference"], "evaluator": q["evaluator"],
        "anchors": [{"paper_id": p, "title": paper_docs[p].metadata["title"], "conference": paper_docs[p].metadata["conference"]}
                    for p in q["anchor_pdf"]],
        "scores": {model: s[q["uuid"]] for model, s in scores.items() if q["uuid"] in s}, "trained": q["uuid"] in trained,
    }


@app.get("/api/questions")
def list_questions():
    return [brief(q) for q in questions.values()]


@app.get("/api/results")
def list_results():
    held_out = [q for q in questions.values() if "objective" in q["tags"] and q["uuid"] not in trained]
    groups = {t: [q["uuid"] for q in held_out if t in q["tags"]] for t in TYPES}
    groups["all"] = [q["uuid"] for q in held_out]
    counts = {g: len(ids) for g, ids in groups.items()}
    accuracy = {}
    for model, s in scores.items():
        acc = {t: sum(s[u] for u in groups[t]) / counts[t] for t in TYPES}
        acc["all"] = sum(round(acc[t], 3) * counts[t] for t in TYPES) / counts["all"]
        accuracy[model] = acc
    return {"counts": counts, "accuracy": accuracy}


@app.get("/api/providers")
def list_providers():
    return {"max_steps": MAX_STEPS, "providers": {
        name: {"base_url": base_url, "model": model, "has_key": bool(os.environ.get(key_env))}
        for name, (base_url, model, key_env, _) in PROVIDERS.items()}}


class RunRequest(BaseModel):
    uuid: str
    provider: str      # PROVIDERS 里的名称，或 custom（自定义 OpenAI 兼容接口）
    api_key: str = ""  # 预设模型留空时用服务器环境变量里的 key
    base_url: str = ""
    model: str = ""


@app.post("/api/run")
def run(req: RunRequest):
    q = questions[req.uuid]

    def events():
        try:
            llm = (LLM(req.base_url, req.model, req.api_key, {}) if req.provider == "custom"
                   else from_provider(req.provider, req.api_key or None))
            for e in steps(q, llm.chat):
                if e["event"] == "done":  # 完整轨迹太长，只发结果；客观题当场用官方判分函数打分
                    r = e["record"]
                    e = {"event": "done", **{k: r[k] for k in ["answer", "evidence", "supported", "support_reason",
                                                                "tool_calls", "steps", "usage", "seconds"]},
                         "score": None if "subjective" in q["tags"] else evaluate_airqa(r["answer"], q)}
                yield json.dumps(e, ensure_ascii=False) + "\n"
        except Exception as err:  # key、接口地址或模型名填错时，把错误显示在页面上
            yield json.dumps({"event": "error", "message": f"{type(err).__name__}: {err}"}, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory="web", html=True))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
