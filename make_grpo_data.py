"""
GRPO 训练数据：DeepSeek 采样里至少答对过一次的客观训练题（其余题老师模型也做不出，组内全 0 没有梯度）。在仓库根目录下运行：

    python make_grpo_data.py <输出 jsonl> <轨迹 jsonl>...

每行 {"messages": [system, user], "tools", "qid"}，开题消息与 agent.steps 相同（导入 agent 会加载索引）。
"""
import json
import sys

from agent import SYSTEM, TOOLS, user_message
from airqa_data import load_questions
from build_index import AIRQA_DIR
from tools import EvidenceStore

solved = {r["uuid"] for path in sys.argv[2:] for r in map(json.loads, open(path)) if r["score"] == 1}
with open(sys.argv[1], "w") as f:
    for q in load_questions(AIRQA_DIR):
        if q["uuid"] in solved:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(EvidenceStore(), q)}]
            f.write(json.dumps({"messages": messages, "tools": TOOLS, "qid": q["uuid"]}, ensure_ascii=False) + "\n")
print(len(solved), "questions")
