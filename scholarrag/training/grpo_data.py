"""
GRPO 训练数据，两部分。在仓库根目录下运行：

    python -m scholarrag.training.grpo_data <输出 jsonl> <轨迹 jsonl>...

1. DeepSeek 采样里至少答对过一次的客观训练题（其余题老师模型也做不出，组内全 0 没有梯度）。
2. 评测集 288 道 retrieval 题的一半（种子 0 抽 144 道）：训练题里没有 retrieval 题型。
   另一半留作评测，切分写到 results/retrieval_split.json，scholarrag/training/sft_data.py 和 scholarrag/eval/scores.py 也用它。
   retrieval 题按标题模糊匹配判分，不调用大模型。

每行 {"messages": [system, user], "tools", "qid"}，开题消息与 agent.steps 相同（导入 agent 会加载索引）。
"""
import json
import random
import sys

from scholarrag.agent.loop import SYSTEM, TOOLS, user_message
from scholarrag.retrieval.airqa import load_questions
from scholarrag.retrieval.index import AIRQA_DIR
from scholarrag.eval.run import sample
from scholarrag.agent.tools import EvidenceStore

SPLIT = "results/retrieval_split.json"

questions = load_questions(AIRQA_DIR)
retrieval = [q["uuid"] for q in sample(questions, [0, 0, 288, 0], "objective", False)]
train_half = set(random.Random(0).sample(retrieval, len(retrieval) // 2))
with open(SPLIT, "w") as f:
    json.dump({"train": sorted(train_half), "eval": sorted(set(retrieval) - train_half)}, f, indent=1)

solved = {r["uuid"] for path in sys.argv[2:] for r in map(json.loads, open(path)) if r["score"] == 1}
with open(sys.argv[1], "w") as f:
    for q in questions:
        if q["uuid"] in solved | train_half:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(EvidenceStore(), q)}]
            f.write(json.dumps({"messages": messages, "tools": TOOLS, "qid": q["uuid"]}, ensure_ascii=False) + "\n")
print(len(solved), "solved training questions +", len(train_half), "retrieval questions")
