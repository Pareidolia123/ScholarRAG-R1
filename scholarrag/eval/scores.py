"""
在没有参与训练的 419 道客观题上比较各模型：288 道 retrieval 题有一半用于训练，只算留出的 144 道（切分见 scholarrag/training/grpo_data.py），其余题型全算。

    python -m scholarrag.eval.scores results/*_objective_scores.jsonl

输出 markdown 表：各题型准确率和合计。每行是一道题：uuid、type、score。
"""
import json
import sys

TYPES = ["single", "multiple", "retrieval", "comprehensive"]
held_out = set(json.load(open("results/retrieval_split.json"))["eval"])

print("| 模型 | " + " | ".join(TYPES) + " | 合计 |")
print("| --- " * 6 + "|")
for path in sys.argv[1:]:
    rows = [r for r in map(json.loads, open(path)) if r["type"] != "retrieval" or r["uuid"] in held_out]
    counts = [sum(r["type"] == t for r in rows) for t in TYPES]
    acc = [round(sum(r["score"] for r in rows if r["type"] == t) / n, 3) for t, n in zip(TYPES, counts)]
    total = sum(a * n for a, n in zip(acc, counts)) / len(rows)
    print(f"| {path.split('/')[-1].removesuffix('_objective_scores.jsonl')} | " + " | ".join(f"{a:.3f}" for a in acc) + f" | {total:.3f} |")
