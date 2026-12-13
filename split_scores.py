"""
阶段 4 加入 retrieval 题训练后的对比口径：retrieval 只算留出的 144 道（切分见 make_grpo_data.py），其余题型照旧。

    python split_scores.py results/agent/stage3_full563_v3b_scores.jsonl results/agent/stage4_*_obj563_scores.jsonl

输出 markdown 表：各题型准确率，"客观 419" 是 single + multiple + 留出的 retrieval + comprehensive。
"""
import json
import sys

TYPES = ["single", "multiple", "retrieval", "comprehensive"]
held_out = set(json.load(open("results/agent/stage4_retrieval_split.json"))["eval"])

print("| 结果 | " + " | ".join(TYPES) + " | 客观 419 |")
print("| --- " * 6 + "|")
for path in sys.argv[1:]:
    rows = [r for r in map(json.loads, open(path)) if r["type"] != "retrieval" or r["uuid"] in held_out]
    acc = [sum(r["score"] for r in rows if r["type"] == t) / sum(r["type"] == t for r in rows) for t in TYPES]
    total = sum(r["score"] for r in rows) / len(rows)
    print(f"| {path.split('/')[-1].removesuffix('_scores.jsonl')} | " + " | ".join(f"{a:.3f}" for a in acc) + f" | {total:.3f} |")
