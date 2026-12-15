"""
检索层测试。在仓库根目录下运行：

    python -m scholarrag.retrieval.test_retrieval                          # 用 scholarrag/retrieval/index.py 建好的真实索引（bge）
    python -m scholarrag.retrieval.test_retrieval --reranker BAAI/bge-reranker-v2-m3
    python -m scholarrag.retrieval.test_retrieval --offline                # 没有 GPU 和模型时的流程自检

两项测试：
1. 论文级：AirQA 的 retrieval 类题目给出论文描述、要求找出是哪篇论文，
   统计正确论文出现在前 k 个结果里的比例（Recall@k），比较 BM25 / 稠密 / 混合。
2. 章节块：single 类纯文本题，在题目指定的论文里检索，
   统计标准答案字符串出现在前 5 个块里的比例，粗略反映"该读的段落找没找到"。

--offline 用 LSA（TF-IDF + SVD）代替向量模型，只用来验证代码流程，
数值远低于 bge，不能作为实验结果。
"""
import argparse
import os
import time

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from scholarrag.retrieval.airqa import load_questions
from scholarrag.retrieval.index import AIRQA_DIR, EMBEDDING_MODEL, INDEX_DIR, build
from scholarrag.retrieval.hybrid import get_embedding, get_reranker, load_retriever

MODES = ["bm25", "dense", "hybrid"]


class LSAEmbedding:
    """离线自检用的替身向量模型。第一次 embed_documents 时在论文摘要上拟合，之后不再改变"""

    def __init__(self, dim=256):
        self.dim, self.model = dim, None

    def embed_documents(self, texts):
        if self.model is None:
            self.model = make_pipeline(TfidfVectorizer(stop_words="english", sublinear_tf=True),
                                       TruncatedSVD(self.dim, random_state=0), Normalizer())
            self.model.fit(texts)
        return self.model.transform(texts)

    def embed_query(self, text):
        return self.model.transform([text])[0]


def test_papers(retriever, questions, ks=(1, 5, 10)):
    qs = [q for q in questions if "retrieval" in q["tags"]]
    print(f"\n[论文级] retrieval 类题目 {len(qs)} 道，在题目给定的会议范围内检索")
    for mode in MODES:
        hits, start = {k: 0 for k in ks}, time.time()
        for q in qs:
            results = retriever.search(q["question"], k=max(ks), where={"conference": q["conference"]}, mode=mode)
            ids = [d.metadata["paper_id"] for d, _ in results]
            for k in ks:
                hits[k] += any(i in q["reference_pdf"] for i in ids[:k])
        recall = "  ".join(f"R@{k}={hits[k] / len(qs):.3f}" for k in ks)
        print(f"  {mode:7s} {recall}   ({(time.time() - start) / len(qs) * 1000:.0f} ms/题)")


def gold_strings(q):
    """客观题的标准答案（字符串或字符串列表）；主观题没有 gold 字段，返回空列表"""
    gold = q["evaluator"]["eval_kwargs"].get("gold", [])
    return [str(g) for g in gold] if isinstance(gold, list) else [str(gold)]


def test_chunks(retriever, questions, k=5):
    indexed = {d.metadata["paper_id"] for d in retriever.docs}
    qs = [q for q in questions if "single" in q["tags"] and "text" in q["tags"]
          and gold_strings(q) and set(q["anchor_pdf"]) <= indexed]
    print(f"\n[章节块] single 类纯文本客观题 {len(qs)} 道（论文已在章节块索引中），在指定论文内检索 top-{k}")
    for mode in MODES:
        found = 0
        for q in qs:
            results = retriever.search(q["question"], k=k, where={"paper_id": q["anchor_pdf"]}, mode=mode)
            text = " ".join(d.page_content for d, _ in results).lower()
            found += all(g.lower() in text for g in gold_strings(q))
        print(f"  {mode:7s} 答案出现率={found / len(qs):.3f}")
    # 打印一道题的检索结果，人工看一眼
    q = qs[0]
    print(f"\n示例：{q['question']}\n标准答案：{gold_strings(q)}")
    for d, s in retriever.search(q["question"], k=3, where={"paper_id": q["anchor_pdf"]}):
        print(f"  [{s:.4f}] {d.metadata['section']} | {d.page_content.splitlines()[1][:160]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--airqa_dir", default=AIRQA_DIR)
    parser.add_argument("--index_dir", default=INDEX_DIR)
    parser.add_argument("--embedding_model", default=EMBEDDING_MODEL)
    parser.add_argument("--reranker", default=None, help="例如 BAAI/bge-reranker-v2-m3；不填则不重排")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    if args.offline:
        # 每次重建离线索引，保证 LSA 模型和索引向量一致（连字修复表有缓存，重建很快）
        embedding = LSAEmbedding()
        args.index_dir += "_offline"
        build(args.airqa_dir, args.index_dir, embedding, chunk_papers=300)
    else:
        embedding = get_embedding(args.embedding_model)

    reranker = get_reranker(args.reranker) if args.reranker else None
    questions = load_questions(args.airqa_dir)
    test_papers(load_retriever(os.path.join(args.index_dir, "papers"), embedding, reranker), questions)
    test_chunks(load_retriever(os.path.join(args.index_dir, "chunks"), embedding, reranker), questions)
