"""
混合检索器：BM25 + 稠密向量 + RRF 融合 + （可选）交叉编码器重排，支持按元数据过滤。

    检索流程：
        query ──► BM25 取 top-N ──┐
              └─► 稠密向量 top-N ─┴─► RRF 融合 ──► 重排（可选）──► top-k

    向量直接用 numpy 矩阵存储：40 万块 × 768 维的暴力内积检索只要零点几秒，
    而且按会议、按论文过滤时只需对下标取子集，比 FAISS 的过滤写法更直观。
"""
import json
from collections import defaultdict

import numpy as np
from langchain_core.documents import Document
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    """
    BM25 关键词打分：
        score(q, d) = Σ_{t∈q} idf(t) · tf·(k1+1) / (tf + k1·(1 - b + b·|d|/avgdl))
    建库时把每个 (文档, 词) 的权重预先算好，存成稀疏矩阵；
    查询时只需把查询词对应的那几列相加，就得到所有文档的分数。
    """

    def __init__(self, texts, k1=1.5, b=0.75):
        # 小写 + 只保留字母数字 + 去掉英文停用词
        self.vectorizer = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z0-9]+\b")
        tf = self.vectorizer.fit_transform(texts).tocsr().astype(np.float32)  # (文档数, 词表大小) 的词频
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])  # 每个词出现在多少篇文档里
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))

        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))  # 每个非零元素所在的文档
        length_norm = k1 * (1 - b + b * doc_len[rows] / doc_len.mean())
        tf.data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + length_norm)
        self.weights = tf.tocsc()  # 按列存储，取"某个词的所有文档权重"更快
        self.analyzer = self.vectorizer.build_analyzer()

    def scores(self, query):
        vocab = self.vectorizer.vocabulary_
        ids = [vocab[w] for w in self.analyzer(query) if w in vocab]
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()


class HybridRetriever:
    def __init__(self, docs, vectors, embedding, reranker=None, rrf_k=60):
        """
        docs:      LangChain Document 列表，metadata 里要有 conference 和 paper_id
        vectors:   与 docs 一一对应的归一化向量，shape = (文档数, 维度)
        embedding: 用来编码查询，需要有 embed_query 方法（与建库时同一个模型）
        reranker:  交叉编码器（如 bge-reranker），需要有 predict 方法；None 表示不重排
        """
        self.docs = docs
        self.vectors = vectors
        self.embedding = embedding
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25 = BM25([d.page_content for d in docs])
        # 元数据倒排表：metadata 键 -> 取值 -> 文档下标，用于按会议、按论文过滤
        self.by_meta = defaultdict(lambda: defaultdict(list))
        for i, d in enumerate(docs):
            for key in ("conference", "paper_id"):
                self.by_meta[key][d.metadata[key]].append(i)

    def allowed(self, where):
        """
        where 是过滤条件，例如 {"conference": ["iclr2024"]} 或 {"paper_id": [id1, id2]}；
        多个键之间取交集。返回允许检索的文档下标；where 为空时返回 None，表示全库。
        """
        if not where:
            return None
        allowed = None
        for key, values in where.items():
            ids = {i for v in values for i in self.by_meta[key].get(v, [])}
            allowed = ids if allowed is None else allowed & ids
        return np.array(sorted(allowed), dtype=int)

    def search(self, query, k=5, n_candidates=30, where=None, mode="hybrid"):
        """
        mode: "bm25" / "dense" / "hybrid"，方便做消融实验
        返回 [(Document, 分数), ...]，按相关度从高到低
        """
        pool = self.allowed(where)

        def top_n(scores):
            if pool is not None:  # 只在允许的文档里排序
                return pool[np.argsort(-scores[pool])[:n_candidates]]
            return np.argsort(-scores)[:n_candidates]

        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(top_n(self.bm25.scores(query)))
        if mode in ("dense", "hybrid"):
            q = np.asarray(self.embedding.embed_query(query), dtype=np.float32)
            rankings.append(top_n(self.vectors @ q))

        # RRF 融合：每一路贡献 1/(rrf_k + 名次)。只看名次、不看原始分数，
        # 因为 BM25 分数和余弦相似度不在同一个尺度上，无法直接相加
        fused = defaultdict(float)
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                fused[i] += 1.0 / (self.rrf_k + rank)
        candidates = sorted(fused, key=fused.get, reverse=True)[:n_candidates]

        if self.reranker is None:
            return [(self.docs[i], fused[i]) for i in candidates[:k]]

        # 重排：交叉编码器把 (query, 文档) 拼在一起读，比前两路更准，但只对少量候选使用
        scores = self.reranker.predict([(query, self.docs[i].page_content) for i in candidates])
        order = np.argsort(-np.asarray(scores))[:k]
        return [(self.docs[candidates[j]], float(scores[j])) for j in order]


def save_index(docs, vectors, prefix):
    """保存为 prefix.jsonl（文档）+ prefix.npy（向量）"""
    with open(prefix + ".jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps({"text": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")
    np.save(prefix + ".npy", np.asarray(vectors, dtype=np.float32))


def load_retriever(prefix, embedding, reranker=None):
    with open(prefix + ".jsonl") as f:
        docs = [Document(page_content=r["text"], metadata=r["metadata"]) for r in map(json.loads, f)]
    return HybridRetriever(docs, np.load(prefix + ".npy"), embedding, reranker)


def get_embedding(model_name):
    """bge 向量模型。HuggingFaceBgeEmbeddings 会自动给查询加 bge 要求的检索指令前缀"""
    from langchain_community.embeddings import HuggingFaceBgeEmbeddings
    return HuggingFaceBgeEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        show_progress=True,
    )


def get_reranker(model_name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)
