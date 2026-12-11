"""
Agent 的两个检索工具和证据库。

    search_papers：论文级混合检索，前 10 篇，不重排（阶段 1：不重排时 R@10 最高，快 40 倍）
    search_chunks：在一篇论文内部检索章节块，前 3 块，用 bge-reranker-v2-m3 重排

两个工具返回的每条结果都编入本题的证据库，编号 E1、E2……；同一篇论文或同一个块再次出现时沿用原编号。
"""
import os
import threading

from build_index import EMBEDDING_MODEL, INDEX_DIR
from hybrid_retriever import get_embedding, get_reranker, load_retriever

RERANKER = "BAAI/bge-reranker-v2-m3"

embedding = get_embedding(EMBEDDING_MODEL)
papers = load_retriever(os.path.join(INDEX_DIR, "papers"), embedding)
chunks = load_retriever(os.path.join(INDEX_DIR, "chunks"), embedding, get_reranker(RERANKER))
paper_meta = {d.metadata["paper_id"]: d.metadata for d in papers.docs}
# 向量模型和重排模型的 tokenizer 不能被多个线程同时调用，检索串行执行（检索远快于 LLM 调用）
lock = threading.Lock()


class EvidenceStore:
    def __init__(self):
        self.items = {}  # 编号 -> 条目
        self.ids = {}    # 论文 ID 或块正文 -> 编号

    def add(self, key, item):
        if key not in self.ids:
            self.ids[key] = f"E{len(self.items) + 1}"
            self.items[self.ids[key]] = {"id": self.ids[key], **item}
        return self.items[self.ids[key]]


def body(doc):
    """去掉第一行：论文级文档的第一行是标题，章节块的第一行是块头"""
    return doc.page_content.split("\n", 1)[1]


def format_item(e):
    if e["type"] == "paper":
        return f"[{e['id']}] paper_id={e['paper_id']} | {e['title']} | {e['conference']}\n{e['text']}"
    return f"[{e['id']}] paper_id={e['paper_id']} | {e['title']} | section: {e['section']}\n{e['text']}"


def format_results(items):
    return "\n\n".join(format_item(e) for e in items) if items else "No results."


def search_papers(store, query, conference=None):
    with lock:
        results = papers.search(query, k=10, where={"conference": [conference]} if conference else None)
    return format_results([store.add(d.metadata["paper_id"], {
        "type": "paper", "paper_id": d.metadata["paper_id"], "title": d.metadata["title"],
        "conference": d.metadata["conference"], "text": body(d)}) for d, _ in results])


def search_chunks(store, query, paper_id):
    with lock:
        results = chunks.search(query, k=3, where={"paper_id": [paper_id]})
    return format_results([store.add(d.page_content, {
        "type": "chunk", "paper_id": d.metadata["paper_id"], "title": d.metadata["title"],
        "section": d.metadata["section"], "text": body(d)}) for d, _ in results])
