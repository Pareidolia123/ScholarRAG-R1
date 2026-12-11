"""
Agent 的三个工具和证据库。

    search_papers：论文级混合检索，前 10 篇，不重排（阶段 1：不重排时 R@10 最高，快 40 倍）；
                   每篇附作者、发表信息、页数和 PDF 链接（元数据类问题要用）
    search_chunks：在一篇论文内部检索章节块，前 3 块，用 bge-reranker-v2-m3 重排
    read_section：读一篇论文的整个章节（连同子章节），"列举全部"类问题和参考文献要用

工具返回的每条结果都编入本题的证据库，编号 E1、E2……；同一篇论文、同一个块或同一个章节再次出现时沿用原编号。
"""
import json
import os
import re
import threading

from airqa_data import clean_text, load_metadata, load_sections
from build_index import AIRQA_DIR, EMBEDDING_MODEL, INDEX_DIR
from hybrid_retriever import get_embedding, get_reranker, load_retriever

RERANKER = "BAAI/bge-reranker-v2-m3"
MAX_AUTHORS = 20       # 极少数论文有上百位作者，只列前 20 位
SECTION_WORDS = 3000   # read_section 一次最多返回的词数：99% 的章节、94% 的参考文献表不超过这个长度

embedding = get_embedding(EMBEDDING_MODEL)
papers = load_retriever(os.path.join(INDEX_DIR, "papers"), embedding)
chunks = load_retriever(os.path.join(INDEX_DIR, "chunks"), embedding, get_reranker(RERANKER))
paper_docs = {d.metadata["paper_id"]: d for d in papers.docs}
metadata = load_metadata(AIRQA_DIR)
with open(os.path.join(INDEX_DIR, "ligature_map.json")) as f:
    lig_map = json.load(f)
# 向量模型和重排模型的 tokenizer 不能被多个线程同时调用，检索串行执行（检索远快于 LLM 调用）
lock = threading.Lock()


class EvidenceStore:
    def __init__(self):
        self.items = {}  # 编号 -> 条目
        self.ids = {}    # 论文 ID、块正文或"论文 ID#章节名" -> 编号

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
        return f"[{e['id']}] paper_id={e['paper_id']} | {e['title']} | {e['conference']}\n{e['info']}\n{e['text']}"
    return f"[{e['id']}] paper_id={e['paper_id']} | {e['title']} | section: {e['section']}\n{e['text']}"


def format_results(items):
    return "\n\n".join(format_item(e) for e in items) if items else "No results."


def paper_info(m):
    authors = ", ".join(m["authors"][:MAX_AUTHORS])
    if len(m["authors"]) > MAX_AUTHORS:
        authors += f", ... ({len(m['authors'])} authors)"
    venue = m["volume"] or f"{m['conference_full']} {m['year']}"  # volume 例如 "ICLR 2024 spotlight"，arXiv 论文为空
    return f"Authors: {authors}\nVenue: {venue} | Pages: {m['num_pages']} | PDF: {m['pdf_url']}"


def add_paper(store, paper_id):
    """把一篇论文（标题、元数据、摘要等）编入证据库；锚点论文在开题时也用它加入"""
    d = paper_docs[paper_id]
    return store.add(paper_id, {
        "type": "paper", "paper_id": paper_id, "title": d.metadata["title"], "conference": d.metadata["conference"],
        "info": paper_info(metadata[paper_id]), "text": body(d)})


def search_papers(store, query, conference=None):
    with lock:
        results = papers.search(query, k=10, where={"conference": [conference]} if conference else None)
    return format_results([add_paper(store, d.metadata["paper_id"]) for d, _ in results])


def search_chunks(store, query, paper_id):
    with lock:
        results = chunks.search(query, k=3, where={"paper_id": [paper_id]})
    return format_results([store.add(d.page_content, {
        "type": "chunk", "paper_id": d.metadata["paper_id"], "title": d.metadata["title"],
        "section": d.metadata["section"], "text": body(d)}) for d, _ in results])


def section_number(title):
    """章节编号，例如 "2.1 Datasets" -> "2.1"，"B Details" -> "B"；没有编号返回 None"""
    m = re.match(r"([A-Z]|\d+)(\.\d+)*\s", title)
    return m.group().strip() if m else None


def read_section(store, paper_id, section):
    if paper_id not in paper_docs:  # 模型可能写错 paper_id
        return "Unknown paper_id."
    sections = [(clean_text(s["title"], lig_map), clean_text(s["text"], lig_map)) for s in load_sections(AIRQA_DIR, paper_id)]
    # 参考文献用解析好的条目列表，逐条编号，方便计数
    with open(os.path.join(AIRQA_DIR, "processed_data", f"{paper_id}.json")) as f:
        refs = json.load(f)["references"]
    sections = [s for s in sections if s[0].lower() != "references"]
    sections.append(("References", "\n".join(f"[{i}] {clean_text(r['reference_text'], lig_map)}" for i, r in enumerate(refs, 1))))

    titles = [t.lower() for t, _ in sections]
    query = section.strip().lower()
    match = [i for i, t in enumerate(titles) if t == query] + [i for i, t in enumerate(titles) if query in t]
    if not match:
        return "No such section. Sections of this paper: " + " | ".join(t for t, _ in sections)
    # 目录是扁平的："2 Related Work" 的正文常为空，内容在其后的 "2.1"、"2.2" 里，一并返回
    start = match[0]
    num = section_number(sections[start][0])
    end = start + 1
    while num and end < len(sections) and (section_number(sections[end][0]) or "").startswith(num + "."):
        end += 1
    words = "\n\n".join(f"{t}\n{x}".strip() for t, x in sections[start:end]).split(" ")
    text = " ".join(words[:SECTION_WORDS])
    if len(words) > SECTION_WORDS:
        text += f" ... [truncated: {len(words) - SECTION_WORDS} more words not shown]"
    title = sections[start][0]
    return format_results([store.add(f"{paper_id}#{title}", {
        "type": "section", "paper_id": paper_id, "title": paper_docs[paper_id].metadata["title"],
        "section": title, "text": text})])
