"""
Agent 的五个工具和证据库。

    search_papers：论文级混合检索，前 10 篇，不重排（不重排时 R@10 最高，且快 40 倍）；
                   每篇附作者、发表信息、页数和 PDF 链接（元数据类问题要用）
    search_fulltext：在所有论文的正文章节块里检索、按论文聚合，前 10 篇各附最相关的一段；
                   题目用正文细节描述论文、search_papers（只看标题摘要）找不到时用
    search_chunks：在一篇论文内部检索章节块，前 3 块，用 bge-reranker-v2-m3 重排
    read_section：读一篇论文的整个章节（连同子章节），"列举全部"类问题要用；另有三个特殊章节：
                   References（编号的参考文献，能对应到语料论文的附 paper_id）、
                   First page (PDF)（PDF 首页原文，含作者单位、邮箱）、Hyperlinks (PDF)（PDF 里的全部超链接）
    find_in_paper：在一篇论文的 PDF 原文（含脚注）和超链接里按关键词精确查找，返回包含它的句子；
                   URL、邮箱、数字、专有名词这类语义检索不擅长的内容用它

工具返回的每条结果都编入本题的证据库，编号 E1、E2……；同一条结果再次出现时沿用原编号。
"""
import json
import os
import re
import threading

from scholarrag.retrieval.airqa import clean_text, load_metadata, load_sections
from scholarrag.retrieval.index import AIRQA_DIR, EMBEDDING_MODEL, INDEX_DIR
from scholarrag.retrieval.hybrid import get_embedding, get_reranker, load_retriever
from scholarrag.retrieval.pdf import pdf_text
from scholarrag.retrieval.refs import RefLinker

RERANKER = "BAAI/bge-reranker-v2-m3"
MAX_AUTHORS = 20       # 极少数论文有上百位作者，只列前 20 位
SECTION_WORDS = 3000   # read_section 一次最多返回的词数：99% 的章节、94% 的参考文献表不超过这个长度
MAX_MATCHES = 15       # find_in_paper 最多返回的句子数
PDF_SECTIONS = ["References", "First page (PDF)", "Hyperlinks (PDF)"]  # read_section 的特殊章节，用到时再取内容

embedding = get_embedding(EMBEDDING_MODEL)
papers = load_retriever(os.path.join(INDEX_DIR, "papers"), embedding)
chunks = load_retriever(os.path.join(INDEX_DIR, "chunks"), embedding, get_reranker(RERANKER))
paper_docs = {d.metadata["paper_id"]: d for d in papers.docs}
metadata = load_metadata(AIRQA_DIR)
with open(os.path.join(INDEX_DIR, "ligature_map.json")) as f:
    lig_map = json.load(f)
ref_linker = RefLinker({paper_id: d.metadata["title"] for paper_id, d in paper_docs.items()})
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


def add_chunk(store, d):
    return store.add(d.page_content, {"type": "chunk", "paper_id": d.metadata["paper_id"], "title": d.metadata["title"],
                                      "section": d.metadata["section"], "text": body(d)})


def search_chunks(store, query, paper_id):
    with lock:
        results = chunks.search(query, k=3, where={"paper_id": [paper_id]})
    return format_results([add_chunk(store, d) for d, _ in results])


def search_fulltext(store, query, conference=None):
    """在全部章节块里检索并重排，每篇论文只保留最相关的一块，取前 10 篇"""
    with lock:
        results = chunks.search(query, k=60, n_candidates=100, where={"conference": [conference]} if conference else None)
    best = {}
    for d, _ in results:
        best.setdefault(d.metadata["paper_id"], d)
    return format_results([add_chunk(store, d) for d in list(best.values())[:10]])


def section_number(title):
    """章节编号，例如 "2.1 Datasets" -> "2.1"，"B Details" -> "B"；没有编号返回 None"""
    m = re.match(r"([A-Z]|\d+)(\.\d+)*\s", title)
    return m.group().strip() if m else None


def read_section(store, paper_id, section):
    if paper_id not in paper_docs:  # 模型可能写错 paper_id
        return "Unknown paper_id."
    sections = [(clean_text(s["title"], lig_map), clean_text(s["text"], lig_map)) for s in load_sections(AIRQA_DIR, paper_id)]
    sections = [s for s in sections if s[0].lower() != "references"] + [(t, None) for t in PDF_SECTIONS]

    titles = [t.lower() for t, _ in sections]
    query = section.strip().lower()
    match = [i for i, t in enumerate(titles) if t == query] + [i for i, t in enumerate(titles) if query in t]
    if not match:
        return "No such section. Sections of this paper: " + " | ".join(t for t, _ in sections)
    # 目录是扁平的："2 Related Work" 的正文常为空，内容在其后的 "2.1"、"2.2" 里，一并返回
    start = match[0]
    if sections[start][1] is None:
        sections[start] = (sections[start][0], special_section(paper_id, sections[start][0]))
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


def special_section(paper_id, title):
    if title == "References":  # 用解析好的条目列表，逐条编号方便计数；能对应到语料论文的附上 paper_id
        with open(os.path.join(AIRQA_DIR, "processed_data", f"{paper_id}.json")) as f:
            refs = [r["reference_text"] for r in json.load(f)["references"]]
        return "\n".join(f"[{i}] {clean_text(r, lig_map)}" + (f" -> paper_id={p}" if (p := ref_linker.link(r)) else "")
                         for i, r in enumerate(refs, 1))
    pdf = pdf_text(paper_id, metadata[paper_id]["pdf_path"])
    if pdf is None:
        return "The PDF is not available."
    if title == "First page (PDF)":
        return re.sub(r"-\n(?=[a-z])", "", pdf["pages"][0])
    return "\n".join(f"page {page}: {uri}" for page, uri in pdf["links"]) or "No hyperlinks."


def sentences(text):
    """PDF 原文按行断开：先接回行尾被连字符拆开的词、把换行变成空格，再按句末标点切句"""
    text = re.sub(r"-\n(?=[a-z])", "", text).replace("\n", " ")
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text) if s.strip()]


def find_in_paper(store, paper_id, keyword):
    """优先查 PDF 原文（含脚注、首页作者信息）和超链接；PDF 不可用时查 MinerU 解析的章节"""
    if paper_id not in paper_docs:
        return "Unknown paper_id."
    pdf = pdf_text(paper_id, metadata[paper_id]["pdf_path"])
    if pdf:
        units = [(f"PDF page {i}", sentences(page)) for i, page in enumerate(pdf["pages"], 1)]
        units.append(("PDF hyperlinks", [f"{uri} (page {page})" for page, uri in pdf["links"]]))
    else:
        units = [(clean_text(s["title"], lig_map), sentences(clean_text(s["text"], lig_map))) for s in load_sections(AIRQA_DIR, paper_id)]
    kw = keyword.strip().lower()
    hits = []
    for label, sents in units:
        for sent in sents:
            pos = sent.lower().find(kw)
            if pos >= 0:  # 长句（表格、参考文献常没有句号）只取关键词前后各 250 个字符
                hits.append((label, sent if len(sent) <= 600 else "..." + sent[max(0, pos - 250):pos + 250] + "..."))
    if not hits:
        return f'No sentence contains "{keyword}".'
    title = paper_docs[paper_id].metadata["title"]
    items = [store.add(f"{paper_id}#{label}#{sent}", {"type": "match", "paper_id": paper_id, "title": title,
                                                       "section": label, "text": sent}) for label, sent in hits[:MAX_MATCHES]]
    shown = f", showing the first {MAX_MATCHES}" if len(hits) > MAX_MATCHES else ""
    return f'{len(hits)} sentences contain "{keyword}"{shown}.\n\n' + format_results(items)
