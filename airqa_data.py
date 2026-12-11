"""
AirQA 数据加载与清洗。

AirQA (ICLR 2026) 的目录结构（见 data/AirQA/documents/data_format.md）：
    data/metadata/<uuid>.json        每篇论文的标题、摘要、TLDR、会议、年份、作者
    data/processed_data/<uuid>.json  MinerU 解析好的正文，TOC 里每一项是一个章节
    data/test_data.jsonl             1,246 道题

这里把论文整理成两种 LangChain Document：
    论文级：标题 + 摘要 + TLDR + 关键词，一篇一条，用来"找论文"
    章节块：按章节切块，块前加"标题 | 会议 | 章节"块头，用来"读论文"
"""
import json
import os
import re
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# PDF 里的 fi / fl / ff 连字被 MinerU 解析成了单个 f，后一个字母丢失：
# first -> frst，influence -> infuence，different -> diferent
LIGATURE_LETTERS = ["i", "l", "f", "fi", "fl"]  # 后两个对应 ffi / ffl 三字母连字（efcient -> efficient）


def load_metadata(airqa_dir):
    """返回 {paper_id: metadata}"""
    meta_dir = os.path.join(airqa_dir, "metadata")
    metadata = {}
    for name in os.listdir(meta_dir):
        if name.endswith(".json"):
            with open(os.path.join(meta_dir, name)) as f:
                m = json.load(f)
            metadata[m["uuid"]] = m
    return metadata


def load_sections(airqa_dir, paper_id):
    """返回一篇论文的章节列表，每项含 title / text / page_numbers"""
    with open(os.path.join(airqa_dir, "processed_data", f"{paper_id}.json")) as f:
        return json.load(f)["TOC"]


def load_questions(airqa_dir):
    with open(os.path.join(airqa_dir, "test_data.jsonl")) as f:
        return [json.loads(line) for line in f]


def conference_key(meta):
    """和题目里 conference 字段的写法一致，例如 iclr2024"""
    return f"{meta['conference'].lower()}{meta['year']}"


def build_ligature_map(texts, min_count=20, ratio=3):
    """
    用语料自身的词频修复丢失的连字字母。
    做法：在词里每个 f 后面补上 i / l / f / fi / fl 得到候选词，如果候选词在语料里的出现次数
    至少是原词的 ratio 倍（且不少于 min_count 次），就认为原词是解析错误，记入修复表。
    正确写法在语料里占多数（例如 first 出现的次数约是 frst 的 7 倍），所以这样判断是可靠的。
    """
    counts = Counter(w for text in texts for w in re.findall(r"[a-z]+", text.lower()))
    lig_map = {}
    for word, c in counts.items():
        candidates = [word[:i + 1] + ch + word[i + 1:]
                      for i, letter in enumerate(word) if letter == "f" for ch in LIGATURE_LETTERS]
        best = max(candidates, key=lambda w: counts.get(w, 0), default=word)  # 不含 f 的词取到自身，不会入表
        if counts.get(best, 0) >= max(min_count, ratio * c):
            lig_map[word] = best
    return lig_map


def clean_text(text, lig_map):
    """去掉 LaTeX 命令和符号（$\\mathrm{Li^{1}}$ -> Li 1），再修复丢失的连字"""
    text = re.sub(r"\\[a-zA-Z]+", " ", text)  # \mathrm \textbf 等命令
    text = re.sub(r"[$^_{}]", " ", text)

    def fix(m):
        word = m.group()
        fixed = lig_map.get(word.lower())
        if fixed is None:
            return word
        return fixed.capitalize() if word[0].isupper() else fixed

    text = re.sub(r"[A-Za-z]+", fix, text)
    return re.sub(r"[ \t]+", " ", text).strip()


def paper_document(meta, lig_map):
    """论文级文档：标题 + 摘要 + TLDR + 关键词"""
    text = "\n".join([
        meta["title"],
        meta["abstract"],
        "TLDR: " + meta["tldr"],
        "Keywords: " + ", ".join(meta["tags"]),
    ])
    return Document(
        page_content=clean_text(text, lig_map),
        metadata={
            "paper_id": meta["uuid"],
            "title": meta["title"],
            "conference": conference_key(meta),
            "authors": meta["authors"],
        },
    )


# 按词数切块：不依赖任何分词器，换向量模型时不用改
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20,
    length_function=lambda t: len(t.split()),
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_documents(meta, sections, lig_map):
    """章节块：每个章节单独切块，块前加块头，让 BM25 和 LLM 都知道这段话出自哪篇论文的哪一节"""
    docs = []
    for sec in sections:
        body = clean_text(sec["text"], lig_map)
        if not body:
            continue
        section = clean_text(sec["title"], lig_map)
        header = f"{meta['title']} | {conference_key(meta)} | {section}\n"
        for piece in splitter.split_text(body):
            docs.append(Document(
                page_content=header + piece,
                metadata={
                    "paper_id": meta["uuid"],
                    "title": meta["title"],
                    "conference": conference_key(meta),
                    "section": section,
                    "pages": sec["page_numbers"],
                },
            ))
    return docs
