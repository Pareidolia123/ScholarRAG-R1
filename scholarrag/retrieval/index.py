"""
为 AirQA 建两层索引，只需运行一次。在仓库根目录下运行：

    python -m scholarrag.retrieval.index                     # 全量，约 1.4 万篇论文、100 万块，建议在 GPU 服务器上跑
    python -m scholarrag.retrieval.index --chunk_papers 100  # 章节块只取题目涉及的前 100 篇论文，本机调试用

输出（INDEX_DIR 下）：
    ligature_map.json        连字修复表（frst -> first 等）
    papers.jsonl / .npy      论文级文档及向量（始终是全部论文，检索题需要完整的搜索范围）
    chunks.jsonl / .npy      章节块文档及向量
"""
import argparse
import json
import os

from tqdm import tqdm

from scholarrag.retrieval.airqa import (build_ligature_map, chunk_documents, load_metadata, load_questions,
                                        load_sections, paper_document)
from scholarrag.retrieval.hybrid import get_embedding, save_index

AIRQA_DIR = "data/AirQA/data"
INDEX_DIR = "data/airqa_index"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"  # 也可以填本地路径，例如用 modelscope 下载的模型目录


def get_ligature_map(airqa_dir, index_dir, paper_ids):
    """连字修复表需要统计全部论文的词频，较慢，所以缓存到文件"""
    path = os.path.join(index_dir, "ligature_map.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    texts = (sec.get("text") for pid in tqdm(paper_ids, desc="统计词频") for sec in load_sections(airqa_dir, pid))
    lig_map = build_ligature_map(texts)
    with open(path, "w") as f:
        json.dump(lig_map, f, ensure_ascii=False, indent=0)
    return lig_map


def build(airqa_dir, index_dir, embedding, chunk_papers=0):
    os.makedirs(index_dir, exist_ok=True)
    metadata = load_metadata(airqa_dir)
    all_ids = sorted(metadata)
    lig_map = get_ligature_map(airqa_dir, index_dir, all_ids)
    print(f"论文 {len(all_ids)} 篇，连字修复表 {len(lig_map)} 个词")

    # 1. 论文级索引：所有论文
    papers = [paper_document(metadata[pid], lig_map) for pid in all_ids]
    save_index(papers, embedding.embed_documents([d.page_content for d in papers]),
               os.path.join(index_dir, "papers"))

    # 2. 章节块索引：全部论文，或调试时只取题目涉及的前 chunk_papers 篇
    chunk_ids = all_ids
    if chunk_papers > 0:
        questions = load_questions(airqa_dir)
        chunk_ids = sorted({p for q in questions for p in q["anchor_pdf"] + q["reference_pdf"]})[:chunk_papers]
    chunks = []
    for pid in tqdm(chunk_ids, desc="切块"):
        chunks.extend(chunk_documents(metadata[pid], load_sections(airqa_dir, pid), lig_map))
    print(f"章节块 {len(chunks)} 个，来自 {len(chunk_ids)} 篇论文")
    save_index(chunks, embedding.embed_documents([d.page_content for d in chunks]),
               os.path.join(index_dir, "chunks"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--airqa_dir", default=AIRQA_DIR)
    parser.add_argument("--index_dir", default=INDEX_DIR)
    parser.add_argument("--embedding_model", default=EMBEDDING_MODEL)
    parser.add_argument("--chunk_papers", type=int, default=0, help="0 表示全部论文")
    args = parser.parse_args()
    build(args.airqa_dir, args.index_dir, get_embedding(args.embedding_model), args.chunk_papers)
