"""
从 PDF 补充 MinerU 解析丢掉的内容：首页（作者单位、邮箱常在标题块或首页脚注里）、各页原文（含脚注）和超链接。

PDF 按需从 AirQA 的 HuggingFace 仓库下载（papers/<会议>/<uuid>.pdf），用 PyMuPDF 抽取每页文字和链接，
存到 data/pdf_text/<uuid>.json，PDF 本身不保留。预先下载评测题目涉及的论文（在仓库根目录下运行）：

    python -m scholarrag.retrieval.pdf
"""
import json
import os
import tempfile
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import pymupdf
from huggingface_hub import hf_hub_download

CACHE_DIR = "data/pdf_text"


def pdf_text(paper_id, pdf_path):
    """返回 {"pages": [每页文字], "links": [[页码, 链接], ...]}；下载失败返回 None（不缓存，下次重试）"""
    path = os.path.join(CACHE_DIR, paper_id + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            pdf = hf_hub_download("OpenDFM/AirQA", pdf_path.removeprefix("data/"), repo_type="dataset", local_dir=tmp)
            doc = pymupdf.open(pdf)
        except Exception:  # 网络、限流或 PDF 损坏：退回只用 MinerU 的解析结果
            return None
        data = {"pages": [unicodedata.normalize("NFKC", page.get_text()) for page in doc],  # NFKC 把 ﬁ 等连字拆开
                "links": [[i + 1, link["uri"]] for i, page in enumerate(doc) for link in page.get_links() if link.get("uri")]}
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp_path = f"{path}.{threading.get_ident()}.tmp"  # 多个线程可能同时下载同一篇，先写临时文件再原子替换
    with open(tmp_path, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_path, path)
    return data


if __name__ == "__main__":
    from scholarrag.retrieval.airqa import load_metadata, load_questions
    from scholarrag.retrieval.index import AIRQA_DIR

    metadata = load_metadata(AIRQA_DIR)
    ids = sorted({p for q in load_questions(AIRQA_DIR) if not set(q["tags"]) & {"table", "image", "formula"}
                  for p in q["anchor_pdf"] + q["reference_pdf"]})
    with ThreadPoolExecutor(4) as pool:
        ok = list(pool.map(lambda p: pdf_text(p, metadata[p]["pdf_path"]) is not None, ids))
    print(f"{len(ids)} 篇论文，成功 {sum(ok)} 篇，失败 {len(ids) - sum(ok)} 篇")
