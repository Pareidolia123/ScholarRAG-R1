"""
把参考文献条目链接到语料里的论文：条目里出现了某篇语料论文的完整标题（都转成小写、只保留字母数字后比较），
就认为引用的是它。agent 读参考文献时可以直接拿到被引论文的 paper_id，跨论文题少一次"按标题找论文"。
"""
import re
from collections import defaultdict


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


class RefLinker:
    def __init__(self, titles):
        """titles: {paper_id: 标题}。按标题前 3 个词建索引；不足 3 个词的标题太容易误配，不收录"""
        self.by_head = defaultdict(list)
        for paper_id, title in titles.items():
            words = norm(title).split()
            if len(words) >= 3:
                self.by_head[" ".join(words[:3])].append((" ".join(words), paper_id))

    def link(self, reference):
        """返回条目引用的语料论文 paper_id；有多个标题匹配时取最长的，没有返回 None"""
        words = norm(reference).split()
        text = f" {' '.join(words)} "
        found = [(title, paper_id) for i in range(len(words) - 2)
                 for title, paper_id in self.by_head.get(" ".join(words[i:i + 3]), []) if f" {title} " in text]
        return max(found, key=lambda x: len(x[0]))[1] if found else None
