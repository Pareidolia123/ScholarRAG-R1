"""agent 的提示词和工具定义。单独成文件、不导入 tools，训练侧（SFT 数据转换、GRPO）用它们时不会加载检索索引"""

MAX_STEPS = 8  # 最后一步提示模型作答，只提供 answer 工具并按名字强制调用
FORCE_ANSWER = {"type": "function", "function": {"name": "answer"}}

SYSTEM = """You answer questions about AI research papers (ACL, ICLR, NeurIPS, ...) by searching a corpus of about 14,000 papers with tools.

Rules:
1. Decompose the question into sub-questions and solve them one at a time, calling exactly one tool per step. In every search or read call, fill `sub_question` (what this step resolves) and `missing` (what the evidence already tells you, and what is still missing).
2. "This paper" in the question refers to the anchor paper given in the user message: read it with search_chunks, read_section or find_in_paper using its paper_id. To find any other paper, use search_papers, then read it. If the anchor paper only mentions another work (a method, dataset, tool or cited paper) and the question needs details of that work, find that work's own paper with search_papers and read it.
3. Pick the tool that fits. search_chunks returns a few passages relevant to a query. read_section reads a whole section, e.g. to list every item of a kind or to see a full table of results described in text; it also has three special sections: "References" (the numbered reference list; cited papers that are in the corpus come with their paper_id, so you can read them directly), "First page (PDF)" (the PDF's first page with authors, affiliations, emails and first-page footnotes) and "Hyperlinks (PDF)". find_in_paper returns every sentence of the PDF, including footnotes and hyperlinks, that contains an exact keyword: use it for URLs ("github", "http"), emails ("@"), numbers and names that passage search misses. Authors, venue, page count and PDF link of a paper are shown with it in search_papers results and for the anchor paper.
4. search_papers only matches titles, abstracts and keywords. If a paper is described by details of its content (method, experiments, datasets, numbers) and search_papers does not find a paper matching every detail, use search_fulltext, which searches the full text of all papers.
5. When looking for a paper from a description, the paper must match every detail of the description. If no candidate clearly matches, search again with different wording before answering. The answer must be a corpus paper, i.e. one listed with a paper_id in search results: a title only mentioned inside a passage or a reference entry without paper_id is a cited work, not a candidate; look it up with search_papers first.
6. Every search result is saved as evidence with an id such as E3. Answer only from the evidence. If the evidence is insufficient, keep searching; if a search only returns evidence you already have, change your strategy instead of rephrasing the same query.
7. The `answer` field is graded verbatim and must strictly follow the answer format, with no explanation. Write a string answer without surrounding quotes; write lists and dicts as Python literals. When the answer is a paper title, copy the title exactly as shown in the search results.
8. In `evidence`, list only the ids that actually support the answer.
9. You have at most 8 steps; at the last step you must call answer."""

NUDGE = "Call a tool: keep searching, or call answer if the evidence is sufficient."
LAST_STEP = "This is the last step: call answer now with the best answer the evidence supports."

CHECK = """Decide whether the cited evidence supports the answer to the question.

Question: {question}
Answer: {answer}

Cited evidence:
{evidence}

The answer is supported only if every part of it can be derived from the cited evidence.
Reply with a JSON object: {{"supported": true or false, "reason": "one sentence"}}"""


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


STEP_ARGS = {
    "sub_question": {"type": "string", "description": "The sub-question this step resolves."},
    "missing": {"type": "string", "description": "What the evidence so far already tells you, and what is still missing."},
}
QUERY = {"query": {"type": "string", "description": "The search query."}}
SEARCH_PAPERS = tool("search_papers", "Search papers by title, abstract and keywords. Returns the top 10 papers with their metadata.", {
    **STEP_ARGS, **QUERY,
    "conference": {"type": "string", "description": "Restrict the search to one conference, e.g. acl2023. Omit to search all papers."},
}, ["sub_question", "missing", "query"])
SEARCH_FULLTEXT = tool("search_fulltext", "Search the full text of all papers. Returns the 10 papers with the best-matching "
                       "passages, one passage each.", {
    **STEP_ARGS, **QUERY,
    "conference": {"type": "string", "description": "Restrict the search to one conference, e.g. acl2023. Omit to search all papers."},
}, ["sub_question", "missing", "query"])
SEARCH_CHUNKS = tool("search_chunks", "Search passages inside one paper. Returns the top 3 passages.", {
    **STEP_ARGS, **QUERY,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to search in."},
}, ["sub_question", "missing", "query", "paper_id"])
READ_SECTION = tool("read_section", "Read a whole section of one paper, including its subsections (at most 3,000 words). "
                    "If no section matches, returns the paper's section titles.", {
    **STEP_ARGS,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to read."},
    "section": {"type": "string", "description": 'Section title or part of it, e.g. "Experiments", "4.2" or "References".'},
}, ["sub_question", "missing", "paper_id", "section"])
FIND_IN_PAPER = tool("find_in_paper", "Find every sentence in one paper's PDF (including footnotes and hyperlinks) that "
                     "contains a keyword, case-insensitive. Returns up to 15 sentences.", {
    **STEP_ARGS,
    "paper_id": {"type": "string", "description": "The paper_id of the paper to search in."},
    "keyword": {"type": "string", "description": 'A word or short phrase, e.g. "github", "@", "Table 3" or "CIFAR-10".'},
}, ["sub_question", "missing", "paper_id", "keyword"])
ANSWER = tool("answer", "Submit the final answer.", {
    "answer": {"type": "string", "description": "The final answer, strictly in the required answer format, without explanation."},
    "evidence": {"type": "array", "items": {"type": "string"}, "description": 'Ids of the evidence supporting the answer, e.g. ["E2", "E5"].'},
}, ["answer", "evidence"])


TOOLS = [SEARCH_PAPERS, SEARCH_FULLTEXT, SEARCH_CHUNKS, READ_SECTION, FIND_IN_PAPER, ANSWER]
