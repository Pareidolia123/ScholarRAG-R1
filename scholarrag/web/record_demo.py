"""
录制网页的回放数据 web/demo.json：通过正在运行的 scholarrag.web.app 跑几道例题，保存产出的事件。在仓库根目录下运行：

    python -m scholarrag.web.record_demo <模型（llm.PROVIDERS 里的名称）> <显示的模型名> <题目 uuid>...
"""
import json
import sys

import requests

URL = "http://localhost:8501/api"
provider, model, uuids = sys.argv[1], sys.argv[2], sys.argv[3:]

questions = {q["uuid"]: q for q in requests.get(f"{URL}/questions").json()}
runs = {}
for uuid in uuids:
    text = requests.post(f"{URL}/run", json={"uuid": uuid, "provider": provider}).content.decode()
    events = [json.loads(line) for line in text.splitlines()]
    runs[uuid] = {"model": model, "events": events}
    last = events[-1]
    print(uuid, {k: last.get(k) for k in ["score", "supported", "steps", "answer", "message"]})
with open("web/demo.json", "w") as f:
    json.dump({"questions": [questions[u] for u in uuids], "results": requests.get(f"{URL}/results").json(), "runs": runs},
              f, ensure_ascii=False)
