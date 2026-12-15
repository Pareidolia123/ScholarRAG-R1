// ScholarRAG-R1 检索过程演示：选题 → 调用 /api/run → 按行读取 agent 事件，实时画出每一步
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = n => Number(n).toLocaleString("zh-CN");
const html = s => { const t = document.createElement("template"); t.innerHTML = s.trim(); return t.content.firstElementChild; };

const ICON = {
  search_papers: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>',
  search_fulltext: '<svg viewBox="0 0 24 24"><path d="M3 5h11M3 10h7M3 15h6M3 20h9"/><circle cx="17" cy="15" r="4"/><path d="M20 18l2 2"/></svg>',
  search_chunks: '<svg viewBox="0 0 24 24"><path d="M6 3h9l4 4v14H6z"/><path d="M14 3v5h5M9 13h7M9 17h5"/></svg>',
  find_in_paper: '<svg viewBox="0 0 24 24"><path d="M4 7V4h16v3M9 20h6M12 4v16"/></svg>',
  read_section: '<svg viewBox="0 0 24 24"><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 19V5M8 7h7M8 11h7"/></svg>',
  answer: '<svg viewBox="0 0 24 24"><path d="M5 12l5 5L20 7"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  info: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>',
  bulb: '<svg viewBox="0 0 24 24"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M7 4l13 8-13 8z" fill="currentColor"/></svg>',
  flag: '<svg viewBox="0 0 24 24"><path d="M5 21V4M5 4h12l-2 4 2 4H5"/></svg>',
  open: '<svg viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h10"/></svg>',
};
const TYPES = {
  single: { label: "单篇", desc: "单篇论文：只问锚点论文内部的细节" },
  multiple: { label: "跨论文", desc: "跨论文：比较多篇论文，或从锚点论文出发找到它引用的论文再回答" },
  retrieval: { label: "找论文", desc: "找论文：在给定会议里按描述找到那篇论文，答案是标题" },
  comprehensive: { label: "综合", desc: "综合：先按描述找到论文，再回答论文里的细节" },
};
const TOOLS = {
  search_papers: "检索论文", search_fulltext: "全文找论文", search_chunks: "检索段落",
  read_section: "阅读章节", find_in_paper: "关键词查找", answer: "提交答案",
};
const MODELS = { qwen_base: "Qwen2.5-7B 原始", qwen_sft_grpo: "Qwen2.5-7B SFT + GRPO", deepseek: "DeepSeek" };
const KINDS = { paper: "论文", chunk: "段落", section: "章节", match: "匹配句" };

const state = {
  questions: [], providers: {}, runs: null, current: null,  // runs：回放模式下录好的运行过程，uuid -> {model, events} controller: null,
  filter: { type: "", kind: "", last: "", text: "" },
  seen: new Set(), titles: {}, outstanding: 0, pendingTimer: null,
};

// ---------- 初始化与设置 ----------
async function init() {
  document.querySelectorAll("[data-icon]").forEach(el => el.insertAdjacentHTML("afterbegin", ICON[el.dataset.icon]));
  const resp = await fetch("api/questions");
  let questions, results;
  if (resp.ok) {
    questions = await resp.json();
    results = await fetch("api/results").then(r => r.json());
    state.providers = (await fetch("api/providers").then(r => r.json())).providers;
    loadSettings();
  } else {  // 没有后端（静态托管）：回放录好的例子
    ({ questions, results, runs: state.runs } = await fetch("demo.json").then(r => r.json()));
    document.body.classList.add("replay");
  }
  state.questions = questions;
  renderResults(results);
  bindFilters();
  renderList();
  const uuid = location.hash.slice(1);
  if (questions.some(q => q.uuid === uuid)) select(uuid);
}

function loadSettings() {
  const saved = JSON.parse(localStorage.getItem("scholarrag-settings") || "{}");
  $("#provider").value = saved.provider || "deepseek";
  $("#base-url").value = saved.base_url || "";
  $("#model").value = saved.model || "";
  for (const id of ["#provider", "#base-url", "#model"]) $(id).addEventListener("change", saveSettings);
  $("#provider").addEventListener("change", updateKeyHint);
  updateKeyHint();
}

function saveSettings() {  // API key 不保存，只留在当前页面
  localStorage.setItem("scholarrag-settings", JSON.stringify(
    { provider: $("#provider").value, base_url: $("#base-url").value, model: $("#model").value }));
}

function updateKeyHint() {
  const p = $("#provider").value, custom = p === "custom";
  document.body.classList.toggle("custom", custom);
  $("#api-key").placeholder = custom ? "必填" : state.providers[p].has_key ? "留空则用服务器已配置的 key" : "请填写 API key";
}

// ---------- 首页的准确率对比 ----------
function renderResults({ counts, accuracy }) {
  const groups = [...Object.keys(TYPES), "all"];
  const label = g => g === "all" ? "合计" : TYPES[g].label;
  const pct = x => (x * 100).toFixed(1);
  $("#results").innerHTML = `
    <h2>训练前后对比</h2>
    <p class="muted small">没参与训练的 ${counts.all} 道客观题上的准确率（%），AirQA 官方判分，最多 8 步。DeepSeek 是训练轨迹的来源，作为参照。</p>
    <div class="legend-row">${Object.entries(MODELS).map(([m, name]) => `<span><i class="m-${m}"></i>${name}</span>`).join("")}</div>
    <div class="chart">${groups.map(g => `
      <div class="group"><div class="bars">${Object.keys(MODELS).map(m => `
        <div class="bar-slot" data-tip="${MODELS[m]} · ${label(g)}：${pct(accuracy[m][g])}%">
          ${g === "all" ? `<b>${pct(accuracy[m][g])}</b>` : ""}<div class="bar m-${m}" style="height:${accuracy[m][g] * 100}%"></div></div>`).join("")}</div>
        <div class="group-label">${label(g)}<span class="muted"> ${counts[g]} 道</span></div></div>`).join("")}</div>
    <details class="table-view"><summary>查看数据表</summary><table>
      <tr><th>模型</th>${groups.map(g => `<th>${label(g)}</th>`).join("")}</tr>
      ${Object.keys(MODELS).map(m => `<tr><td>${MODELS[m]}</td>${groups.map(g => `<td>${pct(accuracy[m][g])}</td>`).join("")}</tr>`).join("")}
    </table></details>`;
}

// ---------- 题目列表 ----------
function bindFilters() {
  document.querySelectorAll(".chips").forEach(group => group.addEventListener("click", e => {
    const btn = e.target.closest("button");
    if (!btn) return;
    group.querySelectorAll("button").forEach(b => b.classList.toggle("on", b === btn));
    state.filter[group.dataset.filter] = btn.dataset.value;
    renderList();
  }));
  $("#search").addEventListener("input", e => { state.filter.text = e.target.value; renderList(); });
  $("#q-list").addEventListener("click", e => {
    const item = e.target.closest(".q-item");
    if (item) select(item.dataset.uuid);
  });
}

function matchScore(s, want) {
  if (!("qwen_sft_grpo" in s)) return false;
  const right = s.qwen_sft_grpo >= 1;
  return want === "wrong" ? !right : right && (want === "right" || s.qwen_base < 1);
}

function filtered() {
  const f = state.filter, text = f.text.trim().toLowerCase();
  return state.questions.filter(q =>
    (!f.type || q.type === f.type) &&
    (!f.kind || (f.kind === "subjective") === q.subjective) &&
    (!f.last || matchScore(q.scores, f.last)) &&
    (!text || q.question.toLowerCase().includes(text) || q.anchors.some(a => a.title.toLowerCase().includes(text))));
}

const typeBadge = t => `<span class="type type-${t}" title="${TYPES[t].desc}">${t} · ${TYPES[t].label}</span>`;
const scoreBadge = (name, s) => `<span class="last ${s >= 1 ? "ok" : "bad"}" title="全量评测时的结果">${name} ${s >= 1 ? "✓" : "✗"}</span>`;
const scoreBadges = q => Object.keys(MODELS).filter(m => m in q.scores).map(m => scoreBadge(MODELS[m], q.scores[m])).join("")
  + (q.trained ? '<span class="tag">这道题参与了训练</span>' : "");
const tags = q => typeBadge(q.type) + `<span class="tag">${q.subjective ? "主观" : "客观"}</span>`
  + (q.metadata ? '<span class="tag">元数据</span>' : "");

function renderList() {
  const list = filtered();
  $("#q-count").textContent = `${list.length} / ${state.questions.length} 道`;
  $("#q-list").innerHTML = list.map(q => `
    <div class="q-item ${state.current?.uuid === q.uuid ? "active" : ""}" data-uuid="${q.uuid}">
      <div class="q-tags">${tags(q)}${"qwen_sft_grpo" in q.scores ? scoreBadge("训练后", q.scores.qwen_sft_grpo) : ""}</div>
      <div class="q-title">${esc(q.question)}</div>
    </div>`).join("") || '<div class="muted pad">没有符合条件的题目</div>';
}

// 标准答案：把各种判分函数的参数整理成可读文本
function goldText(ev) {
  const k = ev.eval_kwargs;
  if (k.eval_kwargs_list) return k.eval_kwargs_list.map((sub, i) => `(${i + 1}) ` + goldText({ eval_kwargs: sub })).join("\n");
  if ("gold" in k) return typeof k.gold === "string" ? k.gold : JSON.stringify(k.gold);
  if (k.reference_answer) return k.reference_answer;
  if (k.scoring_points) return k.scoring_points.map(s => "• " + s).join("\n");
  if (k.candidate_reference_answers) return k.candidate_reference_answers.map(s => "• " + s).join("\n");
  if (k.formulas) return k.formulas.join("\n");
  return JSON.stringify(k);
}

// ---------- 题目详情 ----------
function select(uuid) {
  if (state.controller) stop();
  state.current = state.questions.find(q => q.uuid === uuid);
  history.replaceState(null, "", "#" + uuid);
  renderList();
  renderDetail();
  resetRun();
}

function renderDetail() {
  const q = state.current;
  $("#intro").classList.add("hidden");
  const d = $("#q-detail");
  d.classList.remove("hidden");
  const anchors = q.anchors.length
    ? q.anchors.map(a => `<div class="anchor">${esc(a.title)} <span class="muted small">${esc(a.conference)}</span></div>`).join("")
    : '<span class="muted">无，需要 agent 自己检索论文</span>';
  d.innerHTML = `
    <div class="q-tags">${tags(q)}</div>
    <h1 class="q-text">${esc(q.question)}</h1>
    <div class="muted small">${TYPES[q.type].desc}</div>
    <dl class="q-meta">
      <dt>答案格式</dt><dd>${esc(q.answer_format)}</dd>
      <dt>锚点论文</dt><dd>${anchors}</dd>
      <dt>检索范围</dt><dd>${q.conference.length ? esc(q.conference.join(", ")) : "全部会议"}</dd>
      <dt>评测结果</dt><dd class="q-tags">${scoreBadges(q)}</dd>
    </dl>
    <details class="gold">
      <summary>标准答案 <span class="small">（判分函数 ${esc(q.evaluator.eval_func)}）</span></summary>
      <pre>${esc(goldText(q.evaluator))}</pre>
    </details>
    <div class="actions">
      <button id="run" class="btn primary">${ICON.play}${state.runs ? "播放" : "运行"}</button>
      <button id="stop" class="btn hidden">停止</button>
      <span id="status" class="status"></span>
    </div>`;
  $("#run").onclick = start;
  $("#stop").onclick = stop;
}

// ---------- 运行 ----------
function resetRun() {
  clearPending();
  $("#timeline").innerHTML = "";
  $("#ev-list").innerHTML = "";
  state.seen = new Set();
  state.titles = {};
  updateEvCount();
}

function setRunning(on, text) {
  $("#run").disabled = on;
  const verb = state.runs ? "播放" : "运行";
  $("#run").innerHTML = on ? `<span class="spinner"></span>${verb}中` : `${ICON.play}重新${verb}`;
  $("#stop").classList.toggle("hidden", !on);
  $("#status").textContent = text;
}

async function replay() {  // 按固定节奏播放录好的事件；耗时等统计是录制时的真实数字
  const { model, events } = state.runs[state.current.uuid];
  const controller = state.controller = new AbortController();
  setRunning(true, `录制的模型：${model}`);
  for (const e of events) {
    await new Promise(r => setTimeout(r, e.event === "start" ? 300 : 1100));
    if (controller.signal.aborted) return;
    handle(e);
  }
  state.controller = null;
  clearPending();
  setRunning(false, "播放完毕");
}

async function start() {
  resetRun();
  if (state.runs) return replay();
  const provider = $("#provider").value;
  const payload = {
    uuid: state.current.uuid, provider, api_key: $("#api-key").value.trim(),
    base_url: $("#base-url").value.trim(), model: $("#model").value.trim(),
  };
  const model = provider === "custom" ? payload.model : state.providers[provider].model;
  state.controller = new AbortController();
  setRunning(true, `模型 ${model}`);
  setPending("加载题目");
  try {
    const resp = await fetch("api/run", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), signal: state.controller.signal,
    });
    if (!resp.ok) throw new Error(`${resp.status} ${await resp.text()}`);
    const reader = resp.body.getReader(), decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + 1);
        if (line.trim()) handle(JSON.parse(line));
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") showError(String(err.message || err));
  }
  if (state.controller) {
    state.controller = null;
    clearPending();
    setRunning(false, $("#status").textContent);
  }
}

function stop() {
  state.controller.abort();
  state.controller = null;
  clearPending();
  setRunning(false, "已停止");
}

function handle(e) {
  ({ start: onStart, model: onModel, tool: onTool, done: onDone, error: ev => showError(ev.message) })[e.event](e);
}

// ---------- 时间线 ----------
function append(node) {
  $("#timeline").appendChild(node);
  const center = $(".center");
  center.scrollTop = center.scrollHeight;
}

function setPending(text) {
  clearPending();
  const t0 = Date.now();
  const node = html(`<div class="step pending">
      <div class="rail"><div class="num"><span class="spinner"></span></div></div>
      <div class="pending-text"><span class="dots">${esc(text)}</span> <span class="elapsed small"></span></div>
    </div>`);
  state.pendingTimer = setInterval(() => { node.querySelector(".elapsed").textContent = `${Math.round((Date.now() - t0) / 1000)} 秒`; }, 1000);
  append(node);
}

function clearPending() {
  clearInterval(state.pendingTimer);
  $("#timeline .pending")?.remove();
}

function showError(message) {
  clearPending();
  append(html(`<div class="card error">${ICON.x}<div>出错了：${esc(message)}</div></div>`));
  $("#status").textContent = "出错";
}

function onStart(e) {
  clearPending();
  const body = e.evidence.length
    ? `<div class="muted small">锚点论文（题目里的"this paper"）连同元数据已编入证据库：</div>
       <div class="results-plain"></div>`
    : '<div class="muted">这道题没有锚点论文，agent 需要先检索到相关论文。</div>';
  const node = html(`<div class="step open-step">
      <div class="rail"><div class="num">${ICON.open}</div></div>
      <div class="card step-card"><div class="step-head">开题</div>${body}</div>
    </div>`);
  const box = node.querySelector(".results-plain");
  for (const item of e.evidence) box.appendChild(evCard(item, addEvidence(item)));
  append(node);
  setPending("模型思考中");
}

function onModel(e) {
  clearPending();
  const first = e.calls[0]?.name;
  const node = html(`<div class="step ${first ? "tool-" + first : ""}">
      <div class="rail"><div class="num">${e.step}</div></div>
      <div class="card step-card"></div>
    </div>`);
  const card = node.querySelector(".step-card");
  card.innerHTML = `
    <div class="step-head">第 ${e.step} 步${e.last ? '<span class="tag warn">最后一步：只允许作答</span>' : ""}
      <span class="spacer"></span><span class="muted small">输入 ${fmt(e.usage.prompt)} · 输出 ${fmt(e.usage.completion)} token</span></div>
    ${e.thinking ? `<details class="thinking"><summary>${ICON.bulb}思考过程 <span class="small">${fmt(e.thinking.length)} 字</span></summary>
      <div class="pre">${esc(e.thinking)}</div></details>` : ""}
    ${e.content ? `<div class="say">${esc(e.content)}</div>` : ""}
    ${e.calls.length ? "" : '<div class="nudge">模型这一步没有调用工具，系统提示它继续检索或作答。</div>'}`;
  for (const c of e.calls) card.appendChild(callCard(c));
  append(node);
  state.outstanding = e.calls.filter(c => c.name !== "answer").length;
  if (e.calls.some(c => c.name === "answer") || e.last) setPending("引用校验与判分中");
  else if (!state.outstanding) setPending("模型思考中");
}

function callCard(c) {
  const a = c.args;
  const node = html(`<div class="call tool-${c.name}" data-call="${esc(c.id)}"></div>`);
  const pill = `<span class="tool-pill">${ICON[c.name] || ""}${TOOLS[c.name] || esc(c.name)}</span>`;
  if (c.name === "answer") {
    node.innerHTML = `<div class="call-head">${pill}</div>
      <div class="answer-inline"><code>${esc(a.answer)}</code></div>
      <div class="cite-row"><span class="label">引用</span>${(a.evidence || []).map(chip).join("") || '<span class="muted small">无</span>'}</div>`;
    return node;
  }
  const where = c.name === "search_papers" || c.name === "search_fulltext"
    ? (a.conference ? `范围：${esc(a.conference)}` : "范围：全部会议")
    : `论文：${esc(state.titles[a.paper_id] || a.paper_id)}`;
  node.innerHTML = `
    <div class="call-head">${pill}
      ${a.query ? `<span class="query">“${esc(a.query)}”</span>` : ""}
      ${a.section ? `<span class="query">章节“${esc(a.section)}”</span>` : ""}
      ${a.keyword ? `<span class="query">关键词“${esc(a.keyword)}”</span>` : ""}
      <span class="target muted">${where}</span></div>
    <div class="judge">
      <div><span class="label">子问题</span><p>${esc(a.sub_question || "—")}</p></div>
      <div><span class="label">已知 / 还缺</span><p>${esc(a.missing || "—")}</p></div>
    </div>
    <div class="results"><div class="loading"><span class="spinner"></span>检索中…</div></div>`;
  return node;
}

function onTool(e) {
  const box = [...document.querySelectorAll(`[data-call="${CSS.escape(e.id)}"] .results`)].pop();  // 调用 id 可能跨步重复，取最新的
  if (e.evidence.length) {
    const fresh = e.evidence.map(item => addEvidence(item));
    const n = fresh.filter(Boolean).length;
    box.innerHTML = `<div class="res-head muted small">返回 ${e.evidence.length} 条：新增 ${n} 条，${e.evidence.length - n} 条已在证据库中</div>`;
    e.evidence.forEach((item, i) => box.appendChild(evCard(item, fresh[i])));
  } else {
    box.innerHTML = `<div class="tool-text">${esc(e.text)}</div>`;
  }
  state.outstanding -= 1;
  if (state.outstanding <= 0) setPending("模型思考中");
}

function onDone(e) {
  clearPending();
  for (const id of e.evidence) {
    const item = document.querySelector(`#ev-list [data-ev="${CSS.escape(id)}"]`);
    if (item) {
      item.classList.add("cited");
      item.querySelector(".ev-top").insertAdjacentHTML("beforeend", '<span class="cited-tag">被引用</span>');
    }
  }
  const q = state.current;
  const score = e.score === null
    ? `<div class="verdict neutral">${ICON.info}主观题：页面不自动判分<p>正式评测由 LLM 对照参考答案判分，可以对照下方的参考答案。</p></div>`
    : e.score >= 1
      ? `<div class="verdict ok">${ICON.answer}官方判分：正确<p>AirQA 判分函数 ${esc(q.evaluator.eval_func)}</p></div>`
      : `<div class="verdict bad">${ICON.x}官方判分：错误<p>AirQA 判分函数 ${esc(q.evaluator.eval_func)}，得分 ${e.score}</p></div>`;
  append(html(`<div class="step final">
      <div class="rail"><div class="num">${ICON.flag}</div></div>
      <div class="card final-card">
        <div class="step-head">最终答案</div>
        <div class="answer-box">${e.answer ? esc(e.answer) : '<span class="muted">（未作答）</span>'}</div>
        <div class="cite-row"><span class="label">引用证据</span>${e.evidence.map(chip).join("") || '<span class="muted small">无</span>'}</div>
        <div class="verdicts">
          <div class="verdict ${e.supported ? "ok" : "bad"}">${e.supported ? ICON.answer : ICON.x}引用校验：${e.supported ? "证据支撑答案" : "证据不足以支撑答案"}
            <p>${esc(e.support_reason)}</p></div>
          ${score}
        </div>
        <div class="gold-inline"><span class="label">标准答案</span><pre>${esc(goldText(q.evaluator))}</pre></div>
        <div class="stats">
          <div><b>${e.steps}</b><span>步</span></div>
          <div><b>${e.tool_calls}</b><span>次工具调用</span></div>
          <div><b>${fmt(e.usage.prompt + e.usage.completion)}</b><span>token</span></div>
          <div><b>${e.seconds}</b><span>秒</span></div>
        </div>
      </div>
    </div>`));
  $("#status").textContent = "完成";
}

// ---------- 证据 ----------
const chip = id => `<button class="chip-ev" data-goto="${esc(id)}" title="在证据库中查看">${esc(id)}</button>`;

function evCard(e, isNew) {
  const meta = e.type === "paper" ? e.conference : `§ ${e.section}`;
  const node = html(`<div class="ev ev-${e.type}" data-ev="${esc(e.id)}">
      <div class="ev-top"><span class="eid">${esc(e.id)}</span><span class="kind">${KINDS[e.type]}</span>
        ${isNew === undefined ? "" : isNew ? '<span class="new">新</span>' : '<span class="old">已有</span>'}
        <span class="ev-title" title="${esc(e.title)}">${esc(e.title)}</span></div>
      <div class="ev-meta muted">${esc(meta)}</div>
      ${e.info ? `<div class="ev-info">${esc(e.info)}</div>` : ""}
      <div class="ev-text">${esc(e.text)}</div>
    </div>`);
  node.addEventListener("click", ev => { if (!ev.target.closest(".chip-ev")) node.classList.toggle("open"); });
  return node;
}

function addEvidence(item) {  // 第一次出现时加入右侧证据库，返回是否为新证据
  state.titles[item.paper_id] = item.title;
  if (state.seen.has(item.id)) return false;
  state.seen.add(item.id);
  $("#ev-list").appendChild(evCard(item));
  updateEvCount();
  return true;
}

function updateEvCount() {
  $("#ev-count").textContent = state.seen.size ? `${state.seen.size} 条` : "";
}

document.addEventListener("click", e => {
  const btn = e.target.closest("[data-goto]");
  if (!btn) return;
  const item = document.querySelector(`#ev-list [data-ev="${CSS.escape(btn.dataset.goto)}"]`);
  if (!item) return;
  item.classList.add("open");
  item.scrollIntoView({ block: "center", behavior: "smooth" });
  item.classList.remove("flash");
  void item.offsetWidth;
  item.classList.add("flash");
});

init();
