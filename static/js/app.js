// AgentWriter AI front end - consumes the SSE stream from POST /api/run.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const STEPS = ["understand", "research", "plan", "write", "visuals"];
const STAGE_TO_STEP = { router: "understand", research: "research", orchestrator: "plan", workers: "write", reducer: "visuals" };
const EMPTY_ACTIVITY = '<div class="empty"><div class="eico">⌁</div><b>No active run</b><p>Agent steps and completed actions will appear here.</p></div>';
const EMPTY_PLAN = '<div class="empty"><div class="eico">☷</div><b>Waiting for a plan</b><p>Planned sections will appear here before the agent writes them.</p></div>';

let running = false, ctrl = null, runId = null, finished = false;
let tasksTotal = 0, tasksDone = 0, markdown = "";

// ---------- UI helpers ----------
function setStatus(text, cls = "") { const el = $("status"); el.textContent = text; el.className = "status " + cls; }
function setProgress(p) {
  p = Math.max(0, Math.min(100, Math.round(p)));
  $("ring").style.setProperty("--p", p); $("pct").textContent = p + "%";
}
function setStep(step, allDone = false) {
  const idx = STEPS.indexOf(step);
  document.querySelectorAll("#flow li").forEach((li) => {
    const i = STEPS.indexOf(li.dataset.step);
    li.className = allDone || i < idx ? "done" : i === idx ? "active" : "";
  });
}

// One timeline entry per stage id; updated in place as events arrive.
function entry(id) {
  const box = $("activity");
  if (box.querySelector(".empty")) box.innerHTML = "";
  let el = box.querySelector(`[data-id="${id}"]`);
  if (!el) {
    el = document.createElement("div");
    el.className = "tl run"; el.dataset.id = id;
    el.innerHTML = '<span class="d"></span><b></b><small></small><div class="qs"></div>';
    box.appendChild(el);
  }
  return el;
}
function setEntry(id, label, status, detail) {
  const el = entry(id);
  if (label) el.querySelector("b").textContent = label;
  if (detail != null) el.querySelector("small").textContent = detail;
  el.classList.toggle("run", status === "running");
  el.classList.toggle("err", status === "error");
  $("activity").scrollTop = $("activity").scrollHeight;
}
function addItems(id, items) {
  const qs = entry(id).querySelector(".qs");
  items.forEach((t) => { const d = document.createElement("div"); d.className = "q"; d.textContent = t; qs.appendChild(d); });
  $("activity").scrollTop = $("activity").scrollHeight;
}

function renderPlan(plan) {
  const tasks = plan.tasks || [];
  tasksTotal = tasks.length;
  $("taskCount").textContent = tasksTotal + (tasksTotal === 1 ? " task" : " tasks");
  $("plan").innerHTML =
    `<div class="plan-title">${esc(plan.blog_title)}</div>` +
    `<div class="plan-meta">${esc(plan.audience || "")} · ${esc(plan.tone || "")} · ${esc(plan.blog_kind || "")}</div>` +
    tasks.map((t) => `<div class="sec" data-task="${esc(t.id)}"><b><span>${esc(t.id)}. ${esc(t.title)}</span><em>${esc(t.target_words)} words</em></b><p>${esc(t.goal)}</p></div>`).join("");
}

function renderMd(md) {
  const blocks = [];
  md = md.replace(/```(\w*)\n([\s\S]*?)```/g, (_, l, c) => { blocks.push(`<pre><code>${esc(c)}</code></pre>`); return `@@B${blocks.length - 1}@@`; });
  md = esc(md)
    .replace(/^### (.*)$/gm, "<h3>$1</h3>").replace(/^## (.*)$/gm, "<h2>$1</h2>").replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, a, u) => `<img alt="${a}" src="${/^(https?:|\/)/.test(u) ? u : "/" + u}">`)
    .replace(/\[([^\]]+)\]\((https?:[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/\*([^*]+)\*/g, "<i>$1</i>").replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/^[-*] (.*)$/gm, "<li>$1</li>").replace(/(<li>.*<\/li>\n?)+/g, (m) => `<ul>${m}</ul>`)
    .split(/\n{2,}/).map((p) => (/^\s*<(h\d|ul|pre|img)/.test(p) || /^@@B/.test(p.trim()) ? p : `<p>${p}</p>`)).join("\n");
  return md.replace(/@@B(\d+)@@/g, (_, i) => blocks[i]);
}

let evidence = [], planTitle = "Final article";
function showOutput(md, downloadUrl) {
  markdown = md;
  $("outPanel").hidden = false;
  $("outTitle").textContent = planTitle;
  $("v-view").innerHTML = renderMd(md);
  $("v-src").value = md;
  $("dl").href = downloadUrl || "#";
  $("v-ev").innerHTML = evidence.length
    ? evidence.map((e) => `<div class="evi"><a href="${esc(e.url)}" target="_blank" rel="noopener">${esc(e.title)}</a><p>${esc(e.snippet || "")}</p></div>`).join("")
    : '<div class="empty"><b>No external sources</b><p>This run did not use web research.</p></div>';
  $("outPanel").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------- SSE event handling ----------
function handle(ev) {
  switch (ev.type) {
    case "run_started":
      runId = ev.run_id; break;

    case "stage": {
      setEntry(ev.id, ev.label, ev.status, ev.detail);
      const step = STAGE_TO_STEP[ev.id];
      if (step) setStep(step);
      const base = { router: [3, 10], research: [10, 25], orchestrator: [25, 40], reducer: [85, 98] }[ev.id];
      if (base) setProgress(ev.status === "completed" ? base[1] : base[0]);
      break;
    }
    case "routing":
      if (ev.queries && ev.queries.length) addItems("router", ev.queries);
      break;

    case "research_complete":
      evidence = ev.evidence || [];
      addItems("research", evidence.slice(0, 5).map((e) => e.title || e.url));
      break;

    case "plan":
      planTitle = ev.plan.blog_title || planTitle;
      renderPlan(ev.plan);
      break;

    case "section_complete": {
      tasksDone = ev.completed; tasksTotal = ev.total || tasksTotal;
      addItems("workers", [`✓ ${ev.title}`]);
      const sec = document.querySelector(`.sec[data-task="${ev.task_id}"]`);
      if (sec) sec.classList.add("done");
      setProgress(40 + (tasksDone / Math.max(tasksTotal, 1)) * 45);
      break;
    }
    case "substage":
      addItems("reducer", [ev.label + (ev.detail ? ` — ${ev.detail}` : "")]);
      break;

    case "complete":
      finished = true;
      setProgress(100); setStep("visuals", true); setStatus("Done");
      showOutput(ev.markdown, ev.download_url);
      break;

    case "error":
      finished = true;
      setStatus("Error", "err");
      setEntry("error", "Run failed", "error", ev.message);
      break;
  }
}

async function readSSE(response) {
  const reader = response.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const raw = buf.slice(0, i); buf = buf.slice(i + 2);
      const data = raw.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
      if (data) { try { handle(JSON.parse(data)); } catch (e) { console.error("Bad SSE payload", data, e); } }
    }
  }
}

// ---------- Run / stop ----------
function reset() {
  $("activity").innerHTML = EMPTY_ACTIVITY; $("plan").innerHTML = EMPTY_PLAN;
  $("taskCount").textContent = "0 tasks"; $("outPanel").hidden = true;
  tasksTotal = tasksDone = 0; evidence = []; finished = false; planTitle = "Final article";
  setProgress(0); setStep(""); setStatus("Ready");
}

async function start() {
  if (running) return;
  const topic = $("topic").value.trim();
  if (topic.length < 3) { $("topic").focus(); return; }
  reset();
  running = true; ctrl = new AbortController();
  $("run").disabled = true; $("stop").hidden = false;
  setStatus("Running", "busy"); setStep("understand"); setProgress(2);
  try {
    const res = await fetch("/api/run", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic }), signal: ctrl.signal,
    });
    if (!res.ok) {
      let msg = "Server error " + res.status;
      try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
      throw new Error(msg);
    }
    await readSSE(res);
    if (!finished) throw new Error("The stream ended before the article was finished.");
  } catch (e) {
    if (e.name === "AbortError") { setStatus("Stopped"); setEntry("stopped", "Run stopped", "completed", "Cancelled by you."); }
    else { setStatus("Error", "err"); setEntry("error", "Run failed", "error", e.message); }
  } finally {
    running = false; $("run").disabled = false; $("stop").hidden = true;
  }
}

async function checkServer() {
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    if (!r.ok) throw 0;
    $("srvDot").className = "pulse on"; $("srvTitle").textContent = "Server online";
  } catch { $("srvDot").className = "pulse off"; $("srvTitle").textContent = "Server offline"; }
}

// ---------- Wiring ----------
$("run").addEventListener("click", start);
$("stop").addEventListener("click", () => ctrl && ctrl.abort());
$("topic").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) start(); });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
  $("topic").value = "Write a technical article on " + c.dataset.t; $("topic").focus();
}));
$("newBtn").addEventListener("click", () => { if (running) ctrl.abort(); reset(); $("topic").value = ""; $("topic").focus(); });
$("copy").addEventListener("click", () => navigator.clipboard.writeText(markdown));
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
  ["view", "src", "ev"].forEach((v) => ($("v-" + v).hidden = v !== t.dataset.v));
}));

checkServer();
