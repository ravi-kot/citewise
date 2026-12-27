// citewise web app: chats, projects, library, saved knowledge and jobs over the local API.
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const icons = {
    chat: '<svg viewBox="0 0 24 24"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>',
    project: '<svg viewBox="0 0 24 24"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>',
    folder: '<svg viewBox="0 0 24 24"><path d="M4 4h5l2 3h9v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z"/></svg>',
    plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>',
    trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/></svg>',
  };
  const SUGGESTIONS = [
    {title: "Ask your sources", text: "What do my documents say about "},
    {title: "Compare views", text: "Where do my sources disagree about "},
    {title: "Find a moment in a video", text: "In which video is this explained: "},
    {title: "Save a correction", text: "Remember: ", update: true},
  ];
  const ROLE_LABELS = {primary: "Documents", transcript: "Video and audio transcripts", qa_transcript: "Q&A calls (advice for one person)", guest: "Guest talks", reference: "Reference books", external: "External research"};
  const CITE = /\[([A-Z]\d+)\]/g;

  const state = {info: {name: "citewise", collections: []}, projects: [], chats: [], folders: [], open: new Set(), mode: "ask", busy: false, draftProject: null, sync: {state: "idle"}};
  let syncTimer = 0;

  // ------------------------------------------------------------------ API
  const token = {
    get: () => { try { return localStorage.getItem("assistantToken") || ""; } catch { return ""; } },
    set: (v) => { try { localStorage.setItem("assistantToken", v); } catch {} },
  };
  async function api(method, path, body, form) {
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const headers = {Authorization: `Bearer ${token.get()}`};
      if (body && !form) headers["Content-Type"] = "application/json";
      const response = await fetch(path, {method, headers, body: form ? body : body ? JSON.stringify(body) : undefined});
      if (response.status === 401 && attempt === 0) { await askToken(); continue; }
      if (!response.ok) {
        let detail = `Something went wrong (${response.status}).`;
        try { detail = (await response.json()).detail || detail; } catch {}
        throw new Error(detail);
      }
      const type = response.headers.get("content-type") || "";
      return type.includes("application/json") ? response.json() : response;
    }
  }
  function askToken() {
    return new Promise((resolve) => {
      openDialog(`<h2>Welcome</h2><p>Enter the access token printed by <b>citewise serve</b> (show it again with <b>citewise serve --show-token</b>).</p>
        <input id="tokenInput" type="password" autocomplete="off" placeholder="Access token">
        <div class="actions"><button class="btn primary" id="tokenSave">Continue</button></div>`);
      const save = () => { const v = $("tokenInput").value.trim(); if (!v) return; token.set(v); closeDialog(); resolve(); };
      $("tokenSave").onclick = save;
      $("tokenInput").onkeydown = (e) => { if (e.key === "Enter") save(); };
      $("tokenInput").focus();
    });
  }

  // ------------------------------------------------------------------ UI helpers
  function toast(message, error) {
    const node = $("toast"); node.textContent = message; node.className = error ? "toast error" : "toast"; node.hidden = false;
    clearTimeout(toast.t); toast.t = setTimeout(() => { node.hidden = true; }, error ? 6000 : 3200);
  }
  function openDialog(html, wide) { $("dialog").className = wide ? "dialog wide" : "dialog"; $("dialog").innerHTML = html; $("modal").hidden = false; }
  function closeDialog() { $("modal").hidden = true; $("dialog").innerHTML = ""; }
  $("modal").onclick = (e) => { if (e.target === $("modal")) closeDialog(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("modal").hidden) closeDialog(); });
  function ask(title, label, value = "") {
    return new Promise((resolve) => {
      openDialog(`<h2>${esc(title)}</h2><input id="askInput" value="${esc(value)}" placeholder="${esc(label)}">
        <div class="actions"><button class="btn" id="askCancel">Cancel</button><button class="btn primary" id="askOk">Save</button></div>`);
      const done = (v) => { closeDialog(); resolve(v); };
      $("askCancel").onclick = () => done(null);
      $("askOk").onclick = () => done($("askInput").value.trim() || null);
      $("askInput").onkeydown = (e) => { if (e.key === "Enter") done($("askInput").value.trim() || null); };
      $("askInput").focus(); $("askInput").select();
    });
  }
  function newFolderDialog() {
    return new Promise((resolve) => {
      openDialog(`<h2>New library folder</h2><p>Each folder is its own search index and citation letter.</p>
        <input id="fName" placeholder="Folder name, e.g. Lectures 2026">
        <select id="fRole">${Object.entries(ROLE_LABELS).map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("")}</select>
        <div class="actions"><button class="btn" id="fCancel">Cancel</button><button class="btn primary" id="fOk">Create</button></div>`);
      const done = (v) => { closeDialog(); resolve(v); };
      $("fCancel").onclick = () => done(null);
      $("fOk").onclick = () => { const name = $("fName").value.trim(); done(name ? {name, role: $("fRole").value} : null); };
      $("fName").onkeydown = (e) => { if (e.key === "Enter") $("fOk").click(); };
      $("fName").focus();
    });
  }
  function confirmBox(title, text, okLabel = "Delete") {
    return new Promise((resolve) => {
      openDialog(`<h2>${esc(title)}</h2><p>${esc(text)}</p>
        <div class="actions"><button class="btn" id="cNo">Cancel</button><button class="btn primary" id="cYes">${esc(okLabel)}</button></div>`);
      $("cNo").onclick = () => { closeDialog(); resolve(false); };
      $("cYes").onclick = () => { closeDialog(); resolve(true); };
    });
  }
  async function openBlob(path) {
    const win = window.open("", "_blank");
    try {
      const response = await api("GET", path);
      const url = URL.createObjectURL(await response.blob());
      if (win) win.location = url; else window.location = url;
    } catch (error) { if (win) win.close(); toast(error.message, true); }
  }
  const route = () => (location.hash.replace(/^#\/?/, "") || "").split("/");
  const go = (hash) => { if (location.hash === hash) render(); else location.hash = hash; };

  // ------------------------------------------------------------------ sidebar
  async function loadSidebar() {
    const data = await api("GET", "/api/sidebar");
    state.projects = data.projects; state.chats = data.chats;
    renderSidebar();
  }
  async function loadLibrary() {
    const data = await api("GET", "/api/library");
    state.folders = data.folders; setSync(data.jobs);
    renderSidebar();
  }
  function chatRow(chat, activeId) {
    return `<button class="nav-item ${chat.id === activeId ? "active" : ""}" data-chat="${esc(chat.id)}">${icons.chat}<span class="label">${esc(chat.title)}</span></button>`;
  }
  function renderSidebar() {
    const [kind, id] = route();
    const activeChat = kind === "chat" ? id : "";
    const q = $("search").value.trim().toLowerCase();
    const match = (c) => !q || c.title.toLowerCase().includes(q);
    $("projects").innerHTML = state.projects.length ? state.projects.map((p) => {
      const chats = state.chats.filter((c) => c.project_id === p.id && match(c));
      const open = state.open.has(p.id) || chats.some((c) => c.id === activeChat) || (q && chats.length);
      return `<div><button class="nav-item" data-project="${esc(p.id)}">${icons.project}<span class="label">${esc(p.name)}</span><span class="count">${chats.length || ""}</span></button>
        ${open ? `<div class="project-chats">${chats.map((c) => chatRow(c, activeChat)).join("")}
          <button class="nav-item" data-newin="${esc(p.id)}">${icons.plus}<span class="label" style="color:var(--muted)">New chat in project</span></button>
          <button class="nav-item" data-editproject="${esc(p.id)}"><span class="label" style="color:var(--faint);font-size:13px;padding-left:25px">Rename or delete project</span></button></div>` : ""}</div>`;
    }).join("") : `<div class="empty-note">Group related chats into a project.</div>`;
    const loose = state.chats.filter((c) => !c.project_id && match(c));
    $("chats").innerHTML = loose.length ? loose.map((c) => chatRow(c, activeChat)).join("") : `<div class="empty-note">${q ? "No matching chats." : "Your chats will appear here."}</div>`;
    $("folders").innerHTML = state.folders.map((f) =>
      `<button class="nav-item ${kind === "library" && decodeURIComponent(id || "") === f.id ? "active" : ""}" data-folder="${esc(f.id)}">${icons.folder}<span class="label">${esc(f.name)}</span><span class="count">${f.files.length}</span></button>`).join("");
    $("openKnowledge").classList.toggle("active", kind === "knowledge");
  }
  $("nav").onclick = async (e) => {
    const el = e.target.closest("button"); if (!el) return;
    if (el.dataset.chat) go(`#/chat/${el.dataset.chat}`);
    else if (el.dataset.project) { const id = el.dataset.project; state.open.has(id) ? state.open.delete(id) : state.open.add(id); renderSidebar(); }
    else if (el.dataset.newin) { state.draftProject = el.dataset.newin; go("#/"); }
    else if (el.dataset.folder) go(`#/library/${encodeURIComponent(el.dataset.folder)}`);
    else if (el.dataset.editproject) editProject(el.dataset.editproject);
    $("sidebar").classList.remove("open");
  };
  async function editProject(id) {
    const project = state.projects.find((p) => p.id === id); if (!project) return;
    openDialog(`<h2>${esc(project.name)}</h2><input id="pName" value="${esc(project.name)}">
      <div class="actions"><button class="btn danger" id="pDelete">Delete project</button><span style="flex:1"></span>
      <button class="btn" id="pCancel">Cancel</button><button class="btn primary" id="pSave">Rename</button></div>`);
    $("pCancel").onclick = closeDialog;
    $("pSave").onclick = async () => { const name = $("pName").value.trim(); if (!name) return; closeDialog(); await api("PATCH", `/api/projects/${id}`, {name}); await loadSidebar(); render(); };
    $("pDelete").onclick = async () => { closeDialog(); if (await confirmBox("Delete project?", "Its chats are kept and move back to Chats.")) { await api("DELETE", `/api/projects/${id}`); await loadSidebar(); render(); } };
  }
  $("newChat").onclick = () => { state.draftProject = null; go("#/"); $("sidebar").classList.remove("open"); };
  $("newProject").onclick = async () => {
    const name = await ask("New project", "Project name"); if (!name) return;
    const p = await api("POST", "/api/projects", {name}); state.open.add(p.id);
    await loadSidebar();
    if (route()[0] === "chat") render();  // the chat's "move to project" list now includes it
  };
  $("newFolder").onclick = async () => {
    const picked = await newFolderDialog(); if (!picked) return;
    try { const folder = await api("POST", "/api/library/folders", picked); await loadInfo(); await loadLibrary(); go(`#/library/${encodeURIComponent(folder.id)}`); }
    catch (error) { toast(error.message, true); }
  };
  $("openKnowledge").onclick = () => { go("#/knowledge"); $("sidebar").classList.remove("open"); };
  $("search").oninput = renderSidebar;
  $("openSidebar").onclick = () => $("sidebar").classList.add("open");
  $("closeSidebar").onclick = () => $("sidebar").classList.remove("open");

  // ------------------------------------------------------------------ chat view
  function setTitle(text, editable) {
    const t = $("viewTitle"); t.textContent = text; t.contentEditable = "false";
    t.onclick = editable ? () => { t.contentEditable = "true"; t.focus(); document.execCommand("selectAll", false); } : null;
    t.onkeydown = editable ? (e) => { if (e.key === "Enter") { e.preventDefault(); t.blur(); } } : null;
    t.onblur = editable ? async () => {
      t.contentEditable = "false"; const title = t.textContent.trim();
      if (title && title !== editable.title) { await api("PATCH", `/api/chats/${editable.id}`, {title}); editable.title = title; loadSidebar(); }
      else t.textContent = editable.title;
    } : null;
  }
  const fmtK = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n || 0));
  function contextHtml(c) {
    if (!c) return "";
    const pct = Math.min(100, Math.round((100 * c.used) / c.window));
    const tip = `What the model read for the last answer: instructions, retrieved evidence and this conversation. `
      + `Conversation ≈ ${fmtK(c.history)} tokens; past ${fmtK(c.budget)} older turns are summarized automatically.`
      + (c.summarized ? " Earlier turns are already summarized." : "");
    return `<div class="ctx ${pct > 70 ? "warn" : ""}" title="${esc(tip)}"><span>Context ${fmtK(c.used)} / ${fmtK(c.window)}</span><span class="bar"><i style="width:${pct}%"></i></span></div>
      <button class="btn" id="compactChat" title="Summarize earlier turns now" ${c.compactable ? "" : "disabled"}>Compact</button>`;
  }
  async function showChat(id, focus) {
    $("composerWrap").hidden = false;
    let data;
    try { data = await api("GET", `/api/chats/${id}`); } catch (error) { toast(error.message, true); go("#/"); return; }
    setTitle(data.chat.title, data.chat);
    const options = [`<option value="">No project</option>`, ...state.projects.map((p) => `<option value="${esc(p.id)}" ${p.id === data.chat.project_id ? "selected" : ""}>${esc(p.name)}</option>`)];
    $("topActions").innerHTML = `${contextHtml(data.context)}<select class="btn" id="moveProject" title="Move to project">${options.join("")}</select>
      <button class="btn" id="deleteChat" title="Delete chat">Delete</button>`;
    $("moveProject").onchange = async () => { await api("PATCH", `/api/chats/${id}`, {project_id: $("moveProject").value || null, move: true}); if ($("moveProject").value) state.open.add($("moveProject").value); loadSidebar(); };
    $("deleteChat").onclick = async () => { if (await confirmBox("Delete chat?", "This removes the conversation. Saved knowledge is not affected.")) { await api("DELETE", `/api/chats/${id}`); await loadSidebar(); go("#/"); } };
    if ($("compactChat")) $("compactChat").onclick = async () => {
      $("compactChat").disabled = true;
      try { await api("POST", `/api/chats/${id}/compact`); toast("Earlier turns summarized."); } catch (error) { toast(error.message, true); }
      showChat(id);
    };
    renderThread(data.messages);
    const target = focus && document.querySelector(`[data-msg="${CSS.escape(focus)}"]`);
    if (target) { target.scrollIntoView({block: "center"}); target.classList.add("flash"); }
    else $("input").focus();
  }
  function showWelcome() {
    $("composerWrap").hidden = false;
    setTitle(state.draftProject ? (state.projects.find((p) => p.id === state.draftProject) || {}).name || "" : "", null);
    $("topActions").innerHTML = "";
    $("view").innerHTML = `<div class="welcome"><h1>What would you like to know?</h1>
      <p>Ask about anything in your documents, videos and notes. Every answer cites the exact page or moment.</p>
      <div class="suggestions">${SUGGESTIONS.map((s, i) => `<button class="suggestion" data-s="${i}"><b>${esc(s.title)}</b><span>${esc(s.text)}</span></button>`).join("")}</div></div>`;
    $("view").querySelectorAll("[data-s]").forEach((b) => b.onclick = () => {
      const s = SUGGESTIONS[Number(b.dataset.s)]; setMode(s.update ? "update" : "ask"); $("input").value = s.text; grow(); $("input").focus();
    });
    $("input").focus();
  }
  function renderThread(messages, pending) {
    const thread = document.createElement("div"); thread.className = "thread"; thread.id = "thread";
    thread.innerHTML = messages.map(messageHtml).join("") + (pending ? `<div class="msg"><div class="typing"><span class="dots"><i></i><i></i><i></i></span>${esc(pending)}</div></div>` : "");
    $("view").innerHTML = ""; $("view").appendChild(thread);
    wireThread(messages);
    $("view").scrollTop = $("view").scrollHeight;
  }
  function messageHtml(m) {
    if (m.role === "user") return `<div class="msg user"><div class="bubble">${m.kind === "update" ? '<span class="tag">Update knowledge</span>' : (m.payload || {}).think ? '<span class="tag">Think</span>' : ""}${esc(m.text)}</div></div>`;
    if (m.kind === "notice") return `<div class="msg notice"><span>${esc(m.text)}</span></div>`;
    if (m.kind === "confirm") return `<div class="msg" data-msg="${esc(m.id)}">${confirmHtml(m)}</div>`;
    const note = (m.payload || {}).note ? `<div class="note-line">${esc(m.payload.note)}</div>` : "";
    return `<div class="msg" data-msg="${esc(m.id)}">${note}<div class="answer">${formatAnswer(m.text, m.sources)}</div>${traceHtml(m)}${sourcesHtml(m)}</div>`;
  }
  function traceHtml(m) {
    const t = (m.payload || {}).trace; if (!t) return "";
    const meta = [t.model, t.seconds ? `${t.seconds}s` : "", t.prompt_tokens ? `${fmtK(t.prompt_tokens + t.output_tokens)} of ${fmtK(t.context_window)} tokens` : ""].filter(Boolean).join(" · ");
    const words = t.thinking ? t.thinking.split(/\s+/).length : 0;
    return `<div class="trace">${t.thinking ? `<details><summary>Thought before answering (${words} words)</summary><div class="thinking">${esc(t.thinking)}</div></details>` : ""}<span>${esc(meta)}</span></div>`;
  }
  // A small Markdown renderer for answers: headings, bold/italic/code, lists, rules, citations.
  function formatAnswer(text, sources) {
    const ids = (sources || []).map((s) => s.id);
    const cite = (h) => h.replace(CITE, (_, id) => {
      const i = ids.indexOf(id); if (i < 0) return "";
      return `<span class="cite ${id[0] === "K" ? "k" : ""}" data-cite="${i}" title="${esc(sources[i].title)}">${id[0] === "K" ? "K" : i + 1}</span>`;
    });
    const md = (s) => cite(esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])\*([^*\s][^*]*?)\*(?=[\s.,;:!?)]|$)/g, "$1<em>$2</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>"));
    const out = []; let para = []; let list = null;
    const flushPara = () => { if (para.length) out.push(`<p>${para.map(md).join("<br>")}</p>`); para = []; };
    const flushList = () => {
      if (list) out.push(`<${list.tag}${list.tag === "ol" && list.start > 1 ? ` start="${list.start}"` : ""}>${list.items.map((i) => `<li>${md(i)}</li>`).join("")}</${list.tag}>`);
      list = null;
    };
    for (const raw of String(text).trim().split("\n")) {
      const line = raw.trimEnd().replace(/^\s*>\s?/, ""); let m;
      if (/^\W*sources?\W*:?\W*(\[?[A-Z]?\d+\]?[\s,]*)*$/i.test(line)) continue;  // the source cards already list them
      if (!line.trim()) { flushPara(); if (list) list.gap = true; continue; }
      if ((m = /^\s*(#{1,6})\s+(.*)$/.exec(line))) { flushPara(); flushList(); const tag = m[1].length <= 2 ? "h3" : "h4"; out.push(`<${tag}>${md(m[2].replace(/\s*#+\s*$/, ""))}</${tag}>`); continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flushPara(); flushList(); out.push("<hr>"); continue; }
      if ((m = /^\s*([-*•]|\d+[.)])\s+(.*)$/.exec(line))) {
        flushPara(); const tag = /\d/.test(m[1]) ? "ol" : "ul";
        if (!list || list.tag !== tag) { flushList(); list = {tag, items: [], start: parseInt(m[1], 10) || 1}; }
        list.items.push(m[2]); list.gap = false; continue;
      }
      if (list && !list.gap && /^\s{2,}\S/.test(raw)) { list.items[list.items.length - 1] += " " + line.trim(); continue; }
      flushList(); para.push(line);
    }
    flushPara(); flushList();
    return out.join("");
  }
  function sourcesHtml(m) {
    if (!m.sources || !m.sources.length) return "";
    // Like ChatGPT, list only what the answer cites; fall back to all if it cites nothing.
    const cited = new Set([...String(m.text).matchAll(CITE)].map((x) => x[1]));
    const shown = cited.size ? m.sources.filter((s) => cited.has(s.id)) : m.sources;
    return `<div class="sources">${shown.map((s) => {
      const i = m.sources.indexOf(s);
      const isK = s.id[0] === "K";
      const video = !!s.timestamp;
      const where = video ? [s.speakers && s.speakers.length ? esc(s.speakers.join(", ")) : "", s.timestamp ? `at ${esc(s.timestamp)}` : "", s.published ? esc(s.published) : ""].filter(Boolean).join(" · ")
        : s.timestamp ? `at ${esc(s.timestamp)}` : s.page ? `page ${esc(s.page)}` : "";
      const actions = [];
      if (s.timestamp && s.url) actions.push(`<a href="${esc(s.url)}" target="_blank" rel="noopener">Watch at ${esc(s.timestamp)}</a>`);
      else if (!isK && s.path && /\.pdf$/i.test(s.path) && s.page) actions.push(`<button data-preview="${i}">Preview page</button>`);
      if (!isK && s.path) actions.push(`<button data-open="${i}">${video ? "Transcript" : "Open"}</button>`);
      if (s.url && !s.timestamp) actions.push(`<a href="${esc(s.url)}" target="_blank" rel="noopener">${s.role === "live" ? "Paper" : "Link"} ↗</a>`);
      const owner = state.info.owner ? `${esc(state.info.owner)}'s` : "your";
      const tier = {reference: "General reference", guest: `Guest · not ${owner} own view`, qa_transcript: "Q&A · advice for one person", live: "Found by live search · not reviewed", external: "External research"}[s.role];
      actions.unshift(`<span class="tier">${esc(s.collection || "")}${tier && tier !== s.collection ? ` · ${tier}` : ""}</span>`);
      return `<div class="source ${isK ? "k" : ""}" id="src-${esc(m.id)}-${i}"><span class="num">${isK ? "K" : i + 1}</span><div>
        <div class="stitle">${esc(s.title)}</div><div class="smeta">${where ? `<span>${where}</span>` : ""}${actions.join("")}</div></div></div>`;
    }).join("")}</div>`;
  }
  function confirmHtml(m) {
    const p = m.payload || {}; const status = p.status || "pending"; const proposal = p.proposal || {};
    const related = proposal.related;
    const relation = {contradicts: "Seems to replace something already saved", narrows: "Adds guidance for a specific situation", related: "Something similar is already saved", new: "New knowledge"}[proposal.relation] || "";
    const meta = [proposal.kind, proposal.applies_to ? `applies to: ${proposal.applies_to}` : "", relation].filter(Boolean).map(esc).join(" · ");
    const buttons = related
      ? `<div class="actions"><button class="btn ${proposal.relation === "contradicts" ? "primary" : ""}" data-decide="replace">Replace the saved item</button><button class="btn ${proposal.relation === "contradicts" ? "" : "primary"}" data-decide="save">Keep both</button><button class="btn" data-decide="cancel">Cancel</button></div>`
      : actionsHtml();
    return `<div class="card"><h3>Save this to your knowledge?</h3>
      <div class="claim">${esc(proposal.text || "")}</div>
      <div class="meta">${meta}${proposal.question ? " · linked to your last question" : ""}</div>
      ${related ? `<div class="related">Already saved (${esc(new Date(related.created_at).toLocaleDateString())}):<div>${esc(related.text)}</div></div>` : ""}
      ${status === "pending" ? buttons : doneHtml(status, p.replaced)}</div>`;
  }
  const actionsHtml = () => `<div class="actions"><button class="btn primary" data-decide="save">Save</button><button class="btn" data-decide="cancel">Cancel</button></div>`;
  const doneHtml = (status, replaced) => `<div class="done ${esc(status)}">${{saved: replaced ? "✓ Saved; the earlier item is replaced" : "✓ Saved to your knowledge", cancelled: "Cancelled. Nothing was saved."}[status] || esc(status)}</div>`;

  function wireThread(messages) {
    const byId = Object.fromEntries(messages.map((m) => [m.id, m]));
    $("thread").onclick = async (e) => {
      const holder = e.target.closest("[data-msg]"); if (!holder) return;
      const message = byId[holder.dataset.msg];
      const el = e.target.closest("[data-cite],[data-preview],[data-open],[data-decide]"); if (!el) return;
      if (el.dataset.cite !== undefined) { const node = $(`src-${message.id}-${el.dataset.cite}`); if (node) { node.scrollIntoView({behavior: "smooth", block: "center"}); node.animate([{background: "#eef3fe"}, {background: "#fff"}], 1400); } }
      else if (el.dataset.preview !== undefined) preview(message, Number(el.dataset.preview));
      else if (el.dataset.open !== undefined) openBlob(`/api/messages/${message.id}/sources/${el.dataset.open}/file`);
      else if (el.dataset.decide) decide(message, el.dataset.decide, holder);
    };
  }
  async function preview(message, index) {
    const s = message.sources[index];
    openDialog(`<div class="preview-head"><div class="t">${esc(s.title)}<span class="s">Page ${esc(s.page)} · the cited passage is highlighted</span></div>
      <button class="btn" id="pvOpen">Open document</button><button class="icon-btn" id="pvClose">✕</button></div>
      <div class="preview-body" id="pvBody"><div class="typing" style="justify-content:center"><span class="dots"><i></i><i></i><i></i></span>Loading page…</div></div>`, true);
    $("pvClose").onclick = closeDialog;
    $("pvOpen").onclick = () => openBlob(`/api/messages/${message.id}/sources/${index}/file`);
    try {
      const response = await api("GET", `/api/messages/${message.id}/sources/${index}/page`);
      const top = Number(response.headers.get("X-Highlight-Top") || 0);
      const img = new Image(); img.src = URL.createObjectURL(await response.blob());
      img.onload = () => { const body = $("pvBody"); if (!body) return; body.innerHTML = ""; body.appendChild(img); if (top > 0) body.scrollTop = Math.max(0, img.offsetTop + img.clientHeight * top - 80); };
    } catch (error) { if ($("pvBody")) $("pvBody").innerHTML = `<p>${esc(error.message)}</p>`; }
  }
  async function decide(message, decision, holder) {
    holder.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    const chatId = route()[1];
    const saving = decision !== "cancel";
    try {
      if (saving) appendTyping((message.payload.proposal || {}).question ? "Saving and answering your last question again…" : "Saving…");
      await api("POST", `/api/chats/${chatId}/confirm`, {decision});
      toast(saving ? "Saved to your knowledge." : "Nothing was saved.");
    } catch (error) { toast(error.message, true); }
    showChat(chatId);
  }
  function appendTyping(text) {
    const node = document.createElement("div"); node.className = "msg"; node.innerHTML = `<div class="typing"><span class="dots"><i></i><i></i><i></i></span>${esc(text)}</div>`;
    $("thread").appendChild(node); $("view").scrollTop = $("view").scrollHeight;
  }

  // ------------------------------------------------------------------ composer
  function setMode(mode) {
    state.mode = mode;
    $("modeToggle").classList.toggle("on", mode === "update");
    $("composer").classList.toggle("update", mode === "update");
    $("input").placeholder = mode === "update" ? "Tell me what to correct or add to your knowledge…" : `Ask ${state.info.name}…`;
    $("modeHint").textContent = mode === "update" ? "You'll review it before anything is saved." : "";
  }
  $("modeToggle").onclick = () => { setMode(state.mode === "update" ? "ask" : "update"); $("input").focus(); };
  // Thinking is the asker's choice per question; the last choice is remembered in this browser.
  const thinkPref = { get: () => { try { return localStorage.getItem("assistantThink") === "1"; } catch { return false; } },
    set: (on) => { try { localStorage.setItem("assistantThink", on ? "1" : "0"); } catch {} } };
  function setThink(on) { state.think = on; thinkPref.set(on); $("thinkToggle").classList.toggle("on", on); $("thinkToggle").setAttribute("aria-pressed", String(on)); }
  setThink(thinkPref.get());
  $("thinkToggle").onclick = () => { setThink(!state.think); $("input").focus(); };
  function grow() { const t = $("input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, 220) + "px"; }
  $("input").oninput = grow;
  $("input").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); } };
  $("composer").onsubmit = async (e) => {
    e.preventDefault();
    const text = $("input").value.trim(); if (!text || state.busy) return;
    state.busy = true; $("send").disabled = true;
    let [kind, chatId] = route();
    try {
      if (kind !== "chat") {
        const chat = await api("POST", "/api/chats", {project_id: state.draftProject});
        chatId = chat.id; state.draftProject = null;
        history.replaceState(null, "", `#/chat/${chatId}`);
        setTitle("New chat", null); $("topActions").innerHTML = "";
      }
      const prior = $("thread") ? [...$("thread").querySelectorAll(":scope > .msg")].map((n) => n.outerHTML).join("") : "";
      const isUpdate = state.mode === "update" || /^\s*\/?update[\s_]+knowledge\b/i.test(text);
      $("view").innerHTML = `<div class="thread" id="thread">${prior}<div class="msg user"><div class="bubble">${isUpdate ? '<span class="tag">Update knowledge</span>' : ""}${esc(text)}</div></div></div>`;
      appendTyping(isUpdate ? "Preparing your knowledge update…" : state.think ? "Searching your sources, then thinking it through… (this can take a minute)" : "Searching your sources…");
      $("input").value = ""; grow();
      const mode = state.mode; setMode("ask");
      await api("POST", `/api/chats/${chatId}/messages`, {text, mode, think: state.think});
    } catch (error) { toast(error.message, true); }
    state.busy = false; $("send").disabled = false;
    await loadSidebar();
    if (chatId) showChat(chatId);
  };

  // ------------------------------------------------------------------ library view
  function fmtSize(n) { return n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`; }
  async function showLibrary(folderId) {
    $("composerWrap").hidden = true;
    await loadLibrary();
    const folder = state.folders.find((f) => f.id === folderId);
    if (!folder) { go("#/"); return; }
    setTitle("Library", null); $("topActions").innerHTML = "";
    const waiting = folder.files.filter((f) => !f.indexed).length;
    const accept = ".pdf,.docx,.html,.htm,.md,.txt,.srt,.vtt" + (state.info.media ? ",.mp3,.mp4,.m4a,.wav,.webm,.mkv,.mov,.ogg,.flac" : "");
    $("view").innerHTML = `<div class="page"><h1>${esc(folder.name)}</h1>
      <p class="sub">${esc(ROLE_LABELS[folder.role] || folder.role)} · cited as [${esc(folder.letter)}] · ${folder.files.length} file${folder.files.length === 1 ? "" : "s"}${waiting ? ` · ${waiting} waiting` : " · all searchable"}</p>
      ${folder.note ? `<p class="sub">${esc(folder.note)}</p>` : ""}
      <div class="toolbar"><button class="btn primary" id="addFiles">${icons.plus} Add files</button>
        <button class="btn" id="syncNow">Rebuild this folder</button><span class="status" id="syncStatus"></span>
        <input type="file" id="fileInput" accept="${accept}" multiple hidden></div>
      <form class="linkform" id="linkForm">
        <input type="url" id="linkUrl" placeholder="Add a link: YouTube video, playlist or channel, or another video page" required>
        <input type="text" id="linkSpeakers" placeholder="Speakers (optional), e.g. Jane Smith">
        <label title="Check this channel or playlist for new videos every few hours"><input type="checkbox" id="linkWatch"> Keep checking for new videos</label>
        <button class="btn" type="submit">Add link</button>
      </form>
      <p class="note-line">YouTube captions are used when available (no GPU needed). Other videos are transcribed on this machine${state.info.media ? "" : " once the media extra is installed"}.</p>
      <div class="drop" id="drop">Drop files here: PDF, Word, web pages, Markdown, text, subtitles${state.info.media ? ", audio or video" : ""}.</div>
      <div class="files">${folder.files.length ? folder.files.map((f) => `<div class="file" data-path="${esc(f.path)}">
        <span class="ext">${esc(f.name.split(".").pop().toUpperCase())}</span>
        <div style="min-width:0"><div class="fname">${esc(f.title)}</div><div class="fsub">${esc(f.name)}</div></div>
        <span class="size">${fmtSize(f.size)}</span>
        <span class="badge ${f.indexed ? "ok" : "wait"}">${f.indexed ? "Searchable" : f.media ? "To transcribe" : "Waiting"}</span>
        <button class="file-remove" data-remove-file="${esc(f.path)}" data-title="${esc(f.title)}" title="Remove from the assistant">${icons.trash}</button></div>`).join("") : `<div class="blank">This folder is empty. Add files or a link to make them searchable.</div>`}</div>
      <div class="jobs" id="jobList"></div></div>`;
    $("addFiles").onclick = () => $("fileInput").click();
    $("fileInput").onchange = () => upload(folder.id, $("fileInput").files);
    $("syncNow").onclick = () => startSync(folder.id);
    $("linkForm").onsubmit = async (e) => {
      e.preventDefault();
      const speakers = $("linkSpeakers").value.split(",").map((x) => x.trim()).filter(Boolean);
      try { const r = await api("POST", `/api/library/folders/${encodeURIComponent(folder.id)}/links`, {url: $("linkUrl").value.trim(), speakers, watch: $("linkWatch").checked}); toast("Link added. It is being read in the background."); setSync(r.jobs); $("linkUrl").value = ""; }
      catch (error) { toast(error.message, true); }
    };
    const drop = $("drop");
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(folder.id, e.dataTransfer.files); };
    $("view").querySelectorAll(".file").forEach((row) => row.onclick = async (e) => {
      const remove = e.target.closest("[data-remove-file]");
      if (!remove) { openBlob(`/api/library/file?path=${encodeURIComponent(row.dataset.path)}`); return; }
      e.stopPropagation();
      const ok = await confirmBox(`Remove “${remove.dataset.title}”?`,
        "The assistant stops using it after this folder is rebuilt (this starts now). The file is moved to .citewise/trash, not erased, so it can be restored.", "Remove");
      if (!ok) return;
      try { const result = await api("POST", "/api/library/file/delete", {path: remove.dataset.removeFile}); toast(`Removed ${result.removed}. Updating…`); setSync(result.jobs); }
      catch (error) { toast(error.message, true); }
      showLibrary(folder.id);
    });
    renderSync();
  }
  async function upload(folderId, files) {
    if (!files || !files.length) return;
    const form = new FormData(); [...files].forEach((f) => form.append("files", f));
    try {
      const result = await api("POST", `/api/library/folders/${encodeURIComponent(folderId)}/files`, form, true);
      toast(`Added ${result.saved.length} file${result.saved.length === 1 ? "" : "s"}. Updating…`);
      setSync(result.jobs);
    } catch (error) { toast(error.message, true); }
    showLibrary(folderId);
  }
  async function startSync(target) { try { setSync(await api("POST", `/api/library/rebuild?target=${encodeURIComponent(target)}`)); } catch (error) { toast(error.message, true); } }
  const jobLabel = (j) => ({index: `Index ${j.params.collection}`, url: `Read ${j.params.url}`, file: `Transcribe ${String(j.params.path || "").split(/[\\/]/).pop()}`}[j.kind] || j.kind);
  function setSync(jobs) {
    const was = state.sync.state; state.sync = jobs || {state: "idle"};
    renderSync();
    clearTimeout(syncTimer);
    if (state.sync.state === "running") syncTimer = setTimeout(async () => { try { setSync(await api("GET", "/api/jobs")); } catch {} }, 3000);
    if (was === "running" && state.sync.state !== "running") {
      if (state.sync.state === "failed") toast(`A library job failed: ${state.sync.error || "see citewise jobs"}`, true);
      else toast("Library updated. New material is searchable.");
      const [k, id] = route(); if (k === "library") showLibrary(decodeURIComponent(id)); else loadLibrary();
    }
  }
  function renderSync() {
    const s = state.sync; const current = s.current;
    const text = s.state === "running" ? `Working: ${current ? jobLabel(current) : "starting"}${s.queue && s.queue.length ? ` (+${s.queue.length} queued)` : ""}` : s.state === "failed" ? "The last library job failed." : "";
    $("syncNote").hidden = !text; $("syncNote").textContent = text;
    if ($("syncStatus")) $("syncStatus").textContent = s.state === "running" ? `${current && current.message ? current.message : "Working…"}` : s.state === "failed" ? `Failed: ${s.error || ""}` : s.state === "done" ? "Up to date." : "";
    if ($("jobList")) {
      const rows = [...(current ? [current] : []), ...(s.queue || []), ...(s.recent || []).slice(0, 5)];
      $("jobList").innerHTML = rows.length ? `<div>Recent library jobs</div>` + rows.map((j) => `<div class="job ${esc(j.state)}"><b>${esc(j.state)}</b><span>${esc(jobLabel(j))}${j.message ? ` · ${esc(j.message)}` : ""}</span></div>`).join("") : "";
    }
  }

  // ------------------------------------------------------------------ saved knowledge: search + filter bar
  const localDay = (iso) => { const d = new Date(iso); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
  const dayOffset = (days) => localDay(new Date(Date.now() - days * 86400000).toISOString());
  const prettyDay = (day) => new Date(`${day}T12:00:00`).toLocaleDateString(undefined, {month: "short", day: "numeric", year: "numeric"});
  const FACETS = [
    {key: "topics", label: "Topic", values: (k) => k.topics || []},
    {key: "type", label: "Type", values: (k) => (k.type ? [k.type] : [])},
    {key: "applies_to", label: "Situation", values: (k) => (k.applies_to ? [k.applies_to] : [])},
    {key: "chat", label: "Chat", values: (k) => [k.chat_id ? k.chat_title || "Untitled chat" : "Deleted chat"]},
  ];
  const DATE_PRESETS = [["any", "Any time"], ["7", "Past 7 days"], ["30", "Past 30 days"], ["90", "Past 3 months"], ["year", "This year"], ["custom", "Custom range"]];
  function dateRange(d) {
    if (d.preset === "custom") return [d.from, d.to];
    if (d.preset === "year") return [`${new Date().getFullYear()}-01-01`, ""];
    if (/^\d+$/.test(d.preset)) return [dayOffset(Number(d.preset)), ""];
    return ["", ""];
  }
  function dateLabel(d) {
    if (d.preset === "custom") return d.from || d.to ? `${d.from ? prettyDay(d.from) : "…"} – ${d.to ? prettyDay(d.to) : "today"}` : "Any time";
    return (DATE_PRESETS.find(([v]) => v === d.preset) || DATE_PRESETS[0])[1];
  }
  const newKnowledgeState = () => ({text: "", smart: null, facets: Object.fromEntries(FACETS.map((f) => [f.key, new Set()])), date: {preset: "any", from: "", to: ""}, sort: "newest", open: null, find: ""});

  async function showKnowledge() {
    $("composerWrap").hidden = true; setTitle("Saved knowledge", null); $("topActions").innerHTML = "";
    let all = [];
    try { all = (await api("GET", "/api/knowledge")).items; } catch (error) { toast(error.message, true); }
    const kv = state.kv || (state.kv = newKnowledgeState());
    $("view").innerHTML = `<div class="page"><h1>Saved knowledge</h1>
      <p class="sub">Corrections and guidance you saved with “Update knowledge”. The assistant uses them before everything else and cites them as [K].</p>
      <form class="ksearch" id="kForm">
        <input type="search" id="kText" placeholder="Search, or ask: “What did I save in June about healthy foods?”" value="${esc(kv.text)}">
        <button class="btn primary" type="submit" title="The assistant reads dates and topics from your question">Smart search</button>
      </form>
      <div class="fbar" id="fBar"></div><div class="fchips" id="fChips"></div>
      <div class="kresult"><span id="kNote"></span><label class="fsort">Sort <select id="kSort"></select></label></div>
      <div class="files" id="kList"></div></div>`;

    const matches = (k, skip) => {
      const q = kv.smart ? "" : kv.text.trim().toLowerCase();
      if (q && !`${k.text} ${(k.tags || []).join(" ")} ${k.chat_title || ""}`.toLowerCase().includes(q)) return false;
      for (const f of FACETS) {
        const chosen = kv.facets[f.key];
        if (f.key !== skip && chosen.size && !f.values(k).some((v) => chosen.has(v))) return false;
      }
      if (skip !== "date") {
        const [from, to] = dateRange(kv.date); const day = localDay(k.created_at);
        if ((from && day < from) || (to && day > to)) return false;
      }
      return true;
    };
    const pool = () => (kv.smart ? kv.smart.items : all);
    const optionsFor = (f) => {  // Amazon-style counts: how many results each choice would give
      const counts = new Map();
      for (const k of pool()) if (matches(k, f.key)) for (const v of f.values(k)) counts.set(v, (counts.get(v) || 0) + 1);
      for (const v of kv.facets[f.key]) if (!counts.has(v)) counts.set(v, 0);
      return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    };

    const panelHtml = (key) => {
      if (key === "date") {
        return `<div class="fpanel" data-panel="date">${DATE_PRESETS.map(([v, label]) => `<label class="fopt"><input type="radio" name="fdate" value="${v}" ${kv.date.preset === v ? "checked" : ""}> <span>${label}</span></label>`).join("")}
          <div class="frange ${kv.date.preset === "custom" ? "" : "off"}"><label>From <input type="date" id="fFrom" value="${esc(kv.date.from)}"></label><label>To <input type="date" id="fTo" value="${esc(kv.date.to)}"></label></div>
          <div class="ffoot"><button type="button" data-reset="date">Reset</button><button type="button" class="btn primary" data-close>Done</button></div></div>`;
      }
      const f = FACETS.find((x) => x.key === key); const options = optionsFor(f);
      const find = kv.find.toLowerCase();
      return `<div class="fpanel" data-panel="${key}">${options.length > 7 ? `<input type="search" class="ffind" id="fFind" placeholder="Find a ${f.label.toLowerCase()}" value="${esc(kv.find)}">` : ""}
        <div class="fopts">${options.filter(([v]) => !find || v.toLowerCase().includes(find)).map(([v, n]) => `<label class="fopt ${n ? "" : "none"}"><input type="checkbox" data-opt="${esc(v)}" ${kv.facets[key].has(v) ? "checked" : ""}> <span>${esc(v)}</span><em>${n}</em></label>`).join("") || `<div class="fempty">Nothing to choose yet.</div>`}</div>
        <div class="ffoot"><button type="button" data-reset="${key}">Clear</button><button type="button" class="btn primary" data-close>Done</button></div></div>`;
    };

    const draw = () => {
      // Filter pills, each with its dropdown
      const pills = [...FACETS.map((f) => [f.key, f.label, kv.facets[f.key].size]), ["date", "Date saved", kv.date.preset !== "any" ? 1 : 0]];
      $("fBar").innerHTML = pills.map(([key, label, n]) => `<div class="fwrap"><button type="button" class="fpill ${n ? "on" : ""} ${kv.open === key ? "open" : ""}" data-pill="${key}">${label}${n && key !== "date" ? ` · ${n}` : ""}${key === "date" && n ? ` · ${esc(dateLabel(kv.date))}` : ""}<svg viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></svg></button>${kv.open === key ? panelHtml(key) : ""}</div>`).join("");
      // Active filter chips
      const chips = [];
      for (const f of FACETS) for (const v of kv.facets[f.key]) chips.push(`<button type="button" class="fchip" data-unset="${f.key}" data-val="${esc(v)}">${f.label}: ${esc(v)} <b>×</b></button>`);
      if (kv.date.preset !== "any") chips.push(`<button type="button" class="fchip" data-unset="date">Saved: ${esc(dateLabel(kv.date))} <b>×</b></button>`);
      if (kv.smart) chips.unshift(`<button type="button" class="fchip smart" data-unset="smart">Smart search${kv.smart.topic ? `: ${esc(kv.smart.topic)}` : ""} <b>×</b></button>`);
      $("fChips").innerHTML = chips.length ? chips.join("") + `<button type="button" class="fclear" id="fClearAll">Clear all</button>` : "";
      // Sort and results
      const sorts = [["newest", "Newest first"], ["oldest", "Oldest first"], ...(kv.smart && kv.smart.topic ? [["match", "Best match"]] : [])];
      if (!sorts.some(([v]) => v === kv.sort)) kv.sort = "newest";
      $("kSort").innerHTML = sorts.map(([v, l]) => `<option value="${v}" ${kv.sort === v ? "selected" : ""}>${l}</option>`).join("");
      const items = pool().filter((k) => matches(k)).sort((a, b) => kv.sort === "match" ? (b.score || 0) - (a.score || 0) : kv.sort === "oldest" ? a.created_at.localeCompare(b.created_at) : b.created_at.localeCompare(a.created_at));
      $("kNote").textContent = `${items.length} result${items.length === 1 ? "" : "s"}${items.length !== all.length ? ` of ${all.length}` : ""}`;
      $("kList").innerHTML = items.length ? items.map((k) => `<div class="knowledge-item"><div style="min-width:0"><div>${esc(k.text)}</div>
          <div class="when">Saved ${esc(new Date(k.created_at).toLocaleString())} · ${k.chat_id ? `<a href="#/chat/${esc(k.chat_id)}${k.message_id ? `/${esc(k.message_id)}` : ""}">Open in chat: ${esc(k.chat_title || "conversation")}</a>` : "chat deleted"}${k.score != null && kv.smart ? ` · match ${Math.round(k.score * 100)}%` : ""}</div>
          <div class="ktags">${k.type ? `<span class="chip sm type">${esc(k.type)}</span>` : ""}${(k.topics || []).map((t) => `<button type="button" class="chip sm" data-quick="${esc(t)}" title="Filter by this topic">${esc(t)}</button>`).join("")}${k.applies_to ? `<span class="chip sm">${esc(k.applies_to)}</span>` : ""}</div></div>
          <button class="btn" data-remove="${esc(k.id)}">Remove</button></div>`).join("")
        : `<div class="blank">${all.length ? "No saved knowledge matches these filters." : "Nothing saved yet. In a chat, turn on “Update knowledge” and tell the assistant what to remember."}</div>`;
      if ($("fFind")) { $("fFind").oninput = () => { kv.find = $("fFind").value; const pos = $("fFind").selectionStart; draw(); $("fFind").focus(); $("fFind").setSelectionRange(pos, pos); }; }
      if ($("fFrom")) { $("fFrom").onchange = () => { kv.date = {preset: "custom", from: $("fFrom").value, to: kv.date.to}; draw(); }; $("fTo").onchange = () => { kv.date = {preset: "custom", from: kv.date.from, to: $("fTo").value}; draw(); }; }
    };

    $("view").onclick = async (e) => {
      const t = e.target;
      const pill = t.closest("[data-pill]");
      if (pill) { kv.open = kv.open === pill.dataset.pill ? null : pill.dataset.pill; kv.find = ""; draw(); return; }
      if (t.closest("[data-close]")) { kv.open = null; draw(); return; }
      const reset = t.closest("[data-reset]");
      if (reset) { if (reset.dataset.reset === "date") kv.date = {preset: "any", from: "", to: ""}; else kv.facets[reset.dataset.reset].clear(); draw(); return; }
      const unset = t.closest("[data-unset]");
      if (unset) {
        const key = unset.dataset.unset;
        if (key === "smart") { kv.smart = null; kv.date = {preset: "any", from: "", to: ""}; }
        else if (key === "date") kv.date = {preset: "any", from: "", to: ""};
        else kv.facets[key].delete(unset.dataset.val);
        draw(); return;
      }
      if (t.id === "fClearAll") { const text = kv.text; state.kv = newKnowledgeState(); state.kv.text = text; showKnowledge(); return; }
      const quick = t.closest("[data-quick]");
      if (quick) { kv.facets.topics.add(quick.dataset.quick); draw(); return; }
      const remove = t.closest("[data-remove]");
      if (remove) {
        if (!(await confirmBox("Remove this knowledge?", "The assistant will stop using it. It is kept in the database as removed.", "Remove"))) return;
        try { await api("POST", `/api/knowledge/${remove.dataset.remove}/delete`); toast("Removed."); } catch (error) { toast(error.message, true); }
        kv.smart = null; showKnowledge(); return;
      }
      if (kv.open && !t.closest(".fwrap")) { kv.open = null; draw(); }  // click outside closes the dropdown
    };
    $("view").onchange = (e) => {
      const t = e.target;
      if (t.dataset.opt !== undefined) { const set = kv.facets[kv.open]; if (t.checked) set.add(t.dataset.opt); else set.delete(t.dataset.opt); draw(); }
      else if (t.name === "fdate") { kv.date = {preset: t.value, from: kv.date.from, to: kv.date.to}; draw(); }
      else if (t.id === "kSort") { kv.sort = t.value; draw(); }
    };
    $("view").onkeydown = (e) => { if (e.key === "Escape" && kv.open) { kv.open = null; draw(); } };
    $("kText").oninput = () => { kv.text = $("kText").value; if (kv.smart) kv.smart = null; draw(); };
    $("kForm").onsubmit = async (e) => {
      e.preventDefault();
      const query = $("kText").value.trim();
      if (!query) { kv.smart = null; draw(); return; }
      $("kNote").textContent = "Searching your saved knowledge…";
      try {
        kv.smart = await api("POST", "/api/knowledge/search", {query});
        if (kv.smart.start || kv.smart.end) kv.date = {preset: "custom", from: kv.smart.start || "", to: kv.smart.end || ""};
        if (kv.smart.topic) kv.sort = "match";
      } catch (error) { toast(error.message, true); kv.smart = null; }
      draw();
    };
    draw();
  }

  // ------------------------------------------------------------------ router
  async function render() {
    const [kind, id, focus] = route();
    renderSidebar();
    if (kind === "chat" && id) await showChat(id, focus);
    else if (kind === "library" && id) await showLibrary(decodeURIComponent(id));
    else if (kind === "knowledge") await showKnowledge();
    else showWelcome();
  }
  window.addEventListener("hashchange", render);
  async function loadInfo() {
    state.info = await (await fetch("/api/info")).json();
    document.title = state.info.name; $("brandName").textContent = state.info.name;
    $("logo").textContent = (state.info.name || "C")[0].toUpperCase();
    if (state.mode === "ask") $("input").placeholder = `Ask ${state.info.name}…`;
  }
  (async () => {
    try { await loadInfo(); await loadSidebar(); await loadLibrary(); } catch (error) { toast(error.message, true); }
    render();
  })();
})();
