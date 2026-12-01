const $ = (s) => document.querySelector(s);
const state = { current: null, offset: 0, limit: 20 };

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: opts.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail ? JSON.stringify(data.detail).replace(/^"|"$/g, "") : res.statusText);
  return data;
}

function toast(msg, error = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = error ? "error" : "";
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 3500);
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function parseJSON(value, label) {
  if (!value.trim()) return null;
  try { return JSON.parse(value); } catch { throw new Error(`${label}: JSON inválido`); }
}

async function loadStatus() {
  try {
    const h = await api("/health");
    $("#status").textContent = `v${h.version} · modelo: ${h.model}`;
  } catch {
    $("#status").textContent = "API indisponível";
  }
}

async function loadCollections() {
  const cols = await api("/api/collections");
  const ul = $("#collections");
  ul.innerHTML = "";
  for (const c of cols) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${esc(c.name)}</span><span class="muted">${c.count}</span>`;
    if (c.name === state.current) li.classList.add("active");
    li.onclick = () => select(c.name);
    ul.appendChild(li);
  }
  if (!cols.length) ul.innerHTML = '<li class="muted">nenhuma coleção</li>';
}

async function select(name) {
  state.current = name;
  state.offset = 0;
  $("#empty").hidden = true;
  $("#workspace").hidden = false;
  $("#results").innerHTML = "";
  await refresh();
}

async function refresh() {
  await loadCollections();
  if (!state.current) return;
  const info = await api(`/api/collections/${state.current}`);
  $("#col-title").textContent = info.name;
  $("#col-info").textContent = `${info.count} vetores · dimensão ${info.dimension} · métrica ${info.metric} · ${info.model_name}`;
  await loadDocs();
}

async function loadDocs() {
  const data = await api(`/api/collections/${state.current}/documents?limit=${state.limit}&offset=${state.offset}`);
  $("#doc-total").textContent = `(${data.total})`;
  const tb = $("#docs");
  tb.innerHTML = "";
  for (const d of data.items) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="meta" title="${esc(d.id)}">${esc(d.id)}</td>
      <td class="doc" title="${esc(d.document)}">${esc(d.document)}</td>
      <td class="meta">${esc(JSON.stringify(d.metadata))}</td>
      <td><button class="ghost" title="remover">✕</button></td>`;
    tr.querySelector("button").onclick = async () => {
      await api(`/api/collections/${state.current}/documents/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      toast("Documento removido");
      refresh();
    };
    tb.appendChild(tr);
  }
  if (!data.items.length) tb.innerHTML = '<tr><td colspan="4" class="muted">vazio</td></tr>';
  $("#prev").disabled = state.offset === 0;
  $("#next").disabled = state.offset + state.limit >= data.total;
}

function guard(fn) {
  return async (e) => {
    e?.preventDefault();
    const btn = e?.submitter;
    if (btn) btn.disabled = true;
    try { await fn(e); } catch (err) { toast(err.message, true); }
    finally { if (btn) btn.disabled = false; }
  };
}

$("#form-create").onsubmit = guard(async () => {
  const name = $("#new-name").value.trim();
  await api("/api/collections", { method: "POST", body: JSON.stringify({ name, metric: $("#new-metric").value }) });
  $("#new-name").value = "";
  toast(`Coleção "${name}" criada`);
  await select(name);
});

$("#btn-drop").onclick = guard(async () => {
  if (!confirm(`Excluir a coleção "${state.current}" e todos os seus vetores?`)) return;
  await api(`/api/collections/${state.current}`, { method: "DELETE" });
  toast("Coleção excluída");
  state.current = null;
  $("#workspace").hidden = true;
  $("#empty").hidden = false;
  loadCollections();
});

$("#form-add").onsubmit = guard(async () => {
  const metadata = parseJSON($("#meta").value, "Metadados") || {};
  const r = await api(`/api/collections/${state.current}/documents`, {
    method: "POST",
    body: JSON.stringify({ documents: [{ text: $("#text").value, metadata }], chunk: $("#chunk").checked }),
  });
  $("#text").value = "";
  toast(`${r.added} vetor(es) adicionados`);
  refresh();
});

$("#form-upload").onsubmit = guard(async () => {
  const fd = new FormData();
  fd.append("file", $("#file").files[0]);
  toast("Gerando embeddings…");
  const r = await api(`/api/collections/${state.current}/upload`, { method: "POST", body: fd });
  $("#file").value = "";
  toast(`${r.file}: ${r.chunks} chunks indexados`);
  refresh();
});

$("#form-query").onsubmit = guard(async () => {
  const where = parseJSON($("#where").value, "Filtro");
  const r = await api(`/api/collections/${state.current}/query`, {
    method: "POST",
    body: JSON.stringify({ query: $("#q").value, k: Number($("#k").value), where }),
  });
  $("#results").innerHTML = r.results.length
    ? r.results.map((x) => `<div class="result"><span class="score">${x.score.toFixed(4)}</span>
        <span class="meta"> ${esc(x.id)} · ${esc(JSON.stringify(x.metadata))}</span><div>${esc(x.document)}</div></div>`).join("")
    : '<p class="muted">Nenhum resultado.</p>';
});

$("#prev").onclick = () => { state.offset = Math.max(0, state.offset - state.limit); loadDocs(); };
$("#next").onclick = () => { state.offset += state.limit; loadDocs(); };

loadStatus();
loadCollections();
