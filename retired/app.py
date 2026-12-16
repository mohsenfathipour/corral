import json
import os
import urllib.error
import urllib.request
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
app = FastAPI(title="Ollama Studio Panel")


def ollama_request(method: str, path: str, payload: dict | None = None, timeout: int = 120):
    url = f"{OLLAMA_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise HTTPException(status_code=e.code, detail=detail or str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ollama connection error: {e}")


class LoadModelRequest(BaseModel):
    model: str
    keep_alive: str | int = "30m"
    num_ctx: int | None = None


class PullModelRequest(BaseModel):
    model: str


class DeleteModelRequest(BaseModel):
    model: str


class RawTestRequest(BaseModel):
    model: str
    prompt: str
    system: str | None = None
    temperature: float = 0.7
    num_ctx: int | None = None
    keep_alive: str | int = "30m"


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/api/status")
def status():
    tags = ollama_request("GET", "/api/tags")
    ps = ollama_request("GET", "/api/ps")
    return {
        "ollama_url": OLLAMA_URL,
        "models": tags.get("models", []),
        "loaded": ps.get("models", []),
    }


@app.post("/api/load")
def load_model(req: LoadModelRequest):
    body = {
        "model": req.model,
        "prompt": "",
        "keep_alive": req.keep_alive,
    }
    if req.num_ctx:
        body["options"] = {"num_ctx": req.num_ctx}
    res = ollama_request("POST", "/api/generate", body, timeout=300)
    return {"ok": True, "result": res}


@app.post("/api/unload")
def unload_model(req: DeleteModelRequest):
    body = {
        "model": req.model,
        "prompt": "",
        "keep_alive": 0,
    }
    res = ollama_request("POST", "/api/generate", body, timeout=60)
    return {"ok": True, "result": res}


@app.post("/api/delete")
def delete_model(req: DeleteModelRequest):
    res = ollama_request("DELETE", "/api/delete", {"model": req.model}, timeout=60)
    return {"ok": True, "result": res}


@app.post("/api/pull")
def pull_model(req: PullModelRequest):
    def stream():
        url = f"{OLLAMA_URL}/api/pull"
        data = json.dumps({"model": req.model, "stream": True}).encode("utf-8")
        req_obj = urllib.request.Request(
            url, data=data, method="POST", headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req_obj, timeout=1800) as resp:
                for line in resp:
                    if line:
                        yield line.decode("utf-8") + ("\n" if not line.endswith(b"\n") else "")
        except Exception as e:
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/test")
def raw_test(req: RawTestRequest):
    body = {
        "model": req.model,
        "prompt": req.prompt,
        "stream": False,
        "keep_alive": req.keep_alive,
        "options": {"temperature": req.temperature},
    }
    if req.system:
        body["system"] = req.system
    if req.num_ctx:
        body["options"]["num_ctx"] = req.num_ctx
    res = ollama_request("POST", "/api/generate", body, timeout=300)
    eval_count = res.get("eval_count") or 0
    eval_duration = res.get("eval_duration") or 0
    tok_per_sec = round((eval_count / (eval_duration / 1e9)), 2) if eval_duration > 0 else 0
    return {
        "response": res.get("response", ""),
        "eval_count": eval_count,
        "prompt_eval_count": res.get("prompt_eval_count") or 0,
        "total_duration_ms": round((res.get("total_duration") or 0) / 1e6, 1),
        "tokens_per_sec": tok_per_sec,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ollama Studio Panel</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #161920;
    --panel-2: #1d212b;
    --border: #2a303d;
    --text: #e6e9ef;
    --muted: #9aa3b2;
    --accent: #4f8cff;
    --ok: #2ecc71;
    --warn: #f1c40f;
    --bad: #e74c3c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    font-size: 14px;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand { font-weight: 700; font-size: 16px; display: flex; align-items: center; gap: 10px; }
  .pill { font-size: 12px; padding: 3px 8px; border-radius: 999px; background: var(--panel-2); color: var(--muted); border: 1px solid var(--border); }
  .pill.ok { color: var(--ok); border-color: rgba(46,204,113,.35); }
  .container { max-width: 1280px; margin: 18px auto; padding: 0 16px; display: grid; gap: 16px; }
  .grid-2 { display: grid; grid-template-columns: 1.1fr 1.4fr; gap: 16px; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
    gap: 8px;
  }
  h2 { margin: 0; font-size: 15px; font-weight: 600; }
  .muted { color: var(--muted); font-size: 12px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); font-size: 13px; vertical-align: middle; }
  th { color: var(--muted); font-weight: 500; font-size: 12px; }
  tr:last-child td { border-bottom: none; }
  button, input, select, textarea {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 11px;
    font-size: 13px;
    font-family: inherit;
  }
  button { cursor: pointer; font-weight: 500; transition: .15s; }
  button:hover { border-color: #465066; background: #242936; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:hover { filter: brightness(1.08); }
  button.danger { color: #ff8b7e; border-color: rgba(231,76,60,.35); }
  button.sm { padding: 5px 8px; font-size: 12px; }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .grow { flex: 1; min-width: 180px; }
  pre {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    margin: 8px 0 0;
    overflow: auto;
    font-size: 12px;
    line-height: 1.45;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .bar-wrap { width: 110px; height: 7px; background: var(--bg); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .bar { height: 100%; background: var(--ok); }
  textarea { width: 100%; min-height: 82px; resize: vertical; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Ollama Studio Panel</span>
    <span id="connBadge" class="pill">Connecting...</span>
    <span id="endpointPill" class="pill mono"></span>
  </div>
  <div class="row">
    <label class="muted">Keep Alive:</label>
    <select id="keepAlive">
      <option value="10m">10m</option>
      <option value="30m" selected>30m</option>
      <option value="2h">2h</option>
      <option value="-1">Forever (-1)</option>
    </select>
    <label class="muted">Context:</label>
    <select id="numCtx">
      <option value="" selected>Default</option>
      <option value="4096">4096</option>
      <option value="8192">8192</option>
      <option value="16384">16384</option>
      <option value="32768">32768</option>
    </select>
    <button class="sm" onclick="refreshAll()">Refresh</button>
  </div>
</header>

<div class="container">
  <div class="card">
    <div class="card-head">
      <div>
        <h2>Loaded Models (In Memory / VRAM)</h2>
        <div class="muted">Active models via <span class="mono">/api/ps</span></div>
      </div>
      <span id="loadedCount" class="pill">0 loaded</span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>VRAM / Size</th>
            <th>GPU Offload</th>
            <th>Expires</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody id="loadedBody">
          <tr><td colspan="5" class="muted">No models currently loaded</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Local Models</h2>
          <div class="muted">Installed models via <span class="mono">/api/tags</span></div>
        </div>
        <span id="localCount" class="pill">0 models</span>
      </div>

      <div class="row" style="margin-bottom:12px;">
        <input id="pullInput" class="grow" placeholder="Pull model e.g. qwen3:14b or llama3.2:latest" />
        <button class="primary" onclick="pullModel()">Pull</button>
      </div>
      <pre id="pullLog" style="display:none; max-height:110px; margin-bottom:12px;"></pre>

      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Size</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody id="localBody">
            <tr><td colspan="3" class="muted">Loading...</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2>API Endpoint & Raw Test</h2>
          <div class="muted">OpenAI-compatible & native Ollama API</div>
        </div>
        <button class="sm" onclick="copyCurl()">Copy curl</button>
      </div>

      <pre id="apiInfo" class="mono"></pre>

      <div class="row" style="margin-top:12px; margin-bottom:8px;">
        <select id="testModel" class="grow"></select>
        <input id="tempInput" type="number" step="0.1" min="0" max="2" value="0.7" style="width:76px;" title="Temperature" />
        <button class="primary" onclick="runTest()">Run</button>
      </div>
      <textarea id="promptInput" placeholder="Enter prompt to test model & measure tokens/sec..."></textarea>
      <div id="testStats" class="muted" style="margin-top:8px;"></div>
      <pre id="testOutput">Ready.</pre>
    </div>
  </div>
</div>

<script>
const hostBase = `${window.location.protocol}//${window.location.hostname}:11434`;
let currentModels = [];

function fmtBytes(bytes) {
  if (!bytes && bytes !== 0) return "-";
  const gb = bytes / (1024 ** 3);
  return gb >= 1 ? `${gb.toFixed(2)} GB` : `${(bytes / (1024 ** 2)).toFixed(0)} MB`;
}

function getLoadOpts() {
  const keep_alive_raw = document.getElementById("keepAlive").value;
  const keep_alive = keep_alive_raw === "-1" ? -1 : keep_alive_raw;
  const ctx_raw = document.getElementById("numCtx").value;
  const num_ctx = ctx_raw ? parseInt(ctx_raw, 10) : null;
  return { keep_alive, num_ctx };
}

function renderApiInfo(selectedModel) {
  const m = selectedModel || "llama3.2:latest";
  const info =
`OpenAI Base URL : ${hostBase}/v1
Chat Endpoint  : POST ${hostBase}/v1/chat/completions
Native Generate: POST ${hostBase}/api/generate
Model          : ${m}`;
  document.getElementById("apiInfo").textContent = info;
  document.getElementById("endpointPill").textContent = `Ollama: ${hostBase}`;
}

function copyCurl() {
  const m = document.getElementById("testModel").value || "llama3.2:latest";
  const cmd = `curl -s ${hostBase}/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"${m}","messages":[{"role":"user","content":"Hello"}]}'`;
  navigator.clipboard?.writeText(cmd);
}

async function refreshAll() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const badge = document.getElementById("connBadge");
    badge.textContent = "Online";
    badge.className = "pill ok";

    const loaded = data.loaded || [];
    document.getElementById("loadedCount").textContent = `${loaded.length} loaded`;
    const loadedBody = document.getElementById("loadedBody");
    if (!loaded.length) {
      loadedBody.innerHTML = `<tr><td colspan="5" class="muted">No models currently loaded</td></tr>`;
    } else {
      loadedBody.innerHTML = loaded.map(item => {
        const vram = item.size_vram || 0;
        const total = item.size || 1;
        const gpuPct = Math.min(100, Math.round((vram / total) * 100));
        const exp = item.expires_at ? new Date(item.expires_at).toLocaleTimeString() : "-";
        return `<tr>
          <td class="mono"><b>${item.name}</b></td>
          <td>${fmtBytes(vram)} <span class="muted">/ ${fmtBytes(item.size)}</span></td>
          <td>
            <div class="row">
              <div class="bar-wrap"><div class="bar" style="width:${gpuPct}%"></div></div>
              <span class="muted">${gpuPct}% GPU</span>
            </div>
          </td>
          <td class="muted">${exp}</td>
          <td><button class="sm danger" onclick="unloadModel('${item.name}')">Unload</button></td>
        </tr>`;
      }).join("");
    }

    currentModels = data.models || [];
    document.getElementById("localCount").textContent = `${currentModels.length} models`;
    const localBody = document.getElementById("localBody");
    if (!currentModels.length) {
      localBody.innerHTML = `<tr><td colspan="3" class="muted">No local models</td></tr>`;
    } else {
      localBody.innerHTML = currentModels.map(m => `<tr>
        <td class="mono">${m.name}</td>
        <td>${fmtBytes(m.size)}</td>
        <td>
          <div class="row">
            <button class="sm primary" onclick="loadModel('${m.name}')">Load</button>
            <button class="sm danger" onclick="deleteModel('${m.name}')">Delete</button>
          </div>
        </td>
      </tr>`).join("");
    }

    const sel = document.getElementById("testModel");
    const prev = sel.value;
    sel.innerHTML = currentModels.map(m => `<option value="${m.name}">${m.name}</option>`).join("");
    if (prev && currentModels.some(m => m.name === prev)) sel.value = prev;
    renderApiInfo(sel.value);
  } catch (e) {
    const badge = document.getElementById("connBadge");
    badge.textContent = "Offline";
    badge.className = "pill";
  }
}

async function loadModel(name) {
  const opts = getLoadOpts();
  document.getElementById("testOutput").textContent = `Loading ${name} into memory...`;
  const res = await fetch("/api/load", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ model: name, ...opts }),
  });
  const d = await res.json();
  document.getElementById("testOutput").textContent = res.ok ? `Loaded: ${name}` : `Error: ${d.detail}`;
  refreshAll();
}

async function unloadModel(name) {
  await fetch("/api/unload", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ model: name }),
  });
  refreshAll();
}

async function deleteModel(name) {
  if (!confirm(`Delete model ${name}?`)) return;
  await fetch("/api/delete", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ model: name }),
  });
  refreshAll();
}

async function pullModel() {
  const name = document.getElementById("pullInput").value.trim();
  if (!name) return;
  const logEl = document.getElementById("pullLog");
  logEl.style.display = "block";
  logEl.textContent = `Pulling ${name}...\n`;
  const res = await fetch("/api/pull", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ model: name }),
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop();
    for (const ln of lines) {
      if (!ln.trim()) continue;
      try {
        const obj = JSON.parse(ln);
        const pct = (obj.total && obj.completed) ? ` (${Math.round(obj.completed / obj.total * 100)}%)` : "";
        logEl.textContent = `${obj.status || obj.error || ln}${pct}`;
      } catch {
        logEl.textContent = ln;
      }
    }
  }
  refreshAll();
}

async function runTest() {
  const model = document.getElementById("testModel").value;
  const prompt = document.getElementById("promptInput").value.trim();
  if (!model || !prompt) return;
  const opts = getLoadOpts();
  const temperature = parseFloat(document.getElementById("tempInput").value || "0.7");
  document.getElementById("testOutput").textContent = "Generating...";
  document.getElementById("testStats").textContent = "";

  const res = await fetch("/api/test", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ model, prompt, temperature, ...opts }),
  });
  const d = await res.json();
  if (!res.ok) {
    document.getElementById("testOutput").textContent = `Error: ${d.detail}`;
    return;
  }
  document.getElementById("testOutput").textContent = d.response;
  document.getElementById("testStats").textContent =
    `Speed: ${d.tokens_per_sec} tok/s | Eval tokens: ${d.eval_count} | Total: ${d.total_duration_ms} ms`;
}

document.getElementById("testModel").addEventListener("change", e => renderApiInfo(e.target.value));
refreshAll();
setInterval(refreshAll, 5000);
</script>
</body>
</html>
