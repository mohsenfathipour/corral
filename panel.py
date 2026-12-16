import json
import os
import shutil
import socketserver
import subprocess
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
HOST = "0.0.0.0"
PORT = int(os.environ.get("PANEL_PORT", "8070"))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

_prev_cpu = None


def ollama_req(method, path, payload=None, timeout=120):
    url = OLLAMA_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def read_cpu_pct():
    global _prev_cpu
    try:
        with open("/proc/stat", "r") as f:
            parts = f.readline().split()[1:]
        vals = [int(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        cur = (idle, total)
        if _prev_cpu is None:
            _prev_cpu = cur
            time.sleep(0.08)
            with open("/proc/stat", "r") as f:
                parts2 = f.readline().split()[1:]
            vals2 = [int(x) for x in parts2]
            idle2 = vals2[3] + (vals2[4] if len(vals2) > 4 else 0)
            total2 = sum(vals2)
            d_idle = idle2 - idle
            d_tot = total2 - total
            _prev_cpu = (idle2, total2)
        else:
            d_idle = cur[0] - _prev_cpu[0]
            d_tot = cur[1] - _prev_cpu[1]
            _prev_cpu = cur
        if d_tot <= 0:
            return 0.0
        return round((1.0 - (float(d_idle) / float(d_tot))) * 100.0, 1)
    except Exception:
        return 0.0


def read_mem_info():
    info = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    k = parts[0].strip()
                    v_kb = int(parts[1].strip().split()[0])
                    info[k] = v_kb * 1024
    except Exception:
        pass
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    used = max(0, total - avail)
    return total, used, avail


def read_gpu_info():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8", errors="ignore").strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        cols = [c.strip() for c in first_line.split(",")]
        if len(cols) >= 5:
            return {
                "name": cols[0],
                "vram_used_mb": float(cols[1]),
                "vram_total_mb": float(cols[2]),
                "util_pct": float(cols[3]),
                "temp_c": float(cols[4]),
            }
    except Exception:
        return None
    return None


def get_system_stats():
    cpu_pct = read_cpu_pct()
    load_1m = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0.0
    cpu_cores = os.cpu_count() or 0
    ram_tot, ram_used, ram_avail = read_mem_info()
    du = shutil.disk_usage("/")
    gpu = read_gpu_info()
    return {
        "gpu": gpu,
        "cpu_pct": cpu_pct,
        "load_1m": load_1m,
        "cpu_cores": cpu_cores,
        "ram_total_bytes": ram_tot,
        "ram_used_bytes": ram_used,
        "ram_avail_bytes": ram_avail,
        "disk_total_bytes": du.total,
        "disk_used_bytes": du.used,
        "disk_free_bytes": du.free,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        return

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        return json.loads(body or "{}")

    def do_GET(self):
        if self.path == "/":
            html_path = os.path.join(BASE_DIR, "index.html")
            with open(html_path, "rb") as f:
                raw = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            try:
                tags = ollama_req("GET", "/api/tags", timeout=30)
                ps = ollama_req("GET", "/api/ps", timeout=30)
                self._send_json(200, {
                    "ollama_url": OLLAMA_URL,
                    "models": tags.get("models", []),
                    "loaded": ps.get("models", []),
                })
            except Exception as e:
                self._send_json(502, {"detail": str(e)})
        elif self.path == "/api/system":
            try:
                self._send_json(200, get_system_stats())
            except Exception as e:
                self._send_json(500, {"detail": str(e)})
        else:
            self._send_json(404, {"detail": "Not found"})

    def do_POST(self):
        try:
            data = self._read_json()
            if self.path == "/api/load":
                body = {"model": data["model"], "prompt": "", "keep_alive": data.get("keep_alive", "30m")}
                if data.get("num_ctx"):
                    body["options"] = {"num_ctx": int(data["num_ctx"])}
                res = ollama_req("POST", "/api/generate", body, timeout=300)
                self._send_json(200, {"ok": True, "result": res})
            elif self.path == "/api/unload":
                body = {"model": data["model"], "prompt": "", "keep_alive": 0}
                res = ollama_req("POST", "/api/generate", body, timeout=60)
                self._send_json(200, {"ok": True, "result": res})
            elif self.path == "/api/delete":
                res = ollama_req("DELETE", "/api/delete", {"model": data["model"]}, timeout=60)
                self._send_json(200, {"ok": True, "result": res})
            elif self.path == "/api/pull":
                res = ollama_req("POST", "/api/pull", {"model": data["model"], "stream": False}, timeout=1800)
                self._send_json(200, res)
            elif self.path == "/api/test":
                opts = {"temperature": float(data.get("temperature", 0.7))}
                if data.get("num_ctx"):
                    opts["num_ctx"] = int(data["num_ctx"])
                body = {
                    "model": data["model"],
                    "prompt": data["prompt"],
                    "stream": False,
                    "keep_alive": data.get("keep_alive", "30m"),
                    "options": opts,
                }
                res = ollama_req("POST", "/api/generate", body, timeout=300)
                ev_cnt = res.get("eval_count") or 0
                ev_dur = res.get("eval_duration") or 0
                tok_sec = round(ev_cnt / (ev_dur / 1e9), 2) if ev_dur > 0 else 0
                self._send_json(200, {
                    "response": res.get("response", ""),
                    "eval_count": ev_cnt,
                    "total_duration_ms": round((res.get("total_duration") or 0) / 1e6, 1),
                    "tokens_per_sec": tok_sec,
                })
            elif self.path == "/api/chat":
                opts = {"temperature": float(data.get("temperature", 0.7))}
                if data.get("num_ctx"):
                    opts["num_ctx"] = int(data["num_ctx"])
                body = {
                    "model": data["model"],
                    "messages": data.get("messages", []),
                    "stream": False,
                    "keep_alive": data.get("keep_alive", "30m"),
                    "options": opts,
                }
                res = ollama_req("POST", "/api/chat", body, timeout=300)
                msg = res.get("message") or {}
                ev_cnt = res.get("eval_count") or 0
                ev_dur = res.get("eval_duration") or 0
                tok_sec = round(ev_cnt / (ev_dur / 1e9), 2) if ev_dur > 0 else 0
                self._send_json(200, {
                    "response": msg.get("content", ""),
                    "eval_count": ev_cnt,
                    "total_duration_ms": round((res.get("total_duration") or 0) / 1e6, 1),
                    "tokens_per_sec": tok_sec,
                })
            else:
                self._send_json(404, {"detail": "Not found"})
        except urllib.error.HTTPError as e:
            self._send_json(e.code, {"detail": e.read().decode("utf-8", errors="ignore") or str(e)})
        except Exception as e:
            self._send_json(500, {"detail": str(e)})


class ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    srv = ThreadedHTTPServer((HOST, PORT), Handler)
    print("Serving Ollama Studio Panel on http://{}:{}".format(HOST, PORT), flush=True)
    srv.serve_forever()
