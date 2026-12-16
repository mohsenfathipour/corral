import base64
import hmac
import json
import os
import shutil
import socketserver
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_env_file(path):
    """Read KEY=VALUE lines into os.environ without overriding values already set."""
    if not os.path.isfile(path):
        return
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_env_file(os.path.join(BASE_DIR, ".env"))

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
HOST = os.environ.get("PANEL_HOST", "0.0.0.0")
PORT = int(os.environ.get("PANEL_PORT", "8070"))
PANEL_USER = os.environ.get("PANEL_USER", "admin")
PANEL_PASSWORD = os.environ.get("PANEL_PASSWORD", "")

STREAM_PATHS = {
    "/api/stream/chat": ("/api/chat", 3600),
    "/api/stream/generate": ("/api/generate", 3600),
    "/api/stream/pull": ("/api/pull", 7200),
}

_prev_cpu = None


def ollama_req(method, path, payload=None, timeout=120):
    url = OLLAMA_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _cpu_sample():
    with open("/proc/stat", "r") as f:
        vals = [int(x) for x in f.readline().split()[1:]]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return idle, sum(vals)


def read_cpu_pct():
    global _prev_cpu
    try:
        cur = _cpu_sample()
        if _prev_cpu is None:
            time.sleep(0.1)
            prev, cur = cur, _cpu_sample()
        else:
            prev = _prev_cpu
        _prev_cpu = cur
        d_idle = cur[0] - prev[0]
        d_tot = cur[1] - prev[1]
        if d_tot <= 0:
            return 0.0
        return round((1.0 - float(d_idle) / float(d_tot)) * 100.0, 1)
    except Exception:
        return 0.0


def read_mem_info():
    info = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    info[parts[0].strip()] = int(parts[1].strip().split()[0]) * 1024
    except Exception:
        pass
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    return total, max(0, total - avail), avail


def read_gpus():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8", errors="ignore").strip()
    except Exception:
        return []

    def num(v):
        try:
            return float(v)
        except ValueError:
            return None

    gpus = []
    for line in out.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 6:
            continue
        gpus.append({
            "index": cols[0],
            "name": cols[1],
            "vram_used_mb": num(cols[2]),
            "vram_total_mb": num(cols[3]),
            "util_pct": num(cols[4]),
            "temp_c": num(cols[5]),
            "power_w": num(cols[6]) if len(cols) > 6 else None,
            "power_limit_w": num(cols[7]) if len(cols) > 7 else None,
        })
    return gpus


def get_system_stats():
    ram_tot, ram_used, ram_avail = read_mem_info()
    du = shutil.disk_usage("/")
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "gpus": read_gpus(),
        "cpu_pct": read_cpu_pct(),
        "load": [round(x, 2) for x in load],
        "cpu_cores": os.cpu_count() or 0,
        "ram_total_bytes": ram_tot,
        "ram_used_bytes": ram_used,
        "ram_avail_bytes": ram_avail,
        "disk_total_bytes": du.total,
        "disk_used_bytes": du.used,
        "disk_free_bytes": du.free,
        "time": time.time(),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        return

    def _authorized(self):
        if not PANEL_PASSWORD:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            user, _, pwd = base64.b64decode(header[6:]).decode("utf-8").partition(":")
        except Exception:
            return False
        user_ok = hmac.compare_digest(user.encode("utf-8"), PANEL_USER.encode("utf-8"))
        pwd_ok = hmac.compare_digest(pwd.encode("utf-8"), PANEL_PASSWORD.encode("utf-8"))
        return user_ok and pwd_ok

    def _require_auth(self):
        if self._authorized():
            return True
        raw = b'{"detail": "Authentication required"}'
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Ollama Studio"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        return False

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        return json.loads(body or "{}")

    def _path(self):
        return self.path.split("?", 1)[0]

    def do_GET(self):
        if not self._require_auth():
            return
        path = self._path()
        if path in ("/", "/index.html"):
            with open(os.path.join(BASE_DIR, "index.html"), "rb") as f:
                raw = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
        elif path == "/api/status":
            try:
                tags = ollama_req("GET", "/api/tags", timeout=30)
                ps = ollama_req("GET", "/api/ps", timeout=30)
                try:
                    version = ollama_req("GET", "/api/version", timeout=5).get("version")
                except Exception:
                    version = None
                self._send_json(200, {
                    "ollama_url": OLLAMA_URL,
                    "version": version,
                    "models": tags.get("models", []),
                    "loaded": ps.get("models", []),
                })
            except Exception as e:
                self._send_json(502, {"detail": "Cannot reach Ollama at {}: {}".format(OLLAMA_URL, e)})
        elif path == "/api/system":
            try:
                self._send_json(200, get_system_stats())
            except Exception as e:
                self._send_json(500, {"detail": str(e)})
        else:
            self._send_json(404, {"detail": "Not found"})

    def _stream(self, upstream_path, payload, timeout):
        """Proxy an Ollama NDJSON stream to the browser line by line."""
        payload["stream"] = True
        req = urllib.request.Request(
            OLLAMA_URL + upstream_path,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=timeout)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for line in resp:
                if not line.strip():
                    continue
                self.wfile.write(line if line.endswith(b"\n") else line + b"\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            resp.close()

    def do_POST(self):
        if not self._require_auth():
            return
        path = self._path()
        try:
            data = self._read_json()
            if path in STREAM_PATHS:
                upstream, timeout = STREAM_PATHS[path]
                self._stream(upstream, data, timeout)
            elif path == "/api/load":
                body = {"model": data["model"], "keep_alive": data.get("keep_alive", "30m")}
                if data.get("num_ctx"):
                    body["options"] = {"num_ctx": int(data["num_ctx"])}
                res = ollama_req("POST", "/api/generate", body, timeout=600)
                self._send_json(200, {"ok": True, "load_duration_ms": round((res.get("load_duration") or 0) / 1e6)})
            elif path == "/api/unload":
                ollama_req("POST", "/api/generate", {"model": data["model"], "keep_alive": 0}, timeout=60)
                self._send_json(200, {"ok": True})
            elif path == "/api/delete":
                ollama_req("DELETE", "/api/delete", {"model": data["model"]}, timeout=60)
                self._send_json(200, {"ok": True})
            elif path == "/api/show":
                self._send_json(200, ollama_req("POST", "/api/show", {"model": data["model"]}, timeout=30))
            else:
                self._send_json(404, {"detail": "Not found"})
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore") or str(e)
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            self._send_json(e.code, {"detail": detail})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self._send_json(500, {"detail": str(e)})


class ThreadedHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    srv = ThreadedHTTPServer((HOST, PORT), Handler)
    print("Serving Ollama Studio on http://{}:{} (Ollama: {})".format(HOST, PORT, OLLAMA_URL), flush=True)
    if not PANEL_PASSWORD:
        print("WARNING: PANEL_PASSWORD is not set; the panel has no login.", file=sys.stderr, flush=True)
    srv.serve_forever()
