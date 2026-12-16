import base64
import collections
import hmac
import json
import os
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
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
OLLAMA_SERVICE = os.environ.get("OLLAMA_SERVICE", "ollama")
HOST = os.environ.get("PANEL_HOST", "0.0.0.0")
PORT = int(os.environ.get("PANEL_PORT", "8070"))
PANEL_USER = os.environ.get("PANEL_USER", "admin")
PANEL_PASSWORD = os.environ.get("PANEL_PASSWORD", "")

STREAM_PATHS = {
    "/api/stream/chat": ("/api/chat", 3600),
    "/api/stream/generate": ("/api/generate", 3600),
    "/api/stream/pull": ("/api/pull", 7200),
}
TRYIT_PREFIXES = ("/api/", "/v1/")
TRYIT_MAX_BYTES = 2 * 1024 * 1024

REQ_LOG_PATH = os.path.join(BASE_DIR, "requests.jsonl")
REQ_LOG_KEEP = 1000
REQ_LOG = collections.deque(maxlen=REQ_LOG_KEEP)
REQ_LOCK = threading.Lock()
REQ_SEQ = [0]

# /api/tags makes Ollama re-scan manifests and log warnings, so it is cached between pulls and deletes.
CACHE = {"tags": None, "tags_at": 0.0, "version": None, "version_at": 0.0}
TAGS_TTL = 15.0
VERSION_TTL = 300.0

_prev_cpu = None


def ollama_req(method, path, payload=None, timeout=120):
    url = OLLAMA_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def get_tags(fresh=False):
    now = time.time()
    if fresh or CACHE["tags"] is None or now - CACHE["tags_at"] > TAGS_TTL:
        CACHE["tags"] = ollama_req("GET", "/api/tags", timeout=30).get("models", [])
        CACHE["tags_at"] = now
    return CACHE["tags"]


def get_version():
    now = time.time()
    if CACHE["version"] is None or now - CACHE["version_at"] > VERSION_TTL:
        try:
            CACHE["version"] = ollama_req("GET", "/api/version", timeout=5).get("version")
        except Exception:
            CACHE["version"] = None
        CACHE["version_at"] = now
    return CACHE["version"]


def invalidate_tags():
    CACHE["tags_at"] = 0.0


# ---------------- request log ----------------

def load_request_log():
    if not os.path.isfile(REQ_LOG_PATH):
        return
    try:
        with open(REQ_LOG_PATH, "r") as f:
            lines = f.readlines()[-REQ_LOG_KEEP:]
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            REQ_LOG.append(entry)
            REQ_SEQ[0] = max(REQ_SEQ[0], int(entry.get("id", 0)))
        with open(REQ_LOG_PATH, "w") as f:
            f.writelines(lines)
    except OSError as e:
        print("WARNING: cannot read request log: {}".format(e), file=sys.stderr, flush=True)


def record_request(entry):
    with REQ_LOCK:
        REQ_SEQ[0] += 1
        entry["id"] = REQ_SEQ[0]
        entry.setdefault("time", time.time())
        REQ_LOG.append(entry)
        try:
            with open(REQ_LOG_PATH, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError as e:
            print("WARNING: cannot write request log: {}".format(e), file=sys.stderr, flush=True)


def stats_from_final(obj):
    """Token counts and speed from the last object Ollama returns."""
    ev_cnt = obj.get("eval_count") or 0
    ev_dur = obj.get("eval_duration") or 0
    return {
        "prompt_tokens": obj.get("prompt_eval_count"),
        "eval_tokens": ev_cnt,
        "tps": round(ev_cnt / (ev_dur / 1e9), 2) if ev_dur > 0 else None,
        "total_ms": round((obj.get("total_duration") or 0) / 1e6, 1) or None,
        "load_ms": round((obj.get("load_duration") or 0) / 1e6, 1) or None,
    }


# ---------------- ollama service log ----------------

def read_journal(cursor=None, lines=400):
    cmd = ["journalctl", "-u", OLLAMA_SERVICE, "-o", "json", "--no-pager"]
    if cursor:
        cmd += ["--after-cursor", cursor, "-n", "2000"]
    else:
        cmd += ["-n", str(max(1, min(int(lines), 5000)))]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore").strip() or "journalctl failed")
    out = []
    last = cursor
    for raw in proc.stdout.splitlines():
        try:
            rec = json.loads(raw.decode("utf-8", errors="ignore"))
        except ValueError:
            continue
        msg = rec.get("MESSAGE", "")
        if isinstance(msg, list):
            msg = bytes(msg).decode("utf-8", errors="ignore")
        last = rec.get("__CURSOR", last)
        try:
            ts = int(rec.get("__REALTIME_TIMESTAMP", "0")) / 1e6
        except ValueError:
            ts = 0
        out.append({"t": ts, "msg": msg, "pri": rec.get("PRIORITY")})
    return {"cursor": last, "lines": out}


# ---------------- system stats ----------------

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

    def _query(self):
        return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))

    def _path(self):
        return urllib.parse.urlsplit(self.path).path

    def _base_entry(self, model, endpoint):
        return {
            "model": model,
            "endpoint": endpoint,
            "source": self.headers.get("X-Panel-Source", "panel"),
            "client": self.client_address[0],
        }

    def do_GET(self):
        if not self._require_auth():
            return
        path = self._path()
        q = self._query()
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
                ps = ollama_req("GET", "/api/ps", timeout=30)
                self._send_json(200, {
                    "ollama_url": OLLAMA_URL,
                    "version": get_version(),
                    "models": get_tags(fresh=q.get("fresh") == "1"),
                    "loaded": ps.get("models", []),
                })
            except Exception as e:
                self._send_json(502, {"detail": "Cannot reach Ollama at {}: {}".format(OLLAMA_URL, e)})
        elif path == "/api/system":
            try:
                self._send_json(200, get_system_stats())
            except Exception as e:
                self._send_json(500, {"detail": str(e)})
        elif path == "/api/logs":
            try:
                self._send_json(200, read_journal(q.get("cursor"), q.get("lines", "400")))
            except Exception as e:
                self._send_json(500, {"detail": "Cannot read the {} service log: {}".format(OLLAMA_SERVICE, e)})
        elif path == "/api/requests":
            after = int(q.get("after", "0") or 0)
            model = q.get("model")
            with REQ_LOCK:
                items = [e for e in REQ_LOG if e.get("id", 0) > after and (not model or e.get("model") == model)]
            self._send_json(200, {"items": items[-500:]})
        else:
            self._send_json(404, {"detail": "Not found"})

    def _stream(self, upstream_path, payload, timeout, entry):
        """Proxy an Ollama NDJSON stream to the browser line by line, then record the request."""
        payload["stream"] = True
        started = time.time()
        req = urllib.request.Request(
            OLLAMA_URL + upstream_path,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore") or str(e)
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            entry.update({"status": "error", "error": detail, "http_status": e.code,
                          "total_ms": round((time.time() - started) * 1000, 1)})
            record_request(entry)
            self._send_json(e.code, {"detail": detail})
            return
        final = None
        status = "ok"
        error = None
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for line in resp:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line.decode("utf-8"))
                    if obj.get("error"):
                        status, error = "error", obj["error"]
                    elif obj.get("done"):
                        final = obj
                except ValueError:
                    pass
                self.wfile.write(line if line.endswith(b"\n") else line + b"\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            status = "cancelled"
        finally:
            resp.close()
            if final:
                entry.update(stats_from_final(final))
            if not entry.get("total_ms"):
                entry["total_ms"] = round((time.time() - started) * 1000, 1)
            entry["status"] = status
            if error:
                entry["error"] = error
            record_request(entry)
            if upstream_path == "/api/pull":
                invalidate_tags()

    def _tryit(self, data, entry):
        method = str(data.get("method", "POST")).upper()
        path = str(data.get("path", ""))
        if method not in ("GET", "POST", "DELETE") or not path.startswith(TRYIT_PREFIXES):
            self._send_json(400, {"detail": "Only GET, POST or DELETE on /api/... or /v1/... paths are allowed."})
            return
        body = data.get("body")
        raw_body = None
        if method != "GET" and body not in (None, ""):
            raw_body = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
            try:
                entry["model"] = json.loads(raw_body.decode("utf-8")).get("model")
            except (ValueError, AttributeError):
                pass
        req = urllib.request.Request(OLLAMA_URL + path, data=raw_body, method=method,
                                     headers={"Content-Type": "application/json"} if raw_body else {})
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                code = resp.status
                ctype = resp.headers.get("Content-Type", "")
                text = resp.read(TRYIT_MAX_BYTES + 1)
        except urllib.error.HTTPError as e:
            code = e.code
            ctype = e.headers.get("Content-Type", "") if e.headers else ""
            text = e.read(TRYIT_MAX_BYTES + 1)
        ms = round((time.time() - started) * 1000, 1)
        truncated = len(text) > TRYIT_MAX_BYTES
        text = text[:TRYIT_MAX_BYTES].decode("utf-8", errors="replace")
        entry["endpoint"] = path
        entry["status"] = "ok" if code < 400 else "error"
        entry["http_status"] = code
        entry["total_ms"] = ms
        try:
            last = json.loads(text.strip().splitlines()[-1]) if text.strip() else {}
            if isinstance(last, dict):
                if last.get("done"):
                    entry.update(stats_from_final(last))
                    entry["total_ms"] = ms
                usage = last.get("usage") or {}
                if usage:
                    entry["prompt_tokens"] = usage.get("prompt_tokens")
                    entry["eval_tokens"] = usage.get("completion_tokens")
        except ValueError:
            pass
        record_request(entry)
        self._send_json(200, {"status": code, "content_type": ctype, "body": text, "ms": ms, "truncated": truncated})

    def do_POST(self):
        if not self._require_auth():
            return
        path = self._path()
        try:
            data = self._read_json()
            if path in STREAM_PATHS:
                upstream, timeout = STREAM_PATHS[path]
                self._stream(upstream, data, timeout, self._base_entry(data.get("model"), upstream))
            elif path == "/api/tryit":
                self._tryit(data, self._base_entry(None, data.get("path")))
            elif path == "/api/load":
                body = {"model": data["model"], "keep_alive": data.get("keep_alive", "30m")}
                if data.get("num_ctx"):
                    body["options"] = {"num_ctx": int(data["num_ctx"])}
                entry = self._base_entry(data["model"], "load")
                started = time.time()
                try:
                    res = ollama_req("POST", "/api/generate", body, timeout=600)
                except Exception as e:
                    entry.update({"status": "error", "error": str(e), "total_ms": round((time.time() - started) * 1000, 1)})
                    record_request(entry)
                    raise
                load_ms = round((res.get("load_duration") or 0) / 1e6)
                entry.update({"status": "ok", "load_ms": load_ms, "total_ms": round((time.time() - started) * 1000, 1),
                              "num_ctx": body.get("options", {}).get("num_ctx")})
                record_request(entry)
                self._send_json(200, {"ok": True, "load_duration_ms": load_ms})
            elif path == "/api/unload":
                ollama_req("POST", "/api/generate", {"model": data["model"], "keep_alive": 0}, timeout=60)
                entry = self._base_entry(data["model"], "unload")
                entry["status"] = "ok"
                record_request(entry)
                self._send_json(200, {"ok": True})
            elif path == "/api/delete":
                ollama_req("DELETE", "/api/delete", {"model": data["model"]}, timeout=60)
                invalidate_tags()
                entry = self._base_entry(data["model"], "delete")
                entry["status"] = "ok"
                record_request(entry)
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
    load_request_log()
    srv = ThreadedHTTPServer((HOST, PORT), Handler)
    print("Serving Ollama Studio on http://{}:{} (Ollama: {})".format(HOST, PORT, OLLAMA_URL), flush=True)
    if not PANEL_PASSWORD:
        print("WARNING: PANEL_PASSWORD is not set; the panel has no login.", file=sys.stderr, flush=True)
    srv.serve_forever()
