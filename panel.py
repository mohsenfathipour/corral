import base64
import collections
import hmac
import html
import json
import re
import os
import pwd
import shutil
import socket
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


OLLAMA_ENV_CACHE = [0.0, None]


def ollama_unit_env():
    """OLLAMA_* variables set on the Ollama systemd unit; {} when unreadable."""
    if time.time() - OLLAMA_ENV_CACHE[0] < 60 and OLLAMA_ENV_CACHE[1] is not None:
        return OLLAMA_ENV_CACHE[1]
    env = {}
    try:
        proc = subprocess.run(["systemctl", "show", OLLAMA_SERVICE, "--property=Environment"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5)
        for k, v in re.findall(r"\b(OLLAMA_[A-Z0-9_]+)=(\S*)", proc.stdout):
            env[k] = v
    except Exception:
        env = {}
    OLLAMA_ENV_CACHE[0], OLLAMA_ENV_CACHE[1] = time.time(), env
    return env


def ollama_max_loaded():
    v = ollama_unit_env().get("OLLAMA_MAX_LOADED_MODELS", "")
    return int(v) if v.isdigit() else None


def read_text(path):
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except Exception:
        return ""


def run_text(cmd, timeout=5):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout).decode("utf-8", errors="ignore")
    except Exception:
        return ""


SERVER_INFO_CACHE = [0.0, None]
MODELS_DIR_CACHE = [0.0, None]
REAL_FS = ("xfs", "ext4", "ext3", "ext2", "btrfs", "zfs", "vfat", "f2fs", "nfs", "nfs4", "cifs", "ntfs", "fuseblk")
VIRTUAL_NET = ("lo", "veth", "docker", "br-", "virbr", "cni", "flannel", "tun", "tap")


def get_server_info():
    if SERVER_INFO_CACHE[1] is not None and time.time() - SERVER_INFO_CACHE[0] < 300:
        info = dict(SERVER_INFO_CACHE[1])
    else:
        info = build_server_info()
        SERVER_INFO_CACHE[0], SERVER_INFO_CACHE[1] = time.time(), info
        info = dict(info)
    up = read_text("/proc/uptime").split()
    info["uptime_s"] = float(up[0]) if up else None
    return info


def get_models_dir():
    """Where Ollama saves models: OLLAMA_MODELS, else ~/.ollama/models of the unit's user."""
    models_dir = ollama_unit_env().get("OLLAMA_MODELS")
    if models_dir:
        return models_dir
    if MODELS_DIR_CACHE[1] is None or time.time() - MODELS_DIR_CACHE[0] > 300:
        user = run_text(["systemctl", "show", OLLAMA_SERVICE, "--property=User", "--value"]).strip() or "root"
        try:
            MODELS_DIR_CACHE[1] = os.path.join(pwd.getpwnam(user).pw_dir, ".ollama", "models")
        except KeyError:
            MODELS_DIR_CACHE[1] = "/usr/share/ollama/.ollama/models"
        MODELS_DIR_CACHE[0] = time.time()
    return MODELS_DIR_CACHE[1]


def list_disks(models_dir):
    disks, seen = [], set()
    for line in read_text("/proc/mounts").splitlines():
        p = line.split()
        if len(p) < 3 or p[2] not in REAL_FS or p[0] in seen:
            continue
        mnt = p[1].replace("\\040", " ")
        if mnt.startswith(("/var/lib/docker", "/snap", "/run")):
            continue
        seen.add(p[0])
        try:
            du = shutil.disk_usage(mnt)
        except Exception:
            continue
        disks.append({"mount": mnt, "device": p[0], "fs": p[2], "total": du.total, "used": du.used, "free": du.free})
    best = ""
    for d in disks:
        if (models_dir == d["mount"] or models_dir.startswith(d["mount"].rstrip("/") + "/")) and len(d["mount"]) > len(best):
            best = d["mount"]
    for d in disks:
        d["models"] = d["mount"] == best
    return disks


def build_server_info():
    osr = {}
    for line in read_text("/etc/os-release").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            osr[k] = v.strip().strip('"')
    un = os.uname()

    cpu = {"model": "", "threads": os.cpu_count() or 0}
    lscpu = {}
    for line in run_text(["lscpu"]).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            lscpu[k.strip()] = v.strip()
    cpu["model"] = lscpu.get("Model name") or next((l.split(":", 1)[1].strip() for l in read_text("/proc/cpuinfo").splitlines() if l.startswith("model name")), "")
    try:
        cpu["sockets"] = int(lscpu.get("Socket(s)", "0"))
        cpu["cores"] = int(lscpu.get("Core(s) per socket", "0")) * max(1, cpu["sockets"])
    except ValueError:
        pass
    try:
        cpu["max_mhz"] = float(lscpu.get("CPU max MHz", "")) or None
    except ValueError:
        cpu["max_mhz"] = None
    cpu["l3"] = lscpu.get("L3 cache", "")
    cpu["arch"] = un.machine

    mem = {}
    for line in read_text("/proc/meminfo").splitlines():
        parts = line.split(":")
        if len(parts) == 2 and parts[0] in ("MemTotal", "SwapTotal"):
            mem[parts[0]] = int(parts[1].split()[0]) * 1024

    gpus = []
    out = run_text(["nvidia-smi", "--query-gpu=index,name,driver_version,vbios_version,pcie.link.gen.max,pcie.link.width.max,memory.total,power.limit,clocks.max.sm,compute_cap",
                    "--format=csv,noheader,nounits"])
    cuda = ""
    m = re.search(r"CUDA Version:\s*([\d.]+)", run_text(["nvidia-smi"]))
    if m:
        cuda = m.group(1)
    for line in out.strip().splitlines():
        c = [x.strip() for x in line.split(",")]
        if len(c) >= 10:
            gpus.append({"index": c[0], "name": c[1], "driver": c[2], "vbios": c[3], "pcie": "Gen {} x{}".format(c[4], c[5]),
                         "vram_mb": c[6], "power_limit_w": c[7], "max_sm_mhz": c[8], "compute_cap": c[9], "cuda": cuda})

    models_dir = get_models_dir()
    disks = list_disks(models_dir)

    net = []
    for line in run_text(["ip", "-4", "-o", "addr"]).splitlines():
        p = line.split()
        if len(p) >= 4 and not p[1].startswith(VIRTUAL_NET):
            net.append({"iface": p[1], "addr": p[3]})

    return {
        "hostname": socket.gethostname(),
        "os": osr.get("PRETTY_NAME") or un.sysname,
        "kernel": un.release,
        "board": " ".join(x for x in (read_text("/sys/class/dmi/id/board_vendor"), read_text("/sys/class/dmi/id/board_name")) if x),
        "cpu": cpu,
        "ram_total_bytes": mem.get("MemTotal", 0),
        "swap_total_bytes": mem.get("SwapTotal", 0),
        "gpus": gpus,
        "disks": disks,
        "models_dir": models_dir,
        "net": net,
        "ollama_version": get_version(),
        "ollama_url": OLLAMA_URL,
        "ollama_env": ollama_unit_env(),
        "python": sys.version.split()[0],
    }


def get_system_stats():
    ram_tot, ram_used, ram_avail = read_mem_info()
    disks = list_disks(get_models_dir())
    md = next((d for d in disks if d["models"]), None) or next((d for d in disks if d["mount"] == "/"), None)
    if md is None:
        du = shutil.disk_usage("/")
        md = {"mount": "/", "total": du.total, "used": du.used, "free": du.free}
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "gpus": read_gpus(),
        "cpu_pct": read_cpu_pct(),
        "load": [round(x, 2) for x in load],
        "cpu_cores": os.cpu_count() or 0,
        "ram_total_bytes": ram_tot,
        "ram_used_bytes": ram_used,
        "ram_avail_bytes": ram_avail,
        "disk_mount": md["mount"],
        "disk_total_bytes": md["total"],
        "disk_used_bytes": md["used"],
        "disk_free_bytes": md["free"],
        "disks": disks,
        "max_loaded": ollama_max_loaded(),
        "time": time.time(),
    }


DISCOVER_TTL = 600.0
DISCOVER_CACHE = {}
DISCOVER_LOCK = threading.Lock()
WEB_UA = "corral-panel"


def fetch_web(url, accept="text/html", timeout=20, hx=False):
    key = url + ("|hx" if hx else "")
    with DISCOVER_LOCK:
        hit = DISCOVER_CACHE.get(key)
        if hit and time.time() - hit[0] < DISCOVER_TTL:
            return hit[1]
    headers = {"User-Agent": WEB_UA, "Accept": accept}
    if hx:
        headers["HX-Request"] = "true"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
    with DISCOVER_LOCK:
        if len(DISCOVER_CACHE) > 300:
            DISCOVER_CACHE.clear()
        DISCOVER_CACHE[key] = (time.time(), body)
    return body


def _strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def parse_ollama_search(page):
    out = []
    for li in re.findall(r"<li\b.*?</li>", page, re.S):
        m = re.search(r'href="/library/([^"?#]+)"', li)
        if not m:
            continue
        p = re.search(r"<p\b[^>]*>(.*?)</p>", li, re.S)
        badges = re.findall(r'<span\s+class="[^"]*rounded-md[^"]*(indigo|blue|cyan)[^"]*"[^>]*>([^<]+)</span>', li)
        dl = re.search(r'title="([\d,]+) downloads"', li)
        tags = re.search(r"<span\s*>(\d+) tags?</span>", li)
        upd = re.search(r'title="Updated ([^"]+)"', li)
        out.append({
            "name": m.group(1),
            "description": _strip_tags(p.group(1)) if p else "",
            "capabilities": [b[1].strip() for b in badges if b[0] == "indigo"],
            "sizes": [b[1].strip() for b in badges if b[0] == "blue"],
            "cloud": any(b[0] == "cyan" and b[1].strip() == "cloud" for b in badges),
            "downloads": int(dl.group(1).replace(",", "")) if dl else None,
            "tag_count": int(tags.group(1)) if tags else None,
            "updated": upd.group(1) if upd else "",
        })
    return out


def parse_ollama_tags(page, name):
    pat = re.compile(r'<a href="/library/(' + re.escape(name) + r':[^"]+)" class="md:hidden.*?font-mono">\s*([0-9a-f]+)\s*</span>(.*?)</a>', re.S)
    out, seen = [], set()
    for m in pat.finditer(page):
        if m.group(1) in seen:
            continue
        seen.add(m.group(1))
        parts = [re.sub(r"\s+", " ", x).strip() for x in _strip_tags(m.group(3)).split("•")]
        parts = [x for x in parts if x]
        out.append({
            "tag": m.group(1),
            "digest": m.group(2),
            "size": parts[0] if parts else "",
            "context": next((x.replace(" context window", "") for x in parts if "context" in x), ""),
            "input": next((x.replace(" input", "") for x in parts if x.endswith(" input")), ""),
            "updated": parts[-1] if len(parts) > 1 else "",
            "cloud": "cloud" in m.group(1).split(":", 1)[1],
        })
    return out


QUANT_RE = re.compile(r"(?i)[-._](I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_[A-Z0-9]+)*)$")
SPLIT_RE = re.compile(r"(?i)-\d{5}-of-(\d{5})$")


OLLAMA_SORTS = ("popular", "newest", "name", "context")
OLLAMA_SERVER_CAPS = ("local", "vision", "tools", "thinking", "embedding", "decision")
OLLAMA_CAPS = OLLAMA_SERVER_CAPS + ("audio",)
OLLAMA_PAGE = 20


def _updated_key(r):
    try:
        return time.mktime(time.strptime(r.get("updated", ""), "%B %d, %Y"))
    except ValueError:
        return 0


def ollama_search(q, sort, caps, page):
    """One page of ollama.com search. ollama.com returns nothing for a query combined with a
    sort, so with a query the sort is applied here to the returned page."""
    params = []
    if q:
        params.append(("q", q))
    elif sort != "popular":
        params.append(("o", sort))
    params += [("c", c) for c in caps if c in OLLAMA_SERVER_CAPS]
    results, raw, last = [], [], page
    # Filters ollama.com cannot apply (audio) can leave a page nearly empty, so read ahead a few pages.
    for last in range(page, page + 5):
        qs = params + ([("page", str(last))] if last > 1 else [])
        raw = parse_ollama_search(fetch_web("https://ollama.com/search?" + urllib.parse.urlencode(qs), hx=last > 1))
        results += [r for r in raw
                    if all(c in r["capabilities"] for c in caps if c != "local")
                    and ("local" not in caps or r["sizes"] or not r["cloud"])]
        if len(results) >= 10 or len(raw) < OLLAMA_PAGE:
            break
    note = ""
    if q and sort == "newest":
        results.sort(key=_updated_key, reverse=True)
    elif q and sort == "name":
        results.sort(key=lambda r: r["name"])
    elif q and sort == "context":
        note = "ollama.com cannot sort search results by context; showing them by popularity."
    return {"results": results, "has_more": len(raw) >= OLLAMA_PAGE, "note": note, "page": last}


HF_SORTS = {"trending": "trendingScore", "downloads": "downloads", "likes": "likes",
            "newest": "createdAt", "updated": "lastModified"}
HF_KINDS = {"text": "text-generation", "vision": "image-text-to-text", "audio": "audio-text-to-text",
            "embedding": "feature-extraction", "multimodal": "any-to-any"}
HF_PAGE, HF_MAX = 40, 200


def hf_search(q, sort="downloads", kind="", page=1):
    limit = min(HF_PAGE * page, HF_MAX)
    params = {"filter": "gguf", "sort": HF_SORTS.get(sort, "downloads"), "direction": "-1", "limit": str(limit)}
    if q:
        params["search"] = q
    if kind in HF_KINDS:
        params["pipeline_tag"] = HF_KINDS[kind]
    items = json.loads(fetch_web("https://huggingface.co/api/models?" + urllib.parse.urlencode(params), "application/json"))
    return {"results": _hf_items(items), "has_more": len(items) >= limit and limit < HF_MAX, "note": ""}


def _hf_items(items):
    return [{
        "name": it.get("id"),
        "downloads": it.get("downloads"),
        "likes": it.get("likes"),
        "updated": it.get("lastModified") or it.get("createdAt") or "",
        "pipeline": it.get("pipeline_tag") or "",
    } for it in items]


def hf_files(repo):
    if not re.match(r"^\w[\w.-]*/\w[\w.-]*$", repo or ""):
        raise ValueError("Bad repository name")
    d = json.loads(fetch_web("https://huggingface.co/api/models/{}?blobs=true".format(repo), "application/json"))
    quants, has_mmproj = collections.OrderedDict(), False
    for s in d.get("siblings", []):
        fn = s.get("rfilename", "")
        if not fn.lower().endswith(".gguf"):
            continue
        base = fn.rsplit("/", 1)[-1][:-5]
        if "mmproj" in base.lower():
            has_mmproj = True
            continue
        split = SPLIT_RE.search(base)
        if split:
            base = base[:split.start()]
        m = QUANT_RE.search(base)
        quant = m.group(1).upper() if m else base
        q = quants.setdefault(quant, {"quant": quant, "size_bytes": 0, "files": 0, "split": False, "named": bool(m)})
        q["size_bytes"] += s.get("size") or 0
        q["files"] += 1
        q["split"] = q["split"] or bool(split)
    # The HF registry accepts only a quantization name as the tag; a file without one is reachable only as
    # "latest", and only when it is the repo's single such file.
    unnamed = [q for q in quants.values() if not q["named"]]
    out = []
    for q in quants.values():
        q["tag"] = "hf.co/{}:{}".format(repo, q["quant"] if q["named"] else "latest")
        q["nopull"] = not q["named"] and len(unnamed) > 1
        out.append(q)
    out.sort(key=lambda x: x["size_bytes"])
    return {"tags": out, "vision": has_mmproj, "downloads": d.get("downloads"),
            "updated": d.get("lastModified", ""), "license": (d.get("cardData") or {}).get("license", "")}


PULLS = collections.OrderedDict()
PULL_LOCK = threading.Lock()
PULL_WAKE = threading.Event()
PULL_KEEP = 20


def _pull_public(p):
    return {k: v for k, v in p.items() if not k.startswith("_")}


def pull_list():
    with PULL_LOCK:
        return [_pull_public(p) for p in PULLS.values()]


def pull_enqueue(name, source, client):
    with PULL_LOCK:
        cur = PULLS.get(name)
        if cur and cur["state"] in ("queued", "running"):
            return False
        PULLS.pop(name, None)
        PULLS[name] = {"name": name, "state": "queued", "status": "waiting", "completed": 0, "total": 0, "speed": 0,
                       "error": None, "queued_at": time.time(), "started_at": None, "ended_at": None,
                       "_cancel": False, "_source": source, "_client": client}
        finished = [k for k, p in PULLS.items() if p["state"] not in ("queued", "running")]
        for k in finished[:max(0, len(finished) - PULL_KEEP)]:
            del PULLS[k]
    PULL_WAKE.set()
    return True


def pull_cancel(name):
    with PULL_LOCK:
        p = PULLS.get(name)
        if not p:
            return False
        if p["state"] == "queued":
            p.update({"state": "cancelled", "status": "cancelled", "ended_at": time.time()})
        elif p["state"] == "running":
            p["_cancel"] = True
        return True


def pull_clear():
    with PULL_LOCK:
        for k in [k for k, p in PULLS.items() if p["state"] not in ("queued", "running")]:
            del PULLS[k]


def _run_pull(p):
    name = p["name"]
    entry = {"model": name, "endpoint": "/api/pull", "source": p["_source"], "client": p["_client"]}
    started = time.time()
    with PULL_LOCK:
        p.update({"state": "running", "status": "starting", "started_at": started})
    layers, state, error = {}, "failed", None
    last_t, last_b = started, 0
    resp = None
    try:
        req = urllib.request.Request(OLLAMA_URL + "/api/pull", data=json.dumps({"model": name}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        resp = urllib.request.urlopen(req, timeout=7200)
        for raw in resp:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line.decode("utf-8"))
            if obj.get("error"):
                error = obj["error"]
                break
            if obj.get("digest") and obj.get("total"):
                layers[obj["digest"]] = (obj["total"], obj.get("completed") or 0)
            total = sum(t for t, _ in layers.values())
            done = sum(c for _, c in layers.values())
            now = time.time()
            with PULL_LOCK:
                if now - last_t >= 1.0:
                    p["speed"] = max(0, (done - last_b) / (now - last_t))
                    last_t, last_b = now, done
                p.update({"status": obj.get("status", ""), "completed": done, "total": total})
                cancel = p["_cancel"]
            if obj.get("status") == "success":
                state = "done"
                break
            if cancel:
                state = "cancelled"
                break
        else:
            error = error or "download stream ended before success"
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")
        try:
            error = json.loads(body).get("error", body)
        except ValueError:
            error = body or str(e)
    except Exception as e:
        error = str(e)
    finally:
        if resp is not None:
            resp.close()
    if state == "done":
        error = None
    ended = time.time()
    with PULL_LOCK:
        p.update({"state": state if not error else "failed", "error": error, "ended_at": ended, "speed": 0,
                  "status": "done" if state == "done" else ("cancelled" if state == "cancelled" else "failed")})
    invalidate_tags()
    entry.update({"status": {"done": "ok", "cancelled": "cancelled"}.get(p["state"], "error"), "error": error,
                  "total_ms": round((ended - started) * 1000, 1)})
    record_request(entry)


def pull_worker():
    while True:
        PULL_WAKE.wait(5)
        PULL_WAKE.clear()
        while True:
            with PULL_LOCK:
                nxt = next((p for p in PULLS.values() if p["state"] == "queued"), None)
            if not nxt:
                break
            try:
                _run_pull(nxt)
            except Exception as e:
                with PULL_LOCK:
                    nxt.update({"state": "failed", "error": str(e), "ended_at": time.time()})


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
        self.send_header("WWW-Authenticate", 'Basic realm="Corral"')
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
        elif path == "/api/server-info":
            try:
                self._send_json(200, get_server_info())
            except Exception as e:
                self._send_json(500, {"detail": str(e)})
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
        elif path == "/api/pulls":
            self._send_json(200, {"items": pull_list()})
        elif path == "/api/discover/search":
            source, term = q.get("source", "ollama"), q.get("q", "").strip()[:100]
            try:
                page = max(1, min(int(q.get("page", "1") or 1), 20))
                if source == "hf":
                    out = hf_search(term, q.get("sort", "downloads"), q.get("kind", ""), page)
                else:
                    sort = q.get("sort", "popular")
                    caps = [c for c in q.get("caps", "").split(",") if c in OLLAMA_CAPS]
                    out = ollama_search(term, sort if sort in OLLAMA_SORTS else "popular", caps, page)
                out.setdefault("page", page)
                out["source"] = source
                self._send_json(200, out)
            except Exception as e:
                self._send_json(502, {"detail": "Search failed ({}): {}".format("Hugging Face" if source == "hf" else "ollama.com", e)})
        elif path == "/api/discover/tags":
            source, name = q.get("source", "ollama"), q.get("name", "").strip()
            try:
                if source == "hf":
                    self._send_json(200, hf_files(name))
                else:
                    if not re.match(r"^\w[\w.-]*$", name):
                        raise ValueError("Bad model name")
                    tags = parse_ollama_tags(fetch_web("https://ollama.com/library/{}/tags".format(name)), name)
                    if not tags:
                        raise ValueError("no tags found on ollama.com (the page layout may have changed)")
                    self._send_json(200, {"tags": tags})
            except Exception as e:
                self._send_json(502, {"detail": "Cannot list versions of {}: {}".format(name, e)})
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
            elif path == "/api/pulls":
                name = str(data.get("model", "")).strip()
                if not name or len(name) > 200 or any(c.isspace() for c in name):
                    self._send_json(400, {"detail": "Give a model name such as qwen3:8b"})
                    return
                added = pull_enqueue(name, self.headers.get("X-Panel-Source", "download"), self.client_address[0])
                self._send_json(200 if added else 409, {"items": pull_list()} if added else {"detail": name + " is already downloading"})
            elif path == "/api/pulls/cancel":
                self._send_json(200 if pull_cancel(str(data.get("model", ""))) else 404, {"items": pull_list()})
            elif path == "/api/pulls/clear":
                pull_clear()
                self._send_json(200, {"items": pull_list()})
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
    threading.Thread(target=pull_worker, name="pull-worker", daemon=True).start()
    srv = ThreadedHTTPServer((HOST, PORT), Handler)
    print("Serving Corral on http://{}:{} (Ollama: {})".format(HOST, PORT, OLLAMA_URL), flush=True)
    if not PANEL_PASSWORD:
        print("WARNING: PANEL_PASSWORD is not set; the panel has no login.", file=sys.stderr, flush=True)
    srv.serve_forever()
