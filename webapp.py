"""GeneWeaver web interface (Python standard library only).

    python webapp.py        then open http://127.0.0.1:8000  (it opens automatically)
"""
import json
import os
import re
import subprocess
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
os.makedirs(DATA, exist_ok=True)
os.makedirs(RES, exist_ok=True)
EXT = (".fa", ".fasta", ".fna")
LOCK = threading.Lock()
JOB = {"state": "idle", "action": "", "log": [], "hits": [], "stats": None,
       "progress": {"chunks": 0, "total_chunks": 0, "bp": 0, "total_bp": 0}}


def detect_gpu():
    try:
        from numba import cuda
        if cuda.is_available():
            name = cuda.get_current_device().name
            return {"available": True, "name": name.decode() if isinstance(name, bytes) else name}
    except Exception:
        pass
    return {"available": False, "name": ""}


GPU = {"available": False, "name": ""}   # filled in main() so Dask workers don't probe the GPU on import
MON = None


def log(msg):
    with LOCK:
        JOB["log"].append(str(msg))
        del JOB["log"][:-400]


def fasta_path(p):
    name = os.path.basename(str(p.get("file", "")))
    path = os.path.join(DATA, name)
    if not name.lower().endswith(EXT) or not os.path.isfile(path):
        raise ValueError("Choose a genome file first, or generate a mock genome.")
    return path


def guide_of(p):
    g = str(p.get("guide", "")).upper()
    if not re.fullmatch(r"[ACGT]{10,30}", g):
        raise ValueError("The guide must be 10 to 30 letters from A, C, G and T.")
    return g


def need_gpu():
    if not GPU["available"]:
        raise ValueError("No CUDA GPU found. This action needs an NVIDIA GPU (try Colab or Kaggle).")


def run_script(args):
    log("$ python " + " ".join(args))
    proc = subprocess.Popen([sys.executable, "-u"] + args, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout or []:
        log(line.rstrip())
    return proc.wait() == 0


def do_scan(p):
    from geneweaver.parser import PAM_LEN, count_chunks, sequence_lengths
    from geneweaver.pipeline import scan, top_sites
    path, guide = fasta_path(p), guide_of(p)
    k = max(0, min(6, int(p.get("k", 4))))
    chunk = max(100_000, int(p.get("chunk", 4_000_000)))
    backend = "gpu" if p.get("backend") == "gpu" else "cpu"
    strands = "both" if p.get("strands") == "both" else "+"
    kernel = "global" if p.get("kernel") == "global" else "shared"
    workers = max(1, min(16, int(p.get("workers", 1))))
    if backend == "gpu":
        need_gpu()
    lengths = sequence_lengths(path)
    with LOCK:
        JOB["progress"].update(total_chunks=count_chunks(lengths, chunk, len(guide) + PAM_LEN - 1),
                               total_bp=sum(lengths))
    log(f"Scanning {os.path.basename(path)} ({sum(lengths):,} bases) on the {backend.upper()}: "
        f"{kernel} kernel, strands {strands}, {workers} worker(s)")

    def progress(c, bp, h):
        with LOCK:
            JOB["progress"].update(chunks=c, bp=bp)

    if workers > 1:
        from geneweaver.scaling import scan_distributed
        hits, stats = scan_distributed(path, guide, k, chunk, backend, workers, strands, kernel, progress)
        for w, v in stats["per_worker"].items():
            log(f"worker {w} ({v['gpu']}): {v['chunks']} chunks, {v['bp']/1e6:.1f} Mbp, {v['seconds']:.2f}s")
    else:
        hits, stats = scan(path, guide, k, chunk, backend, progress, strands, kernel)
    rows = top_sites(path, hits, guide)
    stats.update(hits=len(hits), guide=guide, backend=backend)
    with LOCK:
        JOB["hits"], JOB["stats"] = rows, stats
    log(f"Done: {len(hits)} sites in {stats['seconds']:.2f}s ({stats['bp_per_sec']/1e6:.2f} Mbp/s end to end)")
    return True


def do_generate(p):
    size = max(1.0, min(500.0, float(p.get("size", 10))))
    return run_script(["generate_mock_genome.py", "--size-mbp", str(size), "--out", "data/mock_genome.fa",
                       "--chromosomes", str(max(2, int(size // 20)))])


def do_audit(p):
    need_gpu()
    path, guide = fasta_path(p), guide_of(p)
    return run_script(["audit.py", path, "--guide", guide, "--max-mismatches", str(int(p.get("k", 4))),
                       "--cpu-sample-mbp", str(float(p.get("sample", 5))),
                       "--kernel", "global" if p.get("kernel") == "global" else "shared"])


def do_memory(p):
    need_gpu()
    return run_script(["memory_check.py", "--synthetic-gbp", str(float(p.get("gbp", 1))), "--stress",
                       "--kernel", "global" if p.get("kernel") == "global" else "shared"])


def do_tests(p):
    return run_script(["-m", "pytest", "-q"])


ACTIONS = {"scan": do_scan, "generate": do_generate, "audit": do_audit, "memory": do_memory, "tests": do_tests}


def worker(action, p):
    try:
        ok = ACTIONS[action](p)
    except Exception as exc:
        log(f"Error: {exc}")
        log(traceback.format_exc(limit=3))
        ok = False
    with LOCK:
        JOB["state"] = "done" if ok else "error"


def start(action, p):
    with LOCK:
        if JOB["state"] == "running":
            return "A job is already running. Wait for it to finish."
        JOB.update(state="running", action=action, log=[], hits=[], stats=None,
                   progress={"chunks": 0, "total_chunks": 0, "bp": 0, "total_bp": 0})
    threading.Thread(target=worker, args=(action, p), daemon=True).start()
    return None


def status():
    with LOCK:
        job = {**JOB, "log": JOB["log"][-150:], "progress": dict(JOB["progress"])}
    res = {}
    for key, fn in (("audit", "audit.json"), ("memory", "memory_check.json"),
                    ("kernels", "kernel_bench.json"), ("scaling", "scaling.json")):
        try:
            with open(os.path.join(RES, fn)) as f:
                res[key] = json.load(f)
        except Exception:
            res[key] = None
    files = sorted(f for f in os.listdir(DATA) if f.lower().endswith(EXT))
    return {"job": job, "gpu": GPU, "gpu_stats": MON.snapshot() if MON else [], "files": files, "results": res}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, body, ctype="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            with open(os.path.join(ROOT, "web", "index.html"), "rb") as f:
                return self.reply(f.read(), "text/html; charset=utf-8")
        if path == "/api/status":
            return self.reply(status())
        self.reply({"error": "not found"}, code=404)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        if u.path == "/api/upload":
            name = os.path.basename(parse_qs(u.query).get("name", [""])[0])
            if not name.lower().endswith(EXT):
                return self.reply({"error": "Use a .fa, .fasta or .fna file."}, code=400)
            with open(os.path.join(DATA, name), "wb") as f:
                while n > 0:
                    buf = self.rfile.read(min(n, 1 << 20))
                    if not buf:
                        break
                    f.write(buf)
                    n -= len(buf)
            return self.reply({"ok": True})
        if u.path == "/api/run":
            req = json.loads(self.rfile.read(n) or b"{}")
            if req.get("action") not in ACTIONS:
                return self.reply({"error": "unknown action"}, code=400)
            err = start(req["action"], req.get("params", {}))
            return self.reply({"error": err}, code=409) if err else self.reply({"ok": True})
        self.reply({"error": "not found"}, code=404)


def main():
    global MON
    GPU.update(detect_gpu())
    from geneweaver.gpu_monitor import GpuMonitor
    MON = GpuMonitor()
    port = int(os.environ.get("PORT", 8000))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"GeneWeaver is running at {url}   (GPU: {GPU['name'] or 'not found'})   Press Ctrl+C to stop.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()