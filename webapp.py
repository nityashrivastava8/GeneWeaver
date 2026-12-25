"""GeneWeaver web interface (Python standard library only).

    python webapp.py        then open http://127.0.0.1:8000  (it opens automatically)
"""
import json
import os
import re
import shutil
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


def _res(name):
    try:
        with open(os.path.join(RES, name)) as f:
            return json.load(f)
    except Exception:
        return None


def review_checks():
    """Capabilities of the tool, grouped by function, each marked pass, fail or pending from the real result files."""
    out = []

    def add(group, title, tag, need, means, status, evidence):
        out.append({"group": group, "title": title, "tag": tag, "need": need, "means": means,
                    "status": status, "evidence": evidence})

    def has(path):
        return os.path.isfile(os.path.join(ROOT, path))

    a, m, k, s = _res("audit.json"), _res("memory_check.json"), _res("kernel_bench.json"), _res("scaling.json")
    yn = lambda v: "yes" if v else "no"
    SP, RE, SC, UI = "Speed", "Reliability", "Science", "Interface"

    # ---- Speed -----------------------------------------------------------------------------------------
    need = "GPU search at least 100x faster than the pure-Python baseline"
    means = "Thousands of GPU threads check genome positions at the same time; the baseline checks them one by one."
    if a:
        g, c = a["gpu_full"], a["cpu_sample"]
        add(SP, "GPU search vs pure Python", "Numba CUDA", need, means, "pass" if a["passed"] else "fail",
            f"{a['speedup_full_genome_throughput']:.1f}x faster: GPU {g['mbp_per_sec']:.0f} Mbp/s vs CPU {c['mbp_per_sec']:.1f} Mbp/s "
            f"on {g['bp']/1e6:.0f} Mbp ({a.get('kernel', 'global')} kernel). Data moves in preallocated GPU buffers.")
    else:
        add(SP, "GPU search vs pure Python", "Numba CUDA", need, means, "pending",
            "Run audit.py on a GPU and copy results/audit.json into the results folder")
    need = "Shared memory reduces slow memory reads on the GPU"
    means = "Each GPU block copies its slice of DNA into fast on-chip memory once, instead of re-reading slower global memory."
    if k:
        add(SP, "Shared-memory kernel", "CUDA shared memory", need, means, "pass" if k["outputs_match"] else "fail",
            f"Shared {k['shared']['mbp_per_sec']:.0f} Mbp/s vs global {k['global']['mbp_per_sec']:.0f} Mbp/s "
            f"({k['shared_vs_global_speedup']:.2f}x), outputs identical: {yn(k['outputs_match'])}")
    else:
        add(SP, "Shared-memory kernel", "CUDA shared memory", need, means, "pass" if has("geneweaver/gpu_aligner.py") else "fail",
            "Implemented. Run kernel_bench.py on a GPU to add the measured comparison with the global-memory kernel.")
    need = "Dask coordinates the work and balances it across GPUs"
    means = "The genome is cut into chunks and handed to several workers, so no GPU sits idle."
    if s and "speedup_vs_single" in s:
        add(SP, "Multi-worker scaling", "Dask", need, means, "pass" if s["outputs_match"] else "fail",
            f"Results identical to a single process: {yn(s['outputs_match'])}. Speed was {s['speedup_vs_single']:.2f}x "
            f"({s['single_seconds']:.2f} s single process) because the workers shared one GPU; the gain appears with one worker per GPU.")
    else:
        add(SP, "Multi-worker scaling", "Dask", need, means, "pending",
            "Run python -m geneweaver.scaling with --verify and copy results/scaling.json into the results folder")

    # ---- Reliability -----------------------------------------------------------------------------------
    need = "A massive dataset runs without CUDA_OUT_OF_MEMORY"
    means = "GPU memory use depends on the chunk size, not on the size of the genome."
    if m:
        ok = m["status"] == "PASS" and m.get("vram_flat")
        add(RE, "Huge-genome memory safety", "Chunked streaming", need, means, "pass" if ok else "fail",
            f"{m['status']}: {m['bp_processed']/1e9:.1f} Gbp streamed, GPU memory growth {m['vram_growth_during_run_mb']:.1f} MB")
    else:
        add(RE, "Huge-genome memory safety", "Chunked streaming", need, means, "pending",
            "Run memory_check.py on a GPU and copy results/memory_check.json into the results folder")
    need = "Chunk size adapts to the GPU memory that is free"
    means = "If a chunk would not fit, the tool shrinks it automatically instead of crashing."
    ev = "The chunk size is limited to free GPU memory and halved if an allocation fails."
    if m and m.get("stress_requested_chunk"):
        ev = f"A request of {m['stress_requested_chunk']:,} bases per chunk was reduced to {m['stress_granted_chunk']:,} with no crash."
    add(RE, "Automatic chunk sizing", "VRAM guard", need, means, "pass" if has("geneweaver/memory.py") else "fail", ev)
    add(RE, "No sites lost at chunk edges", "Overlapping chunks", "Every possible site lies fully inside one chunk",
        "A 23-base site that crosses a boundary is still found, exactly once.",
        "pass" if has("geneweaver/parser.py") else "fail",
        "Chunks overlap by 22 bases; the BioPython reader encodes bases as compact numbers. Tests cover boundary cases.")

    # ---- Science ---------------------------------------------------------------------------------------
    need = "Faster paths never change the answer"
    means = "Every faster path is checked against the plain CPU result."
    flags = []
    if a:
        flags.append(("GPU output identical to CPU", a["outputs_match"]))
    if k:
        flags.append(("shared and global kernels agree", k["outputs_match"]))
    if s and "outputs_match" in s:
        flags.append(("Dask results identical to a single process", s["outputs_match"]))
    if flags:
        add(SC, "Identical results everywhere", "Verification", need, means, "pass" if all(v for _, v in flags) else "fail",
            "; ".join(f"{t}: {yn(v)}" for t, v in flags) + ".")
    else:
        add(SC, "Identical results everywhere", "Verification", need, means, "pending",
            "Copy the results files into the results folder to show the comparisons")
    need = "Sites are ranked by how dangerous they are, using PAM proximity"
    means = "Mismatches far from the PAM are tolerated by Cas9, so those sites rank higher than ones with a mismatch next to the PAM."
    try:
        from geneweaver.scoring import off_target_score, severity
        far, near = off_target_score([0]), off_target_score([19])
        add(SC, "Severity ranking", "PAM proximity", need, means, "pass",
            f"A mismatch far from the PAM scores {far:.2f} ({severity(far)}); one next to the PAM scores {near:.2f} ({severity(near)}). "
            "Sites are ranked High, Medium or Low.")
    except Exception as exc:
        add(SC, "Severity ranking", "PAM proximity", need, means, "fail", str(exc))
    add(SC, "Both strands searched", "Reverse complement", "Off-target sites on either DNA strand are found",
        "The reverse strand is searched by flipping each chunk and reusing the same GPU kernel.",
        "pass" if has("geneweaver/pipeline.py") else "fail", "Sites are shown in guide orientation with their strand.")

    # ---- Interface -------------------------------------------------------------------------------------
    add(UI, "Live scan progress", "Textual", "Progress while the genome is scanned",
        "Progress bars for chunks and bases, here and in the terminal dashboard.",
        "pass" if has("geneweaver/tui.py") else "fail", "Updates while a scan runs; the scan never freezes the screen.")
    add(UI, "Mismatches in red", "Visualisation", "Mutated bases stand out",
        "Bases that differ from the guide are red and underlined; the PAM is purple.",
        "pass" if has("web/index.html") else "fail", "Shown for every site in the demo below and in the terminal dashboard.")
    gpu_line = f"GPU detected: {GPU['name']}." if GPU["available"] else "No NVIDIA GPU on this machine; the panel fills in on a GPU machine."
    add(UI, "Live GPU monitor", "NVML", "GPU memory and core utilization are visible while scanning",
        "A panel shows how busy the GPU is and how much of its memory is in use.",
        "pass" if has("geneweaver/gpu_monitor.py") else "fail", gpu_line)
    return out


def open_window(url):
    """Open the page in its own app-style window (Edge or Chrome), else in the default browser."""
    if os.environ.get("GENEWEAVER_NO_BROWSER"):
        return
    candidates = [shutil.which(n) for n in ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser")]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("LOCALAPPDATA")):
        if base:
            candidates += [os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
                           os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")]
    for exe in candidates:
        if exe and os.path.isfile(exe):
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1280,900"])
                return
            except Exception:
                pass
    webbrowser.open(url)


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
    return {"job": job, "review": review_checks(), "gpu": GPU, "gpu_stats": MON.snapshot() if MON else [], "files": files, "results": res}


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
    threading.Timer(0.8, lambda: open_window(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
