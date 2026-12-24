"""Worker-side code for Dask. Kept in its own module so worker state survives pickling."""
import time

from .parser import encode_sequence
from .pipeline import align_chunk

_STATE = {}


def init_worker(guide, max_mm, chunk_size, backend, kernel, n_gpus):
    """Run once per worker: pin it to a GPU and build its aligner with preallocated buffers."""
    from dask.distributed import get_worker
    name = get_worker().name
    idx = int(name) if str(name).lstrip("-").isdigit() else 0
    guide_enc = encode_sequence(guide.upper())
    info = {"worker": idx, "device": None, "gpu": "CPU", "chunk": chunk_size}
    aligner = None
    if backend == "gpu":
        from numba import cuda
        from .gpu_aligner import build_aligner
        dev = idx % max(1, n_gpus)
        cuda.select_device(dev)                       # one GPU per worker
        aligner, granted = build_aligner(guide_enc, max_mm, chunk_size, kernel)
        gname = cuda.get_current_device().name
        info.update(device=dev, gpu=gname.decode() if isinstance(gname, bytes) else str(gname), chunk=granted)
    _STATE.update(aligner=aligner, guide=guide_enc, max_mm=max_mm, info=info)
    return info


def align_task(data, chrom, offset, new_bp, strands):
    """One Dask task = one chunk."""
    info = _STATE["info"]
    if info["device"] is not None:
        from numba import cuda
        cuda.select_device(info["device"])            # make sure this thread uses this worker's GPU
    t = time.perf_counter()
    hits = align_chunk(data, _STATE["guide"], _STATE["max_mm"], _STATE["aligner"], strands)
    return {"worker": info["worker"], "gpu": info["gpu"], "device": info["device"], "chrom": chrom,
            "offset": offset, "bp": new_bp, "seconds": time.perf_counter() - t, "hits": hits}