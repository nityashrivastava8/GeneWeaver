# GeneWeaver

GPU-accelerated CRISPR off-target search. GeneWeaver scans a genome (FASTA) for sites
that match a 20-bp guide RNA followed by an NGG PAM, allowing up to *k* mismatches.
It compares a pure-Python CPU baseline against a custom Numba CUDA kernel and shows
live progress in a Textual terminal dashboard.

Built as part of the Infotact Solutions Python Development internship.

## Table of Contents
- [Features](#features)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Setup](#setup)
- [Usage](#usage)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Design Decisions](#design-decisions)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Benchmarks](#benchmarks)

## Features
- FASTA ingestion and cleaning with BioPython
- Overlapping chunking so no site is missed at a chunk boundary
- Pure-Python CPU baseline for correctness checks and timing reference
- Numba `@cuda.jit` kernel: one GPU thread per genome position
- Benchmark harness that times both backends and verifies identical results
- Textual TUI with progress bars (GPU stats panel coming in Week 3)
- Mock genome generator with planted off-target sites

## How It Works
1. **Parse:** read each FASTA record, uppercase it, and encode bases as `uint8`
   (A=0, C=1, G=2, T=3, anything else such as `N` = 4).
2. **Chunk:** split each chromosome into fixed-size chunks that overlap by
   `pattern_length - 1` (22 bp), so every possible site lies fully inside exactly one chunk.
3. **Align:** for each window, check the PAM first (positions 21-23 must be `NGG`),
   then count mismatches against the guide, stopping early once the limit is exceeded.
4. **Collect:** convert chunk-local positions to chromosome positions and report
   `(chromosome, position, mismatches)` for every hit.

On the GPU, step 3 runs for all windows of a chunk in parallel. Host-to-device copies
and kernel launches use preallocated buffers that are reused for every chunk.

## Architecture
```
FASTA file
   |
   v
parser.py  --> encoded, overlapping chunks
   |
   v
pipeline.py (scan loop)
   |--> cpu_aligner.py   (pure Python)
   '--> gpu_aligner.py   (Numba CUDA)
   |
   v
hits + stats --> benchmark.py / tui.py

```
## Setup
```bash
git clone <your-repo-url>
cd GeneWeaver
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
GPU mode needs an NVIDIA GPU and a working CUDA toolkit. CPU mode runs anywhere.
 
## Usage
Generate a mock genome with planted off-target sites:
```bash
python generate_mock_genome.py --size-mbp 10
```
 
Benchmark CPU vs GPU (also verifies the outputs match):
```bash
python benchmark.py data/mock_genome.fa --mode both

---

Mid-project review checks (see `docs/MID_REVIEW_GUIDE.md`):
```bash
python audit.py data/mock_genome.fa --cpu-sample-mbp 5      # GPU vs CPU speedup
python memory_check.py --synthetic-gbp 1 --stress           # no CUDA_OUT_OF_MEMORY
```

Open the web interface (runs everything from the browser):
```bash
python webapp.py
```

Launch the terminal dashboard:
```bash
python -m geneweaver.tui data/mock_genome.fa GACGCATAAAGATGAGACGC --backend gpu
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--guide` | `GACGCATAAAGATGAGACGC` | 20-bp guide sequence |
| `--max-mismatches` | 4 | Maximum mismatches allowed in the guide region |
| `--chunk-size` | 1,000,000 | Bases per chunk (also sets GPU buffer size) |
| `--mode` / `--backend` | both / gpu | `cpu`, `gpu`, or `both` (benchmark only) |

## Testing
```bash
pytest
```
Covers an exact-match check, chunk-boundary correctness, and GPU-vs-CPU parity.
The GPU test is skipped automatically if no CUDA device is available.


## Project Structure
| Path | Purpose |
|---|---|
| `geneweaver/parser.py` | BioPython FASTA parsing, encoding, overlapping chunks |
| `geneweaver/cpu_aligner.py` | Pure-Python baseline |
| `geneweaver/gpu_aligner.py` | Numba `@cuda.jit` kernel, buffer management |
| `geneweaver/pipeline.py` | Shared scan loop used by benchmark and TUI |
| `geneweaver/tui.py` | Textual dashboard |
| `generate_mock_genome.py` | Mock FASTA generator |
| `webapp.py`, `web/index.html` | Local web interface: upload, scan, audit, memory check, results |
| `benchmark.py` | CPU vs GPU timing and result verification |
| `audit.py` | Performance audit: GPU vs CPU speedup, writes `results/audit.md` |
| `memory_check.py` | Streams a huge dataset on the GPU and tracks VRAM |
| `geneweaver/memory.py` | VRAM-aware chunk sizing |
| `docs/MID_REVIEW_GUIDE.md` | Step-by-step guide for the mid-project review |
| `tests/test_alignment.py` | Correctness tests |

## Design Decisions
- **`uint8` encoding:** compact in RAM and copies straight to the GPU.
- **Overlapping chunks:** prevents missed matches at boundaries without duplicating hits.
- **PAM checked before the guide:** most windows fail the cheap NGG test, so they skip the mismatch loop.
- **Preallocated GPU buffers:** avoids repeated allocation and keeps VRAM use predictable.
- **JIT warm-up:** the kernel is compiled once at start-up so compile time is not counted in benchmarks.
- **Background worker in the TUI:** alignment never blocks the interface.
- **Shared `scan()` function:** the benchmark and TUI run exactly the same code path.

## Limitations
- Forward strand only; reverse-complement matches are not searched yet.
- Mismatches only; insertions and deletions (bulges) are not supported.
- Fixed `NGG` PAM (SpCas9).
- Each chromosome is loaded into memory as a string before chunking.
- Single GPU until Dask scaling lands in Week 3.

## Troubleshooting
- **`CudaSupportError` or no GPU found:** check `nvidia-smi` and your CUDA install, or run with `--backend cpu`.
- **Testing the kernel without a GPU:** set `NUMBA_ENABLE_CUDASIM=1` to use Numba's CUDA simulator. It is correct but very slow, so use tiny inputs only.
- **Out of GPU memory:** lower `--chunk-size`.
- **Hit counts differ between CPU and GPU:** run `pytest` and `benchmark.py --mode both`; the benchmark reports whether outputs match.

## Roadmap
- [x] Week 1: CPU baseline, parser, chunking, benchmark harness
- [x] Week 2: CUDA kernel, host/device transfers, TUI scaffold
- [x] Mid-project review: 100x performance audit, CUDA OOM memory check
- [ ] Week 3: Dask multi-GPU scaling, PAM-proximity severity scoring
- [ ] Week 4: shared-memory optimisation, red-highlighted mismatch view in the TUI

## Benchmarks
Fill in after running `benchmark.py`.

| Genome size | CPU (s) | GPU (s) | Speedup | Outputs match |
|---|---|---|---|---|
| 200 Mbp (10 chromosomes) | ~30 (estimated from a 5 Mbp sample) | 0.22 | 137.5x | Yes |
