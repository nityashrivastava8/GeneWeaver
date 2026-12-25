# GeneWeaver

GPU-accelerated CRISPR off-target search. GeneWeaver scans a genome (FASTA) for sites that match a
20-base guide RNA followed by an NGG PAM, allowing up to *k* mismatches, on **both strands**. A
pure-Python baseline sets the speed to beat; Numba CUDA kernels (global-memory and shared-memory)
do the same search on the GPU, Dask spreads the work across GPUs, and every site gets a severity score.

Built as part of the Infotact Solutions Python Development internship.

## Features
- BioPython FASTA parsing, `uint8` encoding, overlapping chunks (no site lost at a boundary)
- Pure-Python CPU baseline for correctness and timing
- Two CUDA kernels: global memory, and a shared-memory kernel that stages each block's slice on chip
- Reverse-strand search (reverse-complement the chunk, reuse the same kernel)
- Dask scaling: one worker per GPU, per-worker balance report, results verified against single process
- Severity scoring (MIT-style position weights): High, Medium, Low
- Out-of-memory safety: chunk size is clamped to free VRAM and halved on allocation failure
- Textual terminal dashboard with live GPU memory and utilization, red mismatches, severity table
- Local web interface to upload, scan, audit and view results

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```
GPU mode needs an NVIDIA GPU with CUDA drivers (or a Colab/Kaggle GPU runtime). CPU mode runs anywhere.

## Usage
```bash
python generate_mock_genome.py --size-mbp 10            # mock genome with planted sites
python -m pytest -q                                       # tests
python webapp.py                                          # web interface (opens in your browser)
python -m geneweaver.tui data/mock_genome.fa GACGCATAAAGATGAGACGC      # terminal dashboard
```
Review and benchmark scripts (GPU):
```bash
python audit.py data/big_genome.fa                        # GPU vs CPU speedup, needs >= 100x
python memory_check.py --synthetic-gbp 3.2 --stress       # no CUDA out-of-memory
python kernel_bench.py data/big_genome.fa                 # global vs shared kernel
python -m geneweaver.distributed data/big_genome.fa --workers 2 --verify    # Dask scaling
```
Options: `--kernel shared|global`, `--strands +|-|both`, `--max-mismatches`, `--chunk-size`.

## How it works
1. **Parse:** BioPython reads the FASTA; bases become `uint8` (A=0, C=1, G=2, T=3, other=4).
2. **Chunk:** chromosomes are split into chunks that overlap by 22 bases (pattern length minus 1).
3. **Align:** per window, check the NGG PAM first, then count mismatches with early exit.
   On the GPU, one thread handles one window; the shared kernel first copies the guide and the
   block's genome slice into shared memory. The reverse strand reuses the kernel on the
   reverse-complemented chunk.
4. **Score:** each site gets a cutting-likelihood score. Mismatches next to the PAM (the seed
   region) block cutting, so sites whose mismatches sit far from the PAM are the most severe.
5. **Report:** sites are ranked by severity in the dashboard and web interface.

## Project structure
| Path | Purpose |
|---|---|
| `geneweaver/parser.py` | FASTA parsing, encoding, chunking, reverse complement |
| `geneweaver/cpu_aligner.py` | Pure-Python baseline |
| `geneweaver/gpu_aligner.py` | Global and shared CUDA kernels, buffer management, OOM-safe builder |
| `geneweaver/memory.py` | VRAM-aware chunk sizing |
| `geneweaver/pipeline.py` | Scan loop, strand handling, scored sites |
| `geneweaver/scoring.py` | Severity scoring |
| `geneweaver/distributed.py`, `dist_worker.py` | Dask multi-GPU scaling |
| `geneweaver/gpu_monitor.py` | Live GPU memory and utilization (NVML) |
| `geneweaver/tui.py` | Textual dashboard |
| `webapp.py`, `web/index.html` | Local web interface |
| `audit.py`, `memory_check.py`, `kernel_bench.py`, `benchmark.py` | Benchmarks and checks |
| `generate_mock_genome.py` | Mock genome generator |
| `tests/` | Correctness tests (GPU tests skip without a GPU) |
| `docs/` | Review guides and weekly write-ups |

## Results
Mid-project audit, global-memory kernel, Colab GPU (`results/audit.md`):

| Genome | CPU (s) | GPU (s) | Speedup | Outputs match |
|---|---|---|---|---|
| 200 Mbp mock genome | ~30 (estimated from a 5 Mbp sample) | 0.22 | 137.5x | Yes |

Memory check: 1 Gbp streamed with 0 MB VRAM growth, no out-of-memory error.
Final-review results (shared kernel, Dask scaling, 3.2 Gbp memory test) are produced by the commands above
and saved in `results/`; copy the numbers into this table when you have run them.

## Limitations
- Mismatches only; insertions and deletions (bulges) are not searched.
- NGG PAM (SpCas9) only.
- The CPU time for a full genome is extrapolated from a measured sample.
- The severity weights follow the published MIT model as recalled; verify them against Hsu et al. (2013) before citing.
- Each chromosome is loaded into memory as a string before chunking, so parsing is now the main bottleneck.

## Troubleshooting
- **No GPU found:** run with `--backend cpu`, or use a Colab or Kaggle GPU runtime.
- **Testing the kernels without a GPU:** set `NUMBA_ENABLE_CUDASIM=1` (correct but slow; use tiny inputs).
- **Out of GPU memory:** lower `--chunk-size`.
- **`pip` not found:** use `python -m pip`.

## Roadmap
- [x] Week 1: CPU baseline, parser, chunking
- [x] Week 2: CUDA kernel, transfers, TUI scaffold
- [x] Mid-project review: 137.5x audit, memory check
- [x] Week 3: Dask multi-GPU scaling, severity scoring
- [x] Week 4: shared-memory kernel, GPU monitor, red mismatch view, reverse strand