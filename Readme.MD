# GeneWeaver

GPU-accelerated CRISPR off-target search. GeneWeaver scans a genome (FASTA) for sites that match a
20-base guide RNA followed by an NGG PAM, allowing up to *k* mismatches, on both strands. A pure-Python
baseline sets the speed to beat, Numba CUDA kernels do the same search on the GPU, Dask spreads the work
across workers, and every site gets a severity score.

Built as part of the Infotact Solutions Python Development internship.

## Contents
[Features](#features) | [Setup](#setup) | [Usage](#usage) | [How it works](#how-it-works) | [Project structure](#project-structure) | [Results](#results) | [Reproduce on Colab](#reproduce-on-colab) | [Limitations](#limitations) | [Troubleshooting](#troubleshooting) | [Roadmap](#roadmap)

## Features
- BioPython FASTA parsing, `uint8` encoding, and overlapping chunks so no site is lost at a boundary
- Pure-Python CPU baseline for correctness checks and timing
- Two CUDA kernels: global memory, and a shared-memory kernel that stages each block's slice on chip
- Reverse-strand search (the chunk is reverse-complemented and the same kernel is reused)
- Dask scaling: one worker per GPU, a per-worker balance report, and results verified against a single process
- Severity scoring from position weights (High, Medium, Low)
- Out-of-memory safety: the chunk size is clamped to free VRAM and halved if allocation fails
- Textual terminal dashboard with live GPU memory and utilization, red mismatches and a severity table
- Local web interface to upload a genome, run scans, run the audit and view results

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```
Use Python 3.10 to 3.12. GPU mode needs an NVIDIA GPU with CUDA drivers, or a Colab or Kaggle GPU runtime.
CPU mode runs anywhere.

## Usage
```bash
python generate_mock_genome.py --size-mbp 10                       # mock genome with planted sites
python -m pytest -q                                                 # tests (GPU tests skip without a GPU)
python webapp.py                                                    # web interface
python -m geneweaver.tui data/mock_genome.fa GACGCATAAAGATGAGACGC  # terminal dashboard
```
GPU benchmarks and checks:
```bash
python audit.py data/big_genome.fa                       # GPU vs CPU speedup (target 100x)
python memory_check.py --synthetic-gbp 3.2 --stress      # no CUDA out-of-memory
python kernel_bench.py data/big_genome.fa                # global vs shared kernel
python -m geneweaver.scaling data/big_genome.fa --workers 2 --verify    # Dask scaling
```
Common options: `--kernel shared|global`, `--strands +|-|both`, `--max-mismatches`, `--chunk-size`.

## How it works
1. **Parse:** BioPython reads the FASTA file and bases become `uint8` (A=0, C=1, G=2, T=3, other=4).
2. **Chunk:** chromosomes are split into chunks that overlap by 22 bases (pattern length minus 1).
3. **Align:** for each window, check the NGG PAM first, then count mismatches with an early exit. On the GPU
   one thread handles one window. The shared kernel first copies the guide and the block's slice of the genome
   into shared memory. The reverse strand reuses the same kernel on the reverse-complemented chunk.
4. **Score:** each site gets a cutting-likelihood score. Mismatches next to the PAM block cutting, so sites
   whose mismatches sit far from the PAM are the most severe.
5. **Report:** sites are ranked by severity in the dashboard and the web interface.

## Project structure
| Path | Purpose |
|---|---|
| `geneweaver/parser.py` | FASTA parsing, encoding, chunking, reverse complement |
| `geneweaver/cpu_aligner.py` | Pure-Python baseline |
| `geneweaver/gpu_aligner.py` | Global and shared CUDA kernels, buffer management, OOM-safe builder |
| `geneweaver/memory.py` | VRAM-aware chunk sizing |
| `geneweaver/pipeline.py` | Scan loop, strand handling, scored sites |
| `geneweaver/scoring.py` | Severity scoring |
| `geneweaver/scaling.py`, `dist_worker.py` | Dask scaling |
| `geneweaver/gpu_monitor.py` | Live GPU memory and utilization (NVML) |
| `geneweaver/tui.py` | Textual dashboard |
| `webapp.py`, `web/index.html` | Local web interface |
| `audit.py`, `memory_check.py`, `kernel_bench.py`, `benchmark.py` | Benchmarks and checks |
| `update_readme.py` | Refreshes the Results table below from `results/` |
| `tests/` | Correctness tests |
| `docs/` | Review guides and weekly write-ups |

## Results
Measured on a Google Colab NVIDIA T4 GPU. The table is generated from the files in `results/` by
`python update_readme.py`, so it always shows measured values.

<!-- RESULTS:START -->
| Check | Result |
|---|---|
| Speedup vs CPU baseline (global kernel) | **259.5x** (GPU 910 Mbp/s vs CPU 6.6 Mbp/s on 200 Mbp; target 100x) |
| GPU output identical to CPU | Yes |
| Alignment time, 200 Mbp genome | GPU 0.22 s; CPU about 30 s (estimated from a 5 Mbp sample) |
| Memory check | **PASS**: 3.2 Gbp streamed, VRAM growth 0.0 MB, no out-of-memory error |
| Dask scaling | 1.03x vs single process (2.14 s), results identical: Yes |
<!-- RESULTS:END -->

The CPU time for the full genome is estimated from a measured sample, because running pure Python on the whole
file would take far too long. The speedup covers the alignment step (including host-to-device transfers) and
excludes FASTA parsing. A single Colab GPU gives Dask no extra compute, so its scaling is about balancing work
and not speed; the benefit appears with one worker per GPU on a multi-GPU machine.

## Reproduce on Colab
```python
!git clone https://github.com/nityashrivastava8/GeneWeaver.git
%cd GeneWeaver
!pip install -q -r requirements.txt
!python -m pytest -q
!python generate_mock_genome.py --size-mbp 200 --chromosomes 10 --out data/big_genome.fa
!python kernel_bench.py data/big_genome.fa
!python audit.py data/big_genome.fa --kernel shared
!python memory_check.py --synthetic-gbp 3.2 --stress
!python -m geneweaver.scaling data/big_genome.fa --workers 2 --verify
```
Use a GPU runtime (Runtime, then Change runtime type, then T4 GPU).

## Limitations
- Mismatches only; insertions and deletions (bulges) are not searched.
- NGG PAM (SpCas9) only.
- The severity weights follow the published MIT model as recalled; verify them against Hsu et al. (2013) before citing.
- Each chromosome is loaded into memory as a string before chunking, so parsing is now the main bottleneck.

## Troubleshooting
- **No GPU found:** run with `--backend cpu`, or use a Colab or Kaggle GPU runtime.
- **Testing the kernels without a GPU:** set `NUMBA_ENABLE_CUDASIM=1` (correct but slow; use tiny inputs).
- **Out of GPU memory:** lower `--chunk-size`.
- **`pip` not found:** use `python -m pip`.

## Roadmap
- [x] Week 1: CPU baseline, parser, chunking
- [x] Week 2: CUDA kernel, host and device transfers, TUI scaffold
- [x] Mid-project review: GPU vs CPU audit and memory check
- [x] Week 3: Dask scaling, severity scoring
- [x] Week 4: shared-memory kernel, GPU monitor, red mismatch view, reverse strand
