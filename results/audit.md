# GeneWeaver Performance Audit

| Run | Bases | Alignment time (s) | Throughput (Mbp/s) |
|---|---|---|---|
| CPU baseline (sample) | 5,000,000 | 1.40 | 3.57 |
| GPU (same sample) | 5,000,000 | 0.006 | 868.0 |
| GPU (full genome) | 200,000,000 | 0.22 | 926.8 |
| CPU (full genome, estimated) | 200,000,000 | 56 | 3.57 |

- Speedup, same sample (measured): **243.1x**
- Speedup, full genome (throughput ratio): **259.5x**  (target 100x)
- GPU output identical to CPU output: **True**
- Alignment time includes host<->device transfers; excludes FASTA parsing.
- Result: **PASS**
