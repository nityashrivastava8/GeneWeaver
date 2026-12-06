# GeneWeaver Performance Audit

| Run | Bases | Alignment time (s) | Throughput (Mbp/s) |
|---|---|---|---|
| CPU baseline (sample) | 5,000,000 | 0.76 | 6.61 |
| GPU (same sample) | 5,000,000 | 0.005 | 915.0 |
| GPU (full genome) | 200,000,000 | 0.22 | 909.7 |
| CPU (full genome, estimated) | 200,000,000 | 30 | 6.61 |

- Speedup, same sample (measured): **138.3x**
- Speedup, full genome (throughput ratio): **137.5x**  (target 100x)
- GPU output identical to CPU output: **True**
- Alignment time includes host<->device transfers; excludes FASTA parsing.
- Result: **PASS**
