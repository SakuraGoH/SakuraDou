# SakuraDou benchmark (auto-generated)

- Created: 2026-12-30T14:18:03+00:00
- Host: `autodl-container-gqv682jvbu-06f4bad7`; GPU: NVIDIA GeForce RTX 4080 SUPER (31.5 GiB)
- PyTorch: 2.12.1+cu130 (CUDA 13.0); CPU quota: 16.0 cores
- Model: 3 actors, 49,762,656 parameters; action count: 26143

## Self-play (C++ workers, one game per worker at a time)

| Depth | Workers / concurrent games | Games | Seconds | Games/s | Decisions/s | CPU cores | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 36 | 7.54 | 4.776 | 269.4 | 7.82 | 48.9 |
| 1 | 10 | 40 | 7.31 | 5.473 | 313.9 | 8.84 | 55.2 |
| 1 | 11 | 44 | 7.38 | 5.963 | 343.8 | 9.70 | 60.6 |
| 1 | 12 | 48 | 8.77 | 5.473 | 318.3 | 10.39 | 64.9 |
| 1 | 13 | 52 | 8.90 | 5.841 | 340.6 | 11.75 | 73.4 |
| 1 | 14 | 56 | 8.69 | 6.443 | 379.9 | 12.65 | 79.0 |
| 1 | 15 | 60 | 9.40 | 6.385 | 373.4 | 13.19 | 82.5 |

## Gate (C++ workers, paired role deals, candidate == best for cost measurement)

| Depth | Workers | Games | Seconds | Games/s | CPU cores | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 54 | 10.73 | 5.033 | 7.82 | 48.9 |
| 1 | 10 | 60 | 11.71 | 5.126 | 8.74 | 54.6 |
| 1 | 11 | 66 | 12.83 | 5.144 | 8.95 | 55.9 |
| 1 | 12 | 72 | 13.60 | 5.295 | 10.26 | 64.1 |
| 1 | 13 | 78 | 13.86 | 5.626 | 11.07 | 69.2 |
| 1 | 14 | 84 | 14.81 | 5.671 | 11.98 | 74.8 |
| 1 | 15 | 90 | 14.64 | 6.147 | 12.98 | 81.1 |

## GPU training (CUDA bfloat16, fixed samples per batch sweep)

| Batch | Timed steps | Samples | Seconds | Samples/s | ms/step | GPU util avg % | GPU util max % | nvidia-smi mem max MiB | Torch peak alloc MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
