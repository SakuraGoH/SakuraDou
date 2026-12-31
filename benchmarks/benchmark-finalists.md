# SakuraDou benchmark (auto-generated)

- Created: 2026-12-30T14:20:49+00:00
- Host: `autodl-container-gqv682jvbu-06f4bad7`; GPU: NVIDIA GeForce RTX 4080 SUPER (31.5 GiB)
- PyTorch: 2.12.1+cu130 (CUDA 13.0); CPU quota: 16.0 cores
- Model: 3 actors, 49,762,656 parameters; action count: 26143

## Self-play (C++ workers, one game per worker at a time)

| Depth | Workers / concurrent games | Games | Seconds | Games/s | Decisions/s | CPU cores | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 112 | 16.82 | 6.660 | 387.1 | 12.38 | 77.4 |
| 1 | 15 | 120 | 17.61 | 6.816 | 396.8 | 13.17 | 82.3 |
| 1 | 16 | 128 | 17.23 | 7.429 | 434.1 | 13.66 | 85.4 |

## Gate (C++ workers, paired role deals, candidate == best for cost measurement)

| Depth | Workers | Games | Seconds | Games/s | CPU cores | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 168 | 25.30 | 6.640 | 12.08 | 75.5 |
| 1 | 15 | 180 | 28.55 | 6.305 | 13.60 | 85.0 |
| 1 | 16 | 192 | 25.69 | 7.472 | 13.98 | 87.4 |

## GPU training (CUDA bfloat16, fixed samples per batch sweep)

| Batch | Timed steps | Samples | Seconds | Samples/s | ms/step | GPU util avg % | GPU util max % | nvidia-smi mem max MiB | Torch peak alloc MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
