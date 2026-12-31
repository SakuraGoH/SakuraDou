# SakuraDou benchmark (auto-generated)

- Created: 2026-12-30T14:37:16+00:00
- Host: `autodl-container-gqv682jvbu-06f4bad7`; GPU: NVIDIA GeForce RTX 4080 SUPER (31.5 GiB)
- PyTorch: 2.12.1+cu130 (CUDA 13.0); CPU quota: 16.0 cores
- Model bundle: 52,939,367 parameters (play + bid); action count: 26143

## Self-play (C++ workers, one game per worker at a time)

| Depth | Workers / concurrent games | Games | Seconds | Games/s | Decisions/s | CPU cores | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 112 | 16.28 | 6.879 | 389.9 | 12.41 | 77.6 |
| 1 | 15 | 120 | 15.13 | 7.930 | 452.6 | 13.33 | 83.3 |
| 1 | 16 | 128 | 16.84 | 7.602 | 428.8 | 13.81 | 86.3 |

## Gate (C++ workers, paired role deals, candidate == best for cost measurement)

| Depth | Workers | Games | Seconds | Games/s | CPU cores | CPU util % |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14 | 168 | 25.47 | 6.595 | 12.03 | 75.2 |
| 1 | 15 | 180 | 25.72 | 6.998 | 13.01 | 81.3 |
| 1 | 16 | 192 | 28.08 | 6.838 | 13.92 | 87.0 |

## GPU training (CUDA bfloat16, fixed samples per batch sweep)

| Batch | Timed steps | Samples | Seconds | Samples/s | ms/step | GPU util avg % | GPU util max % | nvidia-smi mem max MiB | Torch peak alloc MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
