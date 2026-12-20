# Cricket Shot Classification V2

## Project Setup Verification Report

Generated at: 2026-12-04T19:25:29.375802+00:00

### Software Environment

| Parameter | Value |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.7.0+cu128 |
| Torchvision | 0.22.0+cu128 |
| CUDA runtime | 12.8 |
| cuDNN | 90701 |
| Required packages | 19 |
| Recorded package requirements | 126 |
| Dependency conflicts | None detected |

### Hardware Environment

| Parameter | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Total GPU VRAM | 4.0 GiB |
| Total system RAM | 15.32 GiB |
| Available RAM at Cell 3 | 1.72 GiB |
| Current available RAM | 1.38 GiB |
| Current free project storage | 154.82 GiB |
| AMP computation | Verified |

### Verification Results

| Check | Result |
|---|---|
| Project directories | 23/23 |
| Required files | 5/5 |
| Required packages | 19/19 |
| Hardware resource checks | 7/7 |
| GPU computation tests | 10/10 |
| Reproducibility tests | 10/10 |
| Configuration checks | 55/55 |

### Reproducibility

- Global seed: 42
- Deterministic algorithms: enabled.
- cuDNN benchmarking: disabled.
- TF32: disabled.
- Initial DataLoader workers: zero.
- GPU convolution repeatability: verified.

### Dataset Source

- Provider: Hugging Face.
- Repository: rokmr/cricket-shot.
- Archive: cricketshot.tar.gz.
- Expected original videos: 1750.
- Dataset revision: pending resolution.

Dataset counts and class mapping must be verified
during Notebook 01 and Notebook 02.

### Data Integrity Policy

- Detect and exclude confirmed AppleDouble metadata.
- Detect exact duplicates using SHA-256.
- Prevent cross-split exact-file leakage.
- Investigate near-duplicate videos.
- Preserve raw dataset files.
- Require a verified cleaned manifest before training.
- Never reuse the historical cricket-specific checkpoints.
- Select models using validation metrics.

### Configuration Integrity

Configuration SHA-256:

`b1e9dba4c34243ee2d23f721e7efc8cfbfd7a52cae8d1f9ba594db52692ba2c7`

Requirements SHA-256:

`8ca875c7d743b02ba9e9bf44ba91fd0c15a5f167d43ac24ac2d33876f73e7a61`

### Limitations

- GPU computation tests use synthetic tensors.
- Full model training memory requirements have not yet been verified.
- Resource availability changes during execution.
- Deterministic tests do not guarantee identical results across different environments.
- CUDA was initialized before cuBLAS configuration in this setup notebook.
- Python hash seed was not configured before the current kernel started.
- Dataset configuration values remain unverified until dataset acquisition and integrity analysis.
- The original dataset test partition was previously examined during V1 research.


### Status

Cells 1 through 5 have passed verification.

Final notebook verification remains pending.

No dataset acquisition or model training was performed
by the project setup cells.
