# Cricket Shot Classification V2

## Dataset Acquisition Report

Generated at UTC: 2026-12-06T14:08:48.786311+00:00

### Dataset Source

| Parameter | Value |
|---|---|
| Provider | Hugging Face |
| Repository | rokmr/cricket-shot |
| Pinned revision | `d8ef77a54f1612a42a0ab49f732e49baf9c3cef8` |
| License | apache-2.0 |
| Archive | cricketshot.tar.gz |
| Archive size | 2,889,104,767 bytes |
| Archive SHA-256 | `0fef3aa8d6a69ef9e868aff62a00c8017d7259bce4bd3afdafb59687e20c3d8a` |

### Archive Inspection Results

| Category | Count |
|---|---:|
| Total archive members | 3576 |
| Regular files | 3542 |
| Directory members | 34 |
| Video candidates | 1750 |
| AppleDouble metadata | 1788 |
| Other OS metadata | 4 |
| Unsafe members | 0 |

### Dataset Extraction Results

| Parameter | Result |
|---|---:|
| Successfully extracted videos | 1750 |
| Independently verified video hashes | 1750 |
| AppleDouble files excluded | 1788 |
| Other OS metadata files excluded | 4 |
| Total metadata files excluded | 1792 |
| Extracted video size (GiB) | 2.7453 |

### Original Dataset Distribution

| Split | Videos | Classes |
|---|---:|---:|
| Training | 1250 | 10 |
| Validation | 250 | 10 |
| Testing | 250 | 10 |
| Total | 1750 | 10 |

### Official Class Mapping

| Class index | Class name | Original videos |
|---:|---|---:|
| 0 | cover | 175 |
| 1 | defense | 175 |
| 2 | flick | 175 |
| 3 | hook | 175 |
| 4 | late_cut | 175 |
| 5 | lofted | 175 |
| 6 | pull | 175 |
| 7 | square_cut | 175 |
| 8 | straight | 175 |
| 9 | sweep | 175 |


### Acquisition Verification Results

| Cell | Stage | Passed checks | Failed checks |
|---:|---|---:|---:|
| 1 | Project initialization | 40 | 0 |
| 2 | Repository verification | 17 | 0 |
| 3 | Remote metadata verification | 27 | 0 |
| 4 | Dataset download | 27 | 0 |
| 5 | Cryptographic integrity verification | 43 | 0 |
| 6 | Archive inspection | 28 | 0 |
| 7 | Safe dataset extraction | 55 | 0 |
| 8 | Official class mapping | 40 | 0 |
| 9 | Original dataset inventory | 42 | 0 |


Total recorded checks: 319

Passed checks: 319

Failed checks: 0

### Original Dataset Inventory

Path:

`data/manifests/original_dataset_inventory.csv`

SHA-256:

`354c9aeb6bb4e09495873f228497c07f338112715d623f46346fad99243c9ac6`

### Data Protection Policy

- Original compressed archive preserved.
- Original video partitions preserved.
- Confirmed operating system metadata excluded.
- No genuine videos deleted.
- Official source class mapping preserved.
- Original inventory protected against inconsistent overwrites.
- Model training remains prohibited pending integrity analysis.

### Limitations and Pending Work

- Video metadata and decoding have not yet been verified.
- Unique video identifiers do not establish unique video content.
- Exact duplicate and cross-split leakage analysis remains pending.
- Near-duplicate videos and shared source events require investigation.
- Directory labels have been verified structurally, not through manual semantic annotation.
- The original test partition was previously examined during V1 research and is not a fresh independent holdout.
- The original inventory is not approved for model training.
- Available RAM and GPU memory must be checked before model development.


### Next Stage

Complete Notebook 01 final acquisition verification.

Proceed to Notebook 02 - Dataset Integrity and Cleaning
only after final acquisition acceptance passes.
