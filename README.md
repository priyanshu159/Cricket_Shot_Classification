# Cricket Shot Classification — V2

**Deep learning for cricket shot recognition, visual explainability and batter pose analysis**

A video classification system that identifies one of ten cricket batting shots from a short video clip. It uses a fine-tuned MC3-18 video network, a reproducible dataset preparation and model-selection workflow, and a Streamlit interface for predictions, Grad-CAM explanations and batter skeleton visualization.

Developed by **Priyanshu Kumar** as an MCA project specializing in Generative AI.

## Live Application

[![Launch App](https://img.shields.io/badge/Launch%20Application-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://cricket-shot-classification-v2.streamlit.app/)

**Live Demo:** https://cricket-shot-classification-v2.streamlit.app/

Deployed on Streamlit Community Cloud with CPU-based inference.

## Project at a glance

| Item | Result |
|---|---:|
| Original cricket videos | 1,750 |
| Videos retained after cleaning | 1,682 |
| Shot classes | 10 |
| Selected model | MC3-18 (Kinetics-400 pretrained) |
| Input | 32 RGB frames, 112 × 112 pixels |
| Best validation accuracy | 86.59% |
| Best validation macro F1 | 86.55% |
| **Final test accuracy** | **84.74% (211/249)** |
| **Final test macro F1** | **84.72%** |
| Test top-3 accuracy | 96.79% |
| Selected model parameters (total) | 11,495,370 |
| Deployment | Streamlit with local GPU inference |

The reported test score is from the cleaned original dataset test partition, not a newly collected, independent external benchmark.

## Contents

- [Problem statement](#problem-statement)
- [Objectives and features](#objectives-and-features)
- [Project workflow](#project-workflow)
- [Dataset and integrity](#dataset-and-integrity)
- [Preprocessing and data pipeline](#preprocessing-and-data-pipeline)
- [Model development](#model-development)
- [Evaluation results](#evaluation-results)
- [Explainability and pose analysis](#explainability-and-pose-analysis)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Installation and configuration](#installation-and-configuration)
- [Running the application](#running-the-application)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Testing and troubleshooting](#testing-and-troubleshooting)
- [Limitations and future work](#limitations-and-future-work)
- [Author and acknowledgements](#author-and-acknowledgements)

## Problem statement

Cricket shot recognition from broadcast or recorded match videos is challenging because batting actions occur over time and can look similar across shot types. Camera viewpoint, lighting, player movement, video duration and occlusions can further complicate classification.

This project develops a supervised video classification pipeline that learns spatial and temporal features from labeled cricket clips. It compares custom and pretrained 3D convolutional models, investigates temporal sampling, and makes the selected model available through an interactive interface. Visual explanations and pose estimation help users inspect predictions and batting movement rather than relying solely on a predicted label.

## Objectives and features

- Build a clean, traceable dataset from the original Hugging Face release.
- Detect metadata sidecar files, decoding discrepancies, duplicates and potential train–validation–test leakage.
- Compare baseline 3D CNNs and pretrained video architectures under a common validation protocol.
- Study the effect of 8, 16 and 32 sampled frames.
- Select a model using validation macro F1 and examine training stability across random seeds.
- Evaluate the frozen selected checkpoint on the cleaned test partition.
- Provide top-1 and top-3 shot predictions with class probabilities.
- Visualize model attention using Grad-CAM.
- Allow manual selection of the batter and display pose landmarks and skeleton movement.
- Play the uploaded clip alongside its pose-annotated output in a light-themed Streamlit dashboard.

Pose estimation and Grad-CAM are interpretability features, not additional inputs to the classifier. The reported classification metrics are for the RGB video model alone.

## Project workflow

```mermaid
flowchart TD
    A["Hugging Face dataset"] --> B["Verify source revision, hashes and archive"]
    B --> C["Extract valid videos and exclude OS metadata"]
    C --> D["Decode audit and duplicate screening"]
    D --> E["Clean train, validation and test manifests"]
    E --> F["EDA and temporal preprocessing"]
    F --> G["PyTorch datasets and data loaders"]
    G --> H["Baseline 3D CNN and R3D-18"]
    H --> I["8, 16 and 32 frame experiments"]
    I --> J["MC3-18 and R(2+1)D-18 comparison"]
    J --> K["Hyperparameter search and stability analysis"]
    K --> L["Freeze selected MC3-18 checkpoint"]
    L --> M["Final test evaluation"]
    M --> N["Error analysis and Grad-CAM"]
    L --> O["Streamlit inference"]
    N --> O
    O --> P["Predictions, probabilities and explanations"]
    O --> Q["Manual batter selection and YOLO pose estimation"]
    Q --> R["Original and skeleton video playback"]
```

The application uses the frozen checkpoint; uploading a new video does not retrain the classifier.

## Dataset and integrity

### Dataset source

- Repository: [rokmr/cricket-shot](https://huggingface.co/datasets/rokmr/cricket-shot)
- Pinned revision: `d8ef77a54f1612a42a0ab49f732e49baf9c3cef8`
- Archive: `cricketshot.tar.gz` (2.69 GiB compressed)
- Official label file: `class_mapping.json`
- Archive SHA-256: `0fef3aa8d6a69ef9e868aff62a00c8017d7259bce4bd3afdafb59687e20c3d8a`

The source revision and file hashes were verified before safe extraction. Obtain the dataset from its original publisher and review its terms before redistributing videos.

### Class mapping

| ID | Class | Retained train | Retained val | Retained test |
|---:|---|---:|---:|---:|
| 0 | cover | 122 | 25 | 25 |
| 1 | defense | 121 | 24 | 25 |
| 2 | flick | 122 | 25 | 25 |
| 3 | hook | 110 | 24 | 25 |
| 4 | late_cut | 116 | 24 | 25 |
| 5 | lofted | 125 | 25 | 25 |
| 6 | pull | 119 | 24 | 25 |
| 7 | square_cut | 116 | 25 | 24 |
| 8 | straight | 118 | 25 | 25 |
| 9 | sweep | 118 | 25 | 25 |
| **Total** | | **1,187** | **246** | **249** |

### Original versus cleaned dataset

| Split | Original | Retained | Excluded |
|---|---:|---:|---:|
| Training | 1,250 | 1,187 | 63 |
| Validation | 250 | 246 | 4 |
| Test | 250 | 249 | 1 |
| **Total** | **1,750** | **1,682** | **68** |

### Problems identified and corrected

1. **OS metadata masquerading as video files.** The archive contained 1,788 AppleDouble entries and four other OS metadata files. These were excluded during extraction, avoiding the earlier inflated video count of 3,500.
2. **Frame-count discrepancies.** All 1,750 extracted videos opened successfully. Of the 317 videos with metadata/decoded-count differences, 312 passed the additional FFmpeg checks and five were accepted after timestamp-normalized verification. Actual usable decoded-frame counts were retained.
3. **Exact duplicates.** SHA-256 identified ten duplicate groups, including three cross-split groups. No conflicting labels were found among exact duplicates.
4. **Near duplicates and possible shared-source events.** Perceptual hashing (pHash and dHash on 12 frames per video), followed by automated SSIM and temporal comparison on 24 frames, screened 163 candidate pairs: six high-confidence near duplicates, 110 possible shared-source pairs and 47 with insufficient evidence.
5. **Conservative exclusion.** The cleaning policy excluded ten redundant exact copies, six high-confidence near-duplicate records and 52 possible shared-source cross-split records. Raw video files were not physically deleted.

The final manifest retained 96.11% of the original videos. All ten classes remained present in every split. The known flagged duplicate/source components were separated in the retained splits. Automated screening cannot guarantee that every related clip or mislabeled example was found.

## Preprocessing and data pipeline

- Decode videos sequentially instead of relying on random frame seeking.
- Use the measured number of decoded frames, not the potentially inaccurate AVI header count.
- Uniformly sample frames over the clip, including the first and last usable frames.
- Explicitly repeat uniform indices for clips shorter than the requested frame count (18 retained clips were shorter than 32 frames).
- Convert OpenCV BGR to RGB once and resize directly to 112 × 112.
- Store sampled clips as uint8 NumPy arrays in `T × H × W × C` layout.
- Convert to float32, scale by 255 and rearrange to `C × T × H × W` for PyTorch. Batches have `N × C × T × H × W` layout.
- Use Kinetics normalization for pretrained models: mean `[0.43216, 0.394666, 0.37645]`, standard deviation `[0.22803, 0.22145, 0.216989]`.
- Use clip-consistent brightness/contrast augmentation only during training for the reference pipeline. Validation, test and deployment are unaugmented.
- Validate shapes, labels, hashes and cache parity. Do not silently substitute unrelated frames when decoding fails.

All 1,682 videos were successfully preprocessed for the initial 8-frame cache; the 16- and 32-frame caches were also validated. No oversampling or class weighting was used in the initial pipeline (training imbalance ratio: 1.1364).

## Model development

### Architectures and temporal sampling

The baseline custom 3D CNN uses four convolutional blocks, batch normalization, ReLU, pooling and a classification head. Pretrained R3D-18, MC3-18 and R(2+1)D-18 were initialized using Torchvision Kinetics-400 weights with a ten-class output head.

| Model | Frames | Total parameters | Validation accuracy | Validation macro F1 |
|---|---:|---:|---:|---:|
| Custom 3D CNN | 8 | 293,370 | 63.01% | 63.43% |
| R3D-18 | 8 | 33,171,402 | 73.17% | 72.84% |
| R3D-18 | 16 | 33,171,402 | 75.61% | 75.66% |
| R3D-18 | 32 | 33,171,402 | 80.89% | 81.15% |
| R(2+1)D-18 | 32 | 31,305,255 | 85.37% | 85.46% |
| **MC3-18** | **32** | **11,495,370** | **86.59%** | **86.55%** |

These are best-checkpoint validation scores, not test accuracies. Longer temporal sampling improved R3D-18 in these experiments; physical batch sizes also varied due to memory constraints, so the results are not a perfectly isolated sampling ablation.

MC3-18 uses mixed spatial/temporal convolutions and provided the highest validation macro F1 with fewer parameters than the other pretrained networks tested.

### Selected training configuration

| Setting | Value |
|---|---|
| Pretrained weights | KINETICS400_V1 |
| Input shape | 3 × 32 × 112 × 112 |
| Seed | 42 |
| Physical batch size | 1 |
| Effective batch size | 4 (gradient accumulation) |
| Head training | 5 epochs |
| Fine-tuning budget | Up to 25 epochs |
| Head / backbone learning rates | 0.001 / 0.0001 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Dropout | 0.3 |
| Early stopping patience | 7 |
| Scheduler | ReduceLROnPlateau; factor 0.5, patience 3 |
| Mixed precision | Enabled on CUDA; initial gradient scale 128 |
| Selection metric | Validation macro F1 |
| Completed epochs / best epoch | 20 / 13 |

Training used memory-aware smoke tests and resumable checkpoints. Disabling foreach/fused AdamW operations and adjusting batch size and AMP scaling addressed GPU allocation and nonfinite-gradient issues. Deterministic algorithms were configured with warning-only behavior where required; exact GPU reproducibility is not guaranteed.

### Hyperparameter optimization and stability

| Configuration | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| **Reference (selected)** | **86.59%** | **86.55%** |
| Enhanced augmentation | 85.37% | 85.15% |
| Label smoothing (0.1) | 86.18% | 85.97% |
| Dropout 0.5 / weight decay 0.001 | 86.18% | 86.01% |
| Lower learning rates | 84.55% | 84.48% |

None of the targeted interventions surpassed the reference validation F1. Three seeds of the reference configuration produced:

| Seed | Validation accuracy | Macro F1 |
|---:|---:|---:|
| 42 | 86.59% | 86.55% |
| 43 | 84.96% | 84.77% |
| 44 | 85.37% | 85.15% |
| Mean ± sample SD | 85.64% ± 0.85 pp | 85.49% ± 0.93 pp |

The seed-42 reference checkpoint was frozen for final evaluation. The multi-seed runs were a stability check, not an ensemble deployed to users.

## Evaluation results

Final test evaluation used 249 retained videos and the selected frozen checkpoint.

| Metric | Test result |
|---|---:|
| Accuracy (top-1) | 84.74% |
| Macro precision | 85.31% |
| Macro recall | 84.72% |
| Macro F1 | 84.72% |
| Weighted F1 | 84.75% |
| Top-3 accuracy | 96.79% |
| Cross-entropy loss | 0.5108 |
| Correct / incorrect | 211 / 38 |
| Descriptive Wilson 95% accuracy interval | 79.75%–88.68% |

### Class-wise performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Cover | 65.62% | 84.00% | 73.68% | 25 |
| Defense | 95.83% | 92.00% | 93.88% | 25 |
| Flick | 84.21% | 64.00% | 72.73% | 25 |
| Hook | 95.83% | 92.00% | 93.88% | 25 |
| Late cut | 86.96% | 80.00% | 83.33% | 25 |
| Lofted | 85.19% | 92.00% | 88.46% | 25 |
| Pull | 80.00% | 80.00% | 80.00% | 25 |
| Square cut | 79.17% | 79.17% | 79.17% | 24 |
| Straight | 88.00% | 88.00% | 88.00% | 25 |
| Sweep | 92.31% | 96.00% | 94.12% | 25 |

The largest confusion was flick classified as cover (six cases), followed by square cut classified as cover (four cases). Nine incorrect predictions had confidence above 90%; 30 of the 38 mistakes still included the correct class among the top three predictions. Confidence should therefore not be treated as certainty.

### Inference performance on the development laptop

| Measurement | Recorded result |
|---|---:|
| Mean model forward latency | 42.23 ms |
| P95 forward latency | 43.65 ms |
| Cached test throughput (batch 1) | 19.94 videos/s |
| Peak PyTorch allocated memory during evaluation | 161.81 MiB |
| Checkpoint size | 43.92 MiB |

These are measurements from RTX 3050 CUDA evaluation with cached inputs. They exclude raw-video decoding, pose tracking, Grad-CAM rendering, network transfer and browser playback. The original deployment notebook recorded about 0.75 s mean raw-video inference/processing latency on ten validation examples before the subsequent UI and pose upgrades. Neither figure guarantees current full-dashboard latency.

## Explainability and pose analysis

### Grad-CAM

Gradient-weighted Class Activation Mapping uses the classifier's convolutional activations and the gradients of a chosen class score to highlight spatial/temporal areas contributing to the prediction. It is designed to help inspect model behavior, not to prove that the network learned the correct cricket technique.

Notebook 13 inspected all 38 test errors plus ten correct examples, producing 86 maps with no zero maps or FP32 prediction mismatches in that run. The deployed interface provides clearer heatmap overlays on original video imagery for visual inspection.

### Batter skeleton and video playback

The dashboard uses a separate YOLO11n pose model (`yolo11n-pose.pt`) to detect human keypoints. Users manually select the batter from detected candidates rather than relying on automatic player identification; this reduces wrong-player selection in crowded cricket footage. The selected player's pose is tracked and rendered over the clip, with the original and processed video presented side by side.

- Pose landmarks describe estimated body joints, not exact three-dimensional joint positions.
- Selection or tracking may fail under occlusion, camera cuts or distant players.
- The system does not independently detect the exact bat–ball contact time.
- Pose extraction does not change classifier probabilities or the frozen checkpoint.

## Technology stack

| Layer | Technologies |
|---|---|
| Language and environment | Python 3.11.9, Windows, VS Code, Jupyter |
| Deep learning | PyTorch 2.7.0+cu128, Torchvision 0.22.0+cu128 |
| Video processing | OpenCV 4.11.0.86, FFmpeg / FFprobe |
| Pose estimation | Ultralytics YOLO11n pose, Ultralytics 8.3.230 |
| Numerical / ML tools | NumPy 1.26.4, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1 |
| Visualization | Matplotlib, Seaborn, Grad-CAM |
| Web application | Streamlit, Starlette, Uvicorn |
| Dataset acquisition | Hugging Face Hub |
| Development hardware | NVIDIA RTX 3050 Laptop GPU (4 GiB VRAM), 16 GB system RAM |

## Project structure

The following represents the working V2 layout after removing empty placeholders. Model weights, caches, source videos and generated reports may be kept outside a source-only Git repository and restored or regenerated locally.

```text
Cricket-Shot-Classification-V2/
├── .streamlit/
│   └── config.toml
├── configs/
│   ├── class_mapping.json
│   ├── deployment_config.json
│   └── project_config.json
├── data/
│   ├── downloads/
│   ├── manifests/
│   ├── processed/
│   └── raw/
│       └── cricketshot/
│           ├── train/
│           ├── val/
│           └── test/
├── models/
│   └── advanced_model_comparison/
│       └── mc3_18/
│           └── best_model.pth
├── notebooks/
│   └── (setup, training, evaluation and deployment notebooks)
├── results/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── advanced_video_models.py
│   ├── baseline_3d_cnn.py
│   ├── cricket_video_dataset.py
│   ├── explainability.py
│   ├── inference.py
│   ├── media_display.py
│   ├── pose_estimation.py
│   ├── pretrained_r3d18.py
│   └── video_preprocessing.py
├── .gitignore
├── app.py
├── README.md
├── README_DEPLOYMENT.md
├── requirements.txt
├── requirements-deployment.txt
├── smoke_test_media.py
└── yolo11n-pose.pt
```

The local `.venv/` and regenerated `__pycache__/` are omitted from this tree. Additional checkpoints and experiment directories are retained in the research workspace.

## Installation and configuration

### Prerequisites

- Python 3.11 (originally 3.11.9).
- Git or a local project copy.
- FFmpeg and FFprobe available on PATH, with H.264 (`libx264`) encoding support.
- NVIDIA CUDA-compatible GPU and driver recommended for training and interactive pose analysis. CPU inference is possible where supported by the application but can be slower.
- Sufficient storage for raw clips, caches and model checkpoints; several GiB of RAM should be free before training.

### Windows PowerShell setup

Obtain the project files and open PowerShell in the project root. The original development path was `D:\DL_PROJECT\Cricket-Shot-Classification-V2`; use your actual location.

For a new environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -r requirements-deployment.txt
python -m pip check
```

Use the project’s existing virtual environment if it is already working. Do not reinstall or upgrade CUDA wheels unnecessarily.

The targeted ASGI compatibility fix proposed and applied during development uses Streamlit 1.62.0, Starlette 1.10.0 and PyArrow 19.0.1 with NumPy 1.26.4. Ensure the final requirements file reflects the versions actually installed and validated, rather than an earlier broad Streamlit version range. If rebuilding, check that training and deployment requirements agree before installing; the notebook-era `requirements.txt` may require review for shared dependencies.

```powershell
python -m pip list | Select-String "streamlit|starlette|uvicorn|numpy|pyarrow|torch|torchvision"
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
ffmpeg -version
ffprobe -version
ffmpeg -encoders | Select-String libx264
```

If FFmpeg is installed but not found, add its installation `bin` directory to your user PATH and reopen VS Code. Avoid changing Python package versions to fix a PATH problem.

### Required inference artifacts

Restore these from the working project or generate them using the notebook workflow:

- `configs/deployment_config.json` and `configs/class_mapping.json`
- `models/advanced_model_comparison/mc3_18/best_model.pth`
- `yolo11n-pose.pt` (pose weights)

The deployment configuration must point to the selected checkpoint and match its architecture, class mapping and normalization. The selected classifier checkpoint has SHA-256:

```text
b1fa95a85f68661f122ead9a0eca5bc0a1c05eed9a8883a6c0f24988268941b3
```

Verify locally:

```powershell
Get-FileHash .\models\advanced_model_comparison\mc3_18\best_model.pth -Algorithm SHA256
```

### Download the trained model

The selected MC3-18 model is available in the GitHub Releases section.

- Architecture: MC3-18
- Model version: v2.0.0
- Test accuracy: 84.74%
- Test Macro F1: 84.72%
- Input: 32 RGB frames at 112 × 112 pixels
- Number of classes: 10

[Download Trained MC3-18 Model](https://github.com/priyanshu159/Cricket_Shot_Classification/releases/download/v2.0.0/best_model.pth)

After downloading, place the model file at:

models/advanced_model_comparison/mc3_18/best_model.pth

The application uses this checkpoint for inference.
No additional model training is required.

## Running the application

From the project root, using the active environment:

```powershell
python -m streamlit run app.py --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501).

### Dashboard workflow

1. Upload a supported, short cricket video.
2. Run classification and inspect the predicted shot, confidence and top-three alternatives.
3. Inspect the full ten-class probability distribution and Grad-CAM overlay.
4. Use the manual batter-selection controls to choose the correct player.
5. Generate the pose-annotated video.
6. Play the original and annotated clips side by side.

The original deployment configuration used a 50 MiB upload limit, 1,800 decoded frames maximum and a 90-second decode timeout. Updated deployment modules may enforce different or additional limits; the current configuration and interface determine accepted inputs.

### Temporary public demonstration using VS Code

1. Keep the Streamlit process running on port 8501.
2. Open the VS Code **Ports** view and select **Forward a Port**.
3. Enter port `8501`.
4. Sign in if prompted, then set the port visibility to **Public** only if you intend others to access the application.
5. Copy the forwarded HTTPS address and test it on another device.

The laptop, internet connection, server process and forwarding session must stay active. Public tunnels are for temporary demonstrations rather than reliable 24/7 hosting. Anyone with a public link may access the service; avoid confidential uploads, restrict sharing, and stop forwarding when the demonstration ends. The forwarded address is generated at runtime and is not a permanent project URL.

## Reproducing the experiments

The notebooks define the original research workflow. Execute them sequentially using the correct environment and **fresh output paths or backups** when regenerating existing artifacts.

| Notebook | Purpose |
|---|---|
| `00_project_setup.ipynb` | Environment, hardware, seeds and configuration |
| `01_dataset_download.ipynb` | Pinned acquisition, hashes and safe extraction |
| `02_dataset_integrity_and_cleaning.ipynb` | Metadata, full decoding, duplicate screening and clean manifests |
| `03_dataset_eda.ipynb` | Dataset distribution, video statistics and sampling decisions |
| `04_video_preprocessing.ipynb` | 8-frame caches and verification |
| `05_pytorch_dataset_pipeline.ipynb` | PyTorch datasets, augmentations and loader tests |
| `06_baseline_3d_cnn.ipynb` | Custom 3D CNN baseline |
| `07_pretrained_r3d18.ipynb` | Pretrained R3D-18 training |
| `08_temporal_sampling_experiments.ipynb` | 8-, 16- and 32-frame comparison |
| `09_advanced_model_comparison.ipynb` | MC3-18 and R(2+1)D-18 comparison; use the corrected version |
| `10_model_optimization.ipynb` | Targeted search and multi-seed stability |
| `12_final_model_evaluation.ipynb` | Evaluation of the frozen model on the cleaned test split |
| `13_error_analysis_and_explainability.ipynb` | Misclassification, confidence and Grad-CAM analysis |
| `14_inference_and_deployment.ipynb` | Deployment configuration, parity and inference verification |

Notebook 11 was optional and was not required by the completed V2 workflow.

Before running on another computer, adapt hardcoded project paths and kernel checks. Some notebooks intentionally assert hashes of the original completion records and checkpoints; regenerating reports, changing dependencies or retraining may change those hashes. Establish a new internally consistent experiment lineage rather than disabling integrity checks indiscriminately. Restore any output directories removed during cleanup if a notebook needs them. Notebook 14 generates an earlier version of deployment source; preserve the later working dashboard and pose modules before rerunning it.

Key evidence is stored under `results/reports/`, including dataset integrity and distribution reports, training histories, selected-model configuration, final evaluation, per-video predictions and error-analysis reports. The original deployment record predates later dashboard upgrades.

## Testing and troubleshooting

### Verification performed during development

- Raw dataset archive and extraction checksums verified.
- Clean manifests verified against retained and excluded records.
- Preprocessing completed successfully for all 1,682 retained clips.
- Training/validation cache integrity and class mappings verified.
- Frozen checkpoint validation macro F1 reproduced before final evaluation.
- Ten raw validation clips matched their cached inputs and predictions in the original deployment parity test.
- Invalid upload rejection and Grad-CAM smoke checks passed.
- Developer reported successful subsequent dashboard testing, media playback, skeleton generation and temporary public access.

The later interactive tests do not constitute a separate scored external benchmark.

### Local checks

```powershell
python -m pip check
python -m py_compile app.py
python -m py_compile src/inference.py src/video_preprocessing.py src/explainability.py src/pose_estimation.py src/media_display.py
python smoke_test_media.py
```

Use the media smoke test with any inputs or arguments required by the installed script. Then manually verify a supported upload, invalid-file handling, classification probabilities, Grad-CAM, manual batter selection and both video players.

| Symptom | Checks and action |
|---|---|
| FFmpeg or FFprobe not recognized | Verify executables and PATH; restart the terminal/VS Code. |
| Browser will not play output | Check H.264 encoding, final MP4 output and media rendering. |
| CUDA busy or unavailable | Close other GPU jobs, restart the process and check CUDA availability. |
| CUDA out of memory | Free GPU memory; use supported smaller batch sizes for training; avoid simultaneous heavy analyses. |
| ASGI response-start/body error | Check Streamlit/Starlette compatibility and the validated deployment dependency pins; restart the server. |
| NumPy/PyArrow import error | Check compatible wheels and preserve NumPy 1.26.4; run an actual import/conversion test, not only pip check. |
| Wrong person selected | Select the batter manually; reselect or retry if the tracker loses the player. |
| Public demo does not load | Verify port, tunnel visibility, active Streamlit process and network connection. |

Keep datasets, generated caches, virtual environments, temporary uploads, credentials and large checkpoints out of public Git history. Share reproducibility instructions and only those artifacts that may be redistributed. Keep lightweight evidence reports where appropriate.

## Limitations and future work

- Test metrics describe the cleaned original dataset and are not evidence of independent generalization to all cricket broadcasts. The original test partition had been examined during earlier project work, and automated duplicate screening can miss shared-source events.
- The classifier assumes a short clip containing a recognizable shot from one of the ten known classes. It does not localize shots in long matches or reliably reject unknown shots.
- The small dataset and near-perfect late-stage training performance indicate potential overfitting. Differences between similar strokes, angles and camera cuts remain challenging.
- Confidence is not fully calibrated (test ECE approximately 0.0593 with ten bins).
- Manual batter selection is required; pose tracking is sensitive to occlusion and camera changes. It is not a biomechanical diagnostic or exact contact detector.
- Inference performance depends on device, input length, decoding, pose workload and concurrent sessions.
- Improvements: collect a fresh labeled external benchmark, split by match/source, evaluate additional viewpoints, investigate contact-aware temporal crops and person-centric features, validate pose-based technique metrics, calibrate probabilities using validation data and explore resource-efficient hosting. Any further model selection should use new validation data without repeatedly tuning on the published test partition.

## Author and acknowledgements

**Priyanshu Kumar** — MCA, specialization in Generative AI, Alliance University, Bengaluru.

- GitHub: [priyanshu159](https://github.com/priyanshu159)
- Portfolio: [My Portfolio](https://priyanshu159.github.io/My-Portfolio/)

Thanks to the maintainers and contributors of the [Cricket Shot dataset](https://huggingface.co/datasets/rokmr/cricket-shot), PyTorch/Torchvision, OpenCV, FFmpeg, Hugging Face, Streamlit and Ultralytics.

The original dataset, pretrained models and dependencies retain their respective licenses and terms. A project-wide license has not been specified here; verify redistribution rights before publishing code, video assets or trained weights. Do not infer a license from this README.

## License

Copyright (c) 2026 Priyanshu Kumar.

The original project source code is licensed under the
GNU Affero General Public License v3.0 (AGPL-3.0).

See the [LICENSE](LICENSE) file for details.

### Third-Party Components

- Cricket Shot Dataset: Apache 2.0
- Ultralytics YOLO11n-pose: AGPL-3.0
- Other third-party libraries, pretrained weights and datasets
  remain subject to their respective licenses.
