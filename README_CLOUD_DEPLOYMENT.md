# Free CPU cloud demo

Deploy only the `cloud-deployment` branch on Streamlit Community Cloud using Python 3.11 and entrypoint `app.py`. The `main` branch remains the original Windows/CUDA research and local app workflow.

The CPU branch installs FFmpeg via `packages.txt`, downloads the public v2.0.0 MC3-18 release asset at first use, and verifies the original checkpoint SHA-256 before loading it. The architecture hash is the verified Linux LF version of the original Windows CRLF source; no architecture, training weights, class ordering or normalization changed.

The public demo caps uploads at 20 MiB, 300 decoded frames and 1920×1080-equivalent pixel count; its browser preview is limited to 15 seconds. Pose defaults to Fast (416). The separate Ultralytics pose model is obtained by the existing YOLO loader when first requested. All three ML functions remain available, but CPU Grad-CAM/pose workloads may exceed the free host's variable memory/CPU limits.

Do not run or overwrite the original research notebooks on this branch. Do not change main's training requirements. No dataset, credentials or checkpoints are committed. The classifier asset must be published and downloadable without authentication. If its SHA-256 differs, deployment fails rather than using another model.

Test first with a short, authorized 1–3 second MP4 (720p). Verify classification, Grad-CAM, manual batter selection, skeleton playback and invalid input rejection. Free hosting may sleep and is not guaranteed to handle concurrent sessions.
