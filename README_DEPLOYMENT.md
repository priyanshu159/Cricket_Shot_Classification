# Cricket Shot Classification — Local Deployment

Use the existing Python (Cricket Shot V2) environment. Install Streamlit if missing:

```powershell
python -m pip install -r requirements-deployment.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Upload one short cricket shot. The application uses the frozen MC3-18 checkpoint; no training or internet model download is needed. Supported upload extensions do not guarantee codec support. The app is local only; do not expose it publicly without security hardening. Confidence is not calibrated certainty. Test accuracy 84.74%, Macro F1 84.72%, Top-3 96.79%; the test partition was previously examined in V1. No external holdout is available. Raw decoding can fail on corrupt or unsupported files and cannot always detect a truncated stream. Frame/time limits are best-effort, not a sandbox for untrusted files.
