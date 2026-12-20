# Cloud automatic resolution handling

Apply only to `cloud-deployment`, not the original CUDA research branch `main`.
The existing checkpoint, class mapping, model input (32 RGB frames at 112x112),
normalization and architecture checksum are unchanged.

The decoder accepts up to a 4K UHD-equivalent 8,294,400 source pixels and a
maximum source side of 4096, retaining the 20 MiB upload limit and 300 decoded
frame limit. After decoding, frames larger than 2,073,600 pixels are uniformly
resized, preserving aspect ratio up to integer rounding, before classification,
Grad-CAM sampling and both stages of pose analysis. Lower-resolution frames
take the existing path unchanged. There is no intermediate re-encoding of the
model input, no frame deletion/resampling, and no modification to the source
upload. The browser preview is separately bounded to 960x720, 15 seconds and
300 frames. FFprobe inspects the upload before preview or classification.

A 4K decode can still use considerable resources. Higher-resolution inputs may
be slower, and extra resizing can slightly change scores versus the previous
direct native-to-112 resize. Existing evaluation metrics refer to the original
evaluation protocol, not an independently reevaluated cloud variant.
No promise of unlimited video resolution or memory is made.

Run `python test_cloud_resize.py` locally on the cloud branch with the existing
Python environment, OpenCV, FFmpeg and FFprobe. This generates temporary
synthetic videos only, checks frame count, color conversion, shape, portrait
and landscape resizing and source limits. Restart/redeploy the cloud app
after pushing and test a short real 1440p or 4K cricket clip including the
CAM and both pose stages.

Worker validation: Python syntax, geometry logic with a stubbed OpenCV resize,
actual FFprobe and FFmpeg bounded preview tests passed. OpenCV was not
installed in the preparation environment; real OpenCV smoke tests and
end-to-end Streamlit tests still need to be run.
