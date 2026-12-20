import json
import math
import shutil
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np


def checked_source_size(width, height, config):
    """Bound source decoding; the separate processing limit triggers resizing."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError('Invalid source video dimensions')
    limit = int(config.get('max_source_pixels', 3840 * 2160))
    side_limit = int(config.get('max_source_dimension', 4096))
    if width * height > limit or max(width, height) > side_limit:
        raise ValueError('Source resolution exceeds the cloud input limit (up to 4K UHD equivalent). Please resize the video first.')
    return width, height


def validate_source_resolution(path, config):
    """Inspect dimensions before handing the upload to a video decoder."""
    path = Path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= config['max_upload_bytes']:
        raise ValueError('Empty or oversized video')
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise RuntimeError('FFprobe is required for cloud video validation')
    result = subprocess.run(
        [ffprobe, '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height', '-of', 'json', str(path)],
        capture_output=True, text=True, timeout=15
    )
    if result.returncode:
        raise ValueError('Could not inspect the uploaded video')
    streams = json.loads(result.stdout).get('streams', [])
    if not streams:
        raise ValueError('No usable video stream')
    return checked_source_size(streams[0].get('width', 0),
                               streams[0].get('height', 0), config)


def processing_dimensions(width, height, max_pixels):
    """Downscale by pixel area; preserve aspect ratio, never enlarge."""
    width, height, max_pixels = int(width), int(height), int(max_pixels)
    if min(width, height, max_pixels) <= 0:
        raise ValueError('Invalid processing dimensions')
    if width * height <= max_pixels:
        return width, height
    scale = math.sqrt(max_pixels / (width * height))
    new_w = max(1, math.floor(width * scale))
    new_h = max(1, math.floor(height * scale))
    if new_w * new_h > max_pixels:
        raise ValueError('Could not calculate safe resized dimensions')
    return new_w, new_h


def frame_for_processing(frame, meta):
    """Keep one coordinate system for classification, CAM and both pose stages."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Invalid decoded frame')
    actual = (frame.shape[1], frame.shape[0])
    source = (meta['source_width'], meta['source_height'])
    if actual != source:
        raise ValueError('Source dimensions changed during decoding')
    target = (meta['width'], meta['height'])
    if source == target:
        return frame
    return cv2.resize(frame, target, interpolation=cv2.INTER_AREA)


def preprocess(path, config):
    start = time.perf_counter()
    path = Path(path)
    validate_source_resolution(path, config)
    cap = cv2.VideoCapture(str(path))
    frames = []
    geometry = None
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video; unsupported or damaged codec')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        while True:
            if time.perf_counter() - start > config['max_decode_seconds']:
                raise ValueError('Decode time limit exceeded')
            ok, frame = cap.read()
            if not ok:
                break
            if len(frames) >= config['max_frames']:
                raise ValueError('Video exceeds decoded frame limit; trim to one shot')
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError('Invalid decoded frame')
            source_w, source_h = checked_source_size(frame.shape[1], frame.shape[0], config)
            if geometry is None:
                width, height = processing_dimensions(source_w, source_h, config['max_pixels'])
                geometry = {'source_width': source_w, 'source_height': source_h,
                            'width': width, 'height': height,
                            'resolution_resized': (source_w, source_h) != (width, height)}
            frame = frame_for_processing(frame, geometry)
            frames.append(cv2.cvtColor(cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    count = len(frames)
    if not count:
        raise ValueError('No usable video frames')
    idx = np.arange(32, dtype=np.int64) * (count - 1) // 31
    a = np.stack([frames[int(i)] for i in idx])
    return a, {**geometry, 'decoded_frames': count,
               'fps': fps if np.isfinite(fps) and fps > 0 else None,
               'sampled_indices': idx.tolist(), 'repeated_positions': 32 - len(set(idx.tolist())),
               'preprocessing_seconds': time.perf_counter() - start}


def original_samples(path, meta, max_width=960):
    """Read the six display frames with the classifier's processing geometry."""
    positions = np.linspace(0, 31, 6, dtype=int)
    wanted = {meta['sampled_indices'][int(i)] for i in positions}
    found = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for j in range(max(wanted) + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Could not recover original visualization frames')
            if j in wanted:
                frame = frame_for_processing(frame, meta)
                h, w = frame.shape[:2]
                scale = min(1., max_width / w, 720 / h)
                if scale < 1:
                    frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                                       interpolation=cv2.INTER_AREA)
                found[j] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return {int(i): found[meta['sampled_indices'][int(i)]] for i in positions}
