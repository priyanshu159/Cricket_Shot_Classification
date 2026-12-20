import time
from pathlib import Path
import cv2
import numpy as np
def preprocess(path,config):
    start=time.perf_counter(); path=Path(path)
    if not path.is_file() or not 0<path.stat().st_size<=config['max_upload_bytes']: raise ValueError('Empty or oversized video')
    # Count actual decoded frames, not unreliable container metadata. Retain only resized frames.
    cap=cv2.VideoCapture(str(path)); frames=[]; shape=None
    try:
        if not cap.isOpened(): raise ValueError('Cannot open video; unsupported or damaged codec')
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        while True:
            if time.perf_counter()-start>config['max_decode_seconds']: raise ValueError('Decode time limit exceeded')
            ok,frame=cap.read()
            if not ok: break
            if len(frames)>=config['max_frames']: raise ValueError('Video exceeds decoded frame limit; trim to one shot')
            if frame is None or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8: raise ValueError('Invalid decoded frame')
            if frame.shape[0]*frame.shape[1]>config['max_pixels']: raise ValueError('Video resolution exceeds limit')
            if shape is None: shape=frame.shape
            if frame.shape!=shape: raise ValueError('Frame dimensions changed during decode')
            frames.append(cv2.cvtColor(cv2.resize(frame,(112,112),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
    finally: cap.release()
    count=len(frames)
    if not count: raise ValueError('No usable video frames')
    idx=np.arange(32,dtype=np.int64)*(count-1)//31
    a=np.stack([frames[int(i)] for i in idx]); del frames
    return a,{'decoded_frames':count,'fps':fps if np.isfinite(fps) and fps>0 else None,
              'width':shape[1],'height':shape[0],'sampled_indices':idx.tolist(),
              'repeated_positions':32-len(set(idx.tolist())),'preprocessing_seconds':time.perf_counter()-start}


def original_samples(path, meta, max_width=960):
    """Read only the six display frames, aligned to the unchanged model clip."""
    positions = np.linspace(0, 31, 6, dtype=int)
    wanted = {meta['sampled_indices'][int(i)] for i in positions}
    found = {}
    cap = cv2.VideoCapture(str(path))
    try:
        for j in range(max(wanted)+1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Could not recover original visualization frames')
            if j in wanted:
                h,w = frame.shape[:2]
                scale = min(1., max_width/w, 720/h)
                if scale < 1:
                    frame = cv2.resize(frame, (max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
                found[j] = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return {int(i):found[meta['sampled_indices'][int(i)]] for i in positions}
