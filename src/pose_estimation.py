"""Independent 2-D pose analysis. Never modifies the cricket classifier."""
import csv
import io
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import time
import threading
from .media_display import verified_mp4, png_bytes
from .video_preprocessing import frame_for_processing

EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
MAX_POSE_FRAMES = 300

class PoseEstimator:
    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO('yolo11n-pose.pt')
        self.device = 'cpu'
        self.lock = threading.RLock()
        if torch.cuda.is_available():
            try:
                torch.zeros(1, device='cuda'); self.device = 'cuda:0'
            except RuntimeError:
                pass
        self.fallback_reason = None

    @torch.inference_mode()
    def detect(self, frame, imgsz=640):
        with self.lock:
            def run():
                return self.model.predict(frame, imgsz=imgsz, conf=.30,
                    device=self.device, half=self.device != 'cpu', verbose=False,
                    max_det=20)[0]
            try:
                r = run()
            except RuntimeError as exc:
                if self.device == 'cpu' or not any(x in str(exc).lower() for x in ('cuda','cudnn','out of memory','cublas')):
                    raise
                self.fallback_reason = str(exc)
                self.device = 'cpu'
                self.model.to('cpu').float()
                self.model.predictor = None
                torch.cuda.empty_cache()
                r = run()
            if r.keypoints is None or r.keypoints.conf is None:
                return dict(boxes=np.empty((0,4)), scores=np.empty(0), keypoints=np.empty((0,17,2)), keypoints_scores=np.empty((0,17)))
            return dict(boxes=r.boxes.xyxy.cpu().numpy(), scores=r.boxes.conf.cpu().numpy(),
                        keypoints=r.keypoints.xy.cpu().numpy(), keypoints_scores=r.keypoints.conf.cpu().numpy())


def manual_candidates(path, estimator, meta, imgsz=640, progress=None):
    """Detect people in frame one; never select a cricket role automatically."""
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError('Could not decode the first frame.')
        frame = frame_for_processing(frame, meta)
        det = estimator.detect(frame, imgsz)
    finally:
        cap.release()
    boxes = det['boxes'].tolist()
    if not boxes:
        raise ValueError('No people detected in the first frame. Try higher pose quality or trim the start of the video.')
    image = frame.copy()
    for j, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = map(int, box)
        color = (0, 255, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, str(j), (x1, max(20, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2, cv2.LINE_AA)
    if progress:
        progress(1.0)
    return dict(image=cv2.cvtColor(display_frame(image), cv2.COLOR_BGR2RGB),
                boxes=boxes, cache={0: det}, imgsz=imgsz)


def display_frame(frame):
    h,w = frame.shape[:2]
    scale = min(1., 960/w, 720/h)
    # Even dimensions for yuv420p encoding.
    size = (max(2,int(w*scale)//2*2),max(2,int(h*scale)//2*2))
    return cv2.resize(frame,size,interpolation=cv2.INTER_AREA) if size!=(w,h) else frame.copy()


def iou(box, boxes):
    lo = np.maximum(box[:2],boxes[:,:2]); hi = np.minimum(box[2:],boxes[:,2:])
    inter = np.prod(np.maximum(hi-lo,0),axis=1)
    area = np.prod(np.maximum(box[2:]-box[:2],0))
    areas = np.prod(np.maximum(boxes[:,2:]-boxes[:,:2],0),axis=1)
    return inter/np.maximum(area+areas-inter,1e-6)


def match(box, boxes):
    if not len(boxes): return None
    scores = iou(np.asarray(box),boxes)
    order = np.argsort(scores)[::-1]
    best = int(order[0])
    if scores[best] < .20 or (len(order)>1 and scores[best]-scores[order[1]]<.10): return None
    return best


def angle(a,b,c):
    u=a-b; v=c-b; norm=np.linalg.norm(u)*np.linalg.norm(v)
    if norm<1e-6:return None
    return round(math.degrees(math.acos(float(np.clip(np.dot(u,v)/norm,-1,1)))),2)


def annotate(frame, points, scores):
    # YOLO landmark confidence threshold; not calibrated.
    h,w=frame.shape[:2]; xy=points[:,:2]
    valid=(scores>=.45)&np.isfinite(xy).all(axis=1)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    for a,b in EDGES:
        if valid[a] and valid[b]:cv2.line(frame,tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)),(40,255,50),2,cv2.LINE_AA)
    for i in np.flatnonzero(valid):cv2.circle(frame,tuple(np.rint(xy[i]).astype(int)),3,(0,180,255),-1,cv2.LINE_AA)
    angles={}
    for name,ids in {'left_elbow':(5,7,9),'right_elbow':(6,8,10),'left_knee':(11,13,15),'right_knee':(12,14,16)}.items():
        angles[name]=angle(*xy[list(ids)]) if valid[list(ids)].all() else None
    return angles,int(valid.sum())


def encode_comparison(path, estimator, selected_box, meta, progress=None, imgsz=640, cache=None):
    """One CFR H.264 video, identical decoded frame on both sides. No audio."""
    start=time.perf_counter(); cache=cache or {}
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:raise RuntimeError('FFmpeg not found on PATH; run ffmpeg -version in your terminal')
    count=int(meta['decoded_frames']); fps=meta['fps']
    if not 0<count<=MAX_POSE_FRAMES:raise ValueError('Pose analysis supports up to 300 decoded frames; trim the clip first')
    if fps is None or not 1<=fps<=120:raise ValueError('Valid source FPS required for pose video')
    cap=cv2.VideoCapture(str(path)); writer=None; rows=[]; last=np.asarray(selected_box); misses=0; preview_png=None
    with tempfile.TemporaryDirectory() as d:
        raw=Path(d)/'comparison_raw.mp4'; final=Path(d)/'comparison.mp4'
        try:
            for i in range(count):
                ok,frame=cap.read()
                if not ok:raise ValueError('Pose decode ended earlier than classification decode')
                frame=frame_for_processing(frame, meta)
                original=display_frame(frame); annotated=frame.copy()
                row={'frame':i+1,'time_seconds':round(i/fps,4),'status':'tracking_lost','valid_joints':0,'left_elbow':None,'right_elbow':None,'left_knee':None,'right_knee':None}
                # Allow short detection gaps; never draw an invented pose.
                if misses < 5:
                    det=cache[i] if i in cache else estimator.detect(frame,imgsz)
                    j=match(last,det['boxes'])
                    if j is None:
                        misses+=1
                    else:
                        misses=0; last=det['boxes'][j]
                        angles,n=annotate(annotated,det['keypoints'][j],det['keypoints_scores'][j])
                        row.update(angles); row.update(status='tracked' if n else 'no_reliable_joints',valid_joints=n)
                        if n and preview_png is None:
                            preview_png=png_bytes(cv2.cvtColor(display_frame(annotated),cv2.COLOR_BGR2RGB))
                if row['status']!='tracked':
                    cv2.putText(annotated,'Pose unavailable',(12,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
                pair=np.hstack((original,display_frame(annotated)))
                h,w=original.shape[:2]
                for x,label in [(10,'Original'),(w+10,'Batter pose')]:
                    cv2.rectangle(pair,(x,4),(x+150,28),(20,20,20),-1);cv2.putText(pair,label,(x+3,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                if writer is None:
                    writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(2*w,h))
                    if not writer.isOpened():raise RuntimeError('Could not initialize video writer')
                writer.write(pair); rows.append(row)
                if progress:progress((i+1)/count)
            if cap.read()[0]:raise ValueError('Pose decode count differs from classification')
        finally:
            cap.release()
            if writer is not None:writer.release()
        proc=subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(raw),'-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(final)],capture_output=True,text=True,timeout=180)
        if proc.returncode or not final.is_file() or not final.stat().st_size:raise RuntimeError('H.264 encoding failed: '+proc.stderr[-1000:])
        video=verified_mp4(final)
    buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return {'video':video,'preview_png':preview_png,'csv':buf.getvalue(),'tracked_frames':sum(r['status']=='tracked' for r in rows),'total_frames':count,'rows':rows,'elapsed':time.perf_counter()-start,'device':estimator.device,'fallback_reason':estimator.fallback_reason}
