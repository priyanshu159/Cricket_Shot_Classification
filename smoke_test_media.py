"""Synthetic video regression: no trained weights or GPU required."""
import tempfile, base64
from pathlib import Path
import cv2
import numpy as np
from src.media_display import h264_preview, png_bytes, inline_markup
from src.pose_estimation import manual_candidates, encode_comparison
from src.video_preprocessing import preprocess, original_samples
class MockPose:
    device='mock'; fallback_reason=None
    def __init__(self): self.calls=0
    def detect(self, frame, imgsz=640):
        self.calls+=1
        return {'boxes':np.array([[10,35,70,145],[100,35,160,145]],dtype=float),'scores':np.array([.99,.98]),'keypoints':np.array([[[20+(i%4)*10,45+i*4] for i in range(17)],[[110+(i%4)*10,45+i*4] for i in range(17)]],dtype=float),'keypoints_scores':np.ones((2,17))}
with tempfile.TemporaryDirectory() as d:
    d=Path(d); p=d/'input.mp4'; w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),25,(320,180)); assert w.isOpened()
    for i in range(12):
        f=np.zeros((180,320,3),np.uint8); cv2.rectangle(f,(100,35),(160,145),(80,180,220),-1); w.write(f)
    w.release()
    config=dict(max_upload_bytes=50*1024**2,max_decode_seconds=30,max_frames=1800,max_pixels=1920*1080)
    clip,meta=preprocess(p,config); assert clip.shape==(32,112,112,3)
    assert len(original_samples(p,meta))==6
    preview=h264_preview(p,d/'preview.mp4'); assert 'data:video/mp4;base64,' in inline_markup(preview,'video/mp4')
    est=MockPose(); cand=manual_candidates(p,est,meta); assert len(cand['boxes'])==2 and 'selected' not in cand and est.calls==1
    png=png_bytes(cand['image']); assert png.startswith(b'\x89PNG'); assert 'data:image/png;base64,' in inline_markup(png,'image/png')
    output=encode_comparison(p,est,cand['boxes'][1],meta,cache=cand['cache']); assert output['tracked_frames']==12; assert output['preview_png'].startswith(b'\x89PNG'); assert output['video'][4:8]==b'ftyp'
    (d/'out.mp4').write_bytes(output['video']); cap=cv2.VideoCapture(str(d/'out.mp4')); n=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        assert frame.shape==(180,640,3); n+=1
    cap.release(); assert n==12
    print('PASS: preprocessing, preview conversion, PNG, inline HTML, manual selection (mock), skeleton rendering and all 12 synchronized frames')
