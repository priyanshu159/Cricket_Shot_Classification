"""Browser-compatible media, with inline delivery independent of Streamlit media URLs."""
import base64
import html
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np

MAX_INLINE_BYTES = 12 * 1024 * 1024


def png_bytes(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError('Expected a nonempty RGB uint8 image')
    ok, buf = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok: raise RuntimeError('PNG encoding failed')
    return buf.tobytes()


def h264_preview(source, target):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('FFmpeg is not on PATH. Restart VS Code after installation.')
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-threads', '2', '-i', str(source),
               '-map', '0:v:0', '-an', '-t', '15', '-frames:v', '300', '-vf', "scale=w='min(960,iw)':h='min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
               '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(target)]
    p = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if p.returncode: raise RuntimeError('FFmpeg preview conversion failed: '+p.stderr[-1500:])
    return verified_mp4(target)


def verified_mp4(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size < 32: raise RuntimeError('Empty video output')
    data = path.read_bytes()
    if data[4:8] != b'ftyp': raise RuntimeError('Output is not an MP4 container')
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok or frame is None: raise RuntimeError('Encoded video cannot be decoded')
    finally: cap.release()
    return data


def inline_markup(data, kind, caption=''):
    if kind not in ('image/png', 'video/mp4'): raise ValueError('Unsupported media type')
    if not isinstance(data, bytes) or not data: raise ValueError('Empty media')
    if len(data) > MAX_INLINE_BYTES: raise ValueError('Media too large for inline delivery')
    uri = 'data:'+kind+';base64,'+base64.b64encode(data).decode('ascii')
    if kind == 'image/png':
        tag = f'<img src="{uri}" alt="Generated image">'
    else:
        tag = f'<video controls playsinline preload="metadata" src="{uri}"></video>'
    return ('<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<style>html,body{margin:0;width:100%;height:100%;overflow:hidden;}'
            'body{background:#f1f6fa;color:#20344a;font:14px sans-serif;}'
            'main{box-sizing:border-box;width:100%;height:100%;display:flex;align-items:center;justify-content:center;padding:4px;}'
            'img,video{display:block;width:100%;height:100%;min-width:0;min-height:0;object-fit:contain;}'
            '</style></head><body><main>'+tag+'</main></body></html>')


def show_media(st, data, kind, caption, filename, height=420):
    # Direct data URI avoids transient /media/ URLs, including after reruns.
    if len(data) <= MAX_INLINE_BYTES:
        import streamlit.components.v1 as components
        components.html(inline_markup(data, kind), height=height, scrolling=True)
    else:
        st.warning('Large media: using Streamlit native delivery. Download if playback fails.')
        if kind == 'image/png': st.image(data)
        else: st.video(data, format=kind)
    st.caption(caption)
    st.download_button('Download '+filename, data, filename, kind, key='download_'+filename)
