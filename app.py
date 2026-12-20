import tempfile, time, hashlib
from html import escape
import math
from pathlib import Path
import streamlit as st
from src.inference import Predictor
from src.cloud_setup import prepare_cloud_model
from src.video_preprocessing import preprocess, original_samples, validate_source_resolution
from src.pose_estimation import PoseEstimator, manual_candidates, encode_comparison, MAX_POSE_FRAMES
from src.explainability import explain
from src.media_display import h264_preview, png_bytes, show_media
st.set_page_config(page_title='Cricket Shot Classification',page_icon='🏏',layout='wide')
st.markdown('<style>\n.stApp {background: radial-gradient(ellipse at 90% 0%, #e0f5ee 0%, #f5f8fc 48%); color:#20344a;}\n[data-testid="stSidebar"] {background:#edf5f7; border-right:1px solid #d6e3e9;}\n[data-testid="stHeader"] {background:rgba(245,248,252,.94);}\n.block-container {max-width:1440px; padding-top:2.8rem; padding-bottom:3rem;}\n[data-testid="stMetric"] {background:#ffffff; border:1px solid #dbe7ee; border-top:3px solid #158477; border-radius:14px; padding:16px 20px; box-shadow:0 4px 14px #20344a08;}\n[data-testid="stMetricValue"] {color:#126d65; font-weight:700;}\n[data-testid="stFileUploaderDropzone"] {background:#ffffff; border:1px dashed #8cb7b4; border-radius:12px;}\n.stButton button, .stDownloadButton button {border-radius:10px; font-weight:600; min-height:42px;}\n.stButton button[kind="primary"] {background:#087c70; border-color:#087c70; color:white;}\n.stButton button[kind="primary"]:hover {background:#06655b; border-color:#06655b; color:white;}\n.stButton button:disabled {opacity:.5;}\n[data-testid="stTabs"] [role="tablist"] {gap:12px; border-bottom:1px solid #d6e3e9;}\n[data-testid="stTabs"] [role="tab"] {font-weight:600; padding:12px 16px;}\n\niframe {border-radius:12px;}\n.cs-hero {padding:30px 32px; border:1px solid #c9e4dc; border-radius:20px; background:linear-gradient(115deg,#ffffff 0%,#e8f7f0 63%,#e8efff 100%); margin-bottom:22px; box-shadow:0 8px 24px #20344a08;}\n.cs-hero .eyebrow {font-size:.75rem; font-weight:700; letter-spacing:.16em; color:#087c70;}\n.cs-hero h1 {font-size:clamp(1.7rem,3vw,2.6rem); margin:8px 0; color:#20344a; line-height:1.2;}\n.cs-hero p {color:#50647a; margin:0;}\n.cs-section {font-size:.72rem; font-weight:700; letter-spacing:.14em; color:#087c70; margin:1rem 0 .3rem;}\n</style>', unsafe_allow_html=True)
st.markdown('<div class="cs-hero"><div class="eyebrow">CRICKET VISION / ANALYTICS STUDIO</div><h1>Cricket Shot Classification</h1><p>Video intelligence · MC3-18 classification · Explainable AI · Batter biomechanics</p></div>', unsafe_allow_html=True)
def render_bar(container, value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('Progress value must be finite')
    pct = 100 * max(0.0, min(1.0, value))
    container.markdown(
        f'<div style="margin:0 0 14px;color:#20344a">'
        f'<div style="margin-bottom:7px;font-size:.95rem">{escape(str(label))}</div>'
        f'<div role="progressbar" aria-label="{escape(str(label), quote=True)}" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{pct:.6f}" '
        f'style="height:10px;width:100%;background:#dce3e9;border-radius:999px;overflow:hidden">'
        f'<div style="height:100%;width:{pct:.6f}%;background:#111111;border-radius:999px"></div>'
        '</div></div>', unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    prepare_cloud_model()
    return Predictor(device='cpu')
@st.cache_resource
def load_pose(): return PoseEstimator()
try: predictor=load_predictor()
except Exception as exc:
    st.error(f'Model could not be loaded: {exc}'); st.stop()
with st.sidebar:
    st.header('Model overview')
    st.caption('MC3-18 • 10 shot classes • 32 frames')
    st.metric('Test accuracy','84.74%'); st.metric('Top-3 accuracy','96.79%')
    st.metric('Test macro F1','84.72%')
    st.divider()
    st.markdown('**Analysis workflow**')
    st.markdown('1. Upload a clip\n2. Classify the shot\n3. Inspect Grad-CAM\n4. Select batter and track pose')
    st.write(f'Device: {predictor.device}'); st.caption('Previously examined test partition; not an independent external benchmark.')
st.markdown('<div class="cs-section">01 / VIDEO WORKSPACE</div>', unsafe_allow_html=True)
st.info('Cloud demo: use a short single-shot clip (up to 20 MiB, 300 frames, 4K UHD equivalent). High-resolution frames are automatically resized to 1080p-equivalent pixel area before analysis. CPU inference and skeleton generation may take time. This model does not detect whether a clip contains cricket or multiple shots.')
file=st.file_uploader('Upload a video',type=['mp4','avi','mov','mkv','webm'])
if file is None:
    for key in ('result','cam','pose_candidates','pose_output','token','batter_choice','preview','preview_error'): st.session_state.pop(key,None)
    st.stop()
if file.size>predictor.config['max_upload_bytes']:
    st.error(f"Maximum upload size is {predictor.config['max_upload_bytes'] // (1024**2)} MiB."); st.stop()
data=file.getvalue(); token='cloud-auto-resize-v2:'+hashlib.sha256(data).hexdigest()
if st.session_state.get('token')!=token:
    for key in ('result','cam','pose_candidates','pose_output','batter_choice','preview','preview_error'): st.session_state.pop(key,None)
    st.session_state['token']=token
# Preview is bounded; classification, CAM and pose share per-frame processing geometry.
if 'preview' not in st.session_state and 'preview_error' not in st.session_state:
    try:
        with st.spinner('Preparing browser-compatible video preview...'), tempfile.TemporaryDirectory() as d:
            path=Path(d)/('upload'+Path(file.name).suffix.lower()); path.write_bytes(data)
            validate_source_resolution(path,predictor.config)
            st.session_state['preview']=h264_preview(path,Path(d)/'preview.mp4')
    except Exception as exc:
        st.session_state['preview_error']=str(exc)
if 'preview' in st.session_state:
    show_media(st,st.session_state['preview'],'video/mp4','Browser-compatible preview (silent; up to 15 seconds or 300 frames).','original_preview.mp4')
else:
    st.warning('Preview failed: '+st.session_state['preview_error']+'. Classification can still work.')
    if st.button('Retry preview'):
        st.session_state.pop('preview_error',None); st.rerun()
if st.button('Classify shot',type='primary'):
    for key in ('result','cam','pose_candidates','pose_output','batter_choice'): st.session_state.pop(key,None)
    try:
        with st.spinner('Decoding and classifying video...'):
            start=time.perf_counter()
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/('upload'+Path(file.name).suffix.lower()); path.write_bytes(data)
                clip,meta=preprocess(path,predictor.config)
                result=predictor.predict(clip)
            st.session_state['result']=(clip,meta,result,time.perf_counter()-start)
    except Exception as exc: st.error(f'Classification failed: {exc}')
if 'result' in st.session_state:
    clip,meta,result,elapsed=st.session_state['result']
    if meta.get('resolution_resized'):
        st.info(f"Automatically resized {meta['source_width']} × {meta['source_height']} to {meta['width']} × {meta['height']} for analysis. The uploaded video is unchanged.")
    a,b,c=st.columns(3); a.metric('Predicted shot',result['predicted_class'].replace('_',' ').title()); b.metric('Model confidence',f"{result['confidence']:.1%}"); c.metric('End-to-end time',f'{elapsed:.2f} s')
    st.markdown('<div class="cs-section">02 / ANALYSIS WORKSPACE</div>', unsafe_allow_html=True)
    predictions_tab, explain_tab, pose_tab = st.tabs(['Shot probabilities', 'Grad-CAM explanation', 'Batter pose & movement'])
    with predictions_tab:
        st.caption('Confidence is an uncalibrated model score, not guaranteed correctness.')
        st.subheader('Top three predictions')
        for item in result['top3']:
            render_bar(st,item['confidence'],f"{item['class'].replace('_',' ').title()} — {item['confidence']:.2%}")
        st.divider()
        st.subheader('All class probabilities')
        for label,prob in sorted(result['probabilities'].items(),key=lambda x:-x[1]):
            render_bar(st,prob,f'{label.replace(chr(95), chr(32)).title()} — {prob:.2%}')
        st.write(f"Decoded frames: {meta['decoded_frames']} · Sampled: 32 · Repeated positions: {meta['repeated_positions']}")
        if meta['repeated_positions']: st.warning('Short clip: some sampled frames were repeated.')
    with explain_tab:
        st.subheader('Model attention')
        st.caption('Explore the regions that influenced the predicted shot.')
        if st.button('Generate high-resolution Grad-CAM'):
            try:
                with st.spinner('Computing explanation...'), tempfile.TemporaryDirectory() as d:
                    path=Path(d)/('upload'+Path(file.name).suffix.lower()); path.write_bytes(data)
                    frames=original_samples(path,meta)
                    cam=explain(predictor,clip,result['predicted_index'],frames)
                    cam['png']=png_bytes(cam.pop('overlay'))
                    st.session_state['cam']=cam
            except Exception as exc: st.error(f'Explanation failed: {exc}')
        if 'cam' in st.session_state:
            cam=st.session_state['cam']
            show_media(st,cam['png'],'image/png','Six sampled-frame positions; full-precision Grad-CAM','gradcam.png',height=540)
            if cam['zero_map']: st.warning('No positive activation map for this target.')
            if cam['fp32_predicted_index']!=result['predicted_index']: st.warning('Full-precision prediction differs from mixed precision.')
            st.caption('Sharper source frames do not increase the spatial resolution of the model activation map.')
    with pose_tab:
        st.header('Batter skeleton and posture')
        st.caption('Detect people, then choose the striking batter using the numbered boxes. Joint angles are 2-D.')
        mode=st.selectbox('Pose quality', ['Fast (416)','Balanced (640)','High quality (960)'])
        imgsz={'Balanced (640)':640,'Fast (416)':416,'High quality (960)':960}[mode]
        if st.session_state.get('pose_mode')!=mode:
            for key in ('pose_candidates','pose_output','batter_choice'): st.session_state.pop(key,None)
            st.session_state['pose_mode']=mode
        if meta['decoded_frames']>MAX_POSE_FRAMES:
            st.warning('Trim the clip to at most 300 decoded frames for pose analysis.')
        else:
            if st.button('Detect people in first frame', type='primary'):
                for key in ('pose_candidates','pose_output','batter_choice'):
                    st.session_state.pop(key,None)
                try:
                    with st.spinner('Detecting people...'), tempfile.TemporaryDirectory() as d:
                        path=Path(d)/('upload'+Path(file.name).suffix.lower()); path.write_bytes(data)
                        est=load_pose()
                        with est.lock:
                            cand=manual_candidates(path,est,meta,imgsz)
                        cand['png']=png_bytes(cand.pop('image'))
                        st.session_state['pose_candidates']=cand
                except Exception as exc:
                    st.error(f'Person detection failed: {exc}')
            if 'pose_candidates' in st.session_state:
                cand=st.session_state['pose_candidates']; boxes=cand['boxes']
                show_media(st,cand['png'],'image/png','Choose the numbered box containing the striking batter.','batter_selection.png')
                selected=st.selectbox('Batter number', list(range(1,len(boxes)+1)),
                                      index=None, placeholder='Select the batter number', key='batter_choice')
                # Never display an old result under a newly selected person.
                if 'pose_output' in st.session_state and st.session_state['pose_output'][0]!=selected:
                    st.session_state.pop('pose_output',None)
                if st.button('Generate skeleton for selected batter',type='primary',disabled=selected is None):
                    st.session_state.pop('pose_output',None); progress=st.empty()
                    def update_progress(value):
                        render_bar(progress,value,f'Processing frames — {value:.0%}')
                    update_progress(0.0)
                    try:
                        with st.spinner(f'Tracking person {selected} and generating skeleton...'), tempfile.TemporaryDirectory() as d:
                            path=Path(d)/('upload'+Path(file.name).suffix.lower()); path.write_bytes(data)
                            est=load_pose()
                            with est.lock:
                                output=encode_comparison(path,est,boxes[selected-1],meta,update_progress,imgsz,cand['cache'])
                            st.session_state['pose_output']=(selected,output)
                    except Exception as exc:
                        st.error(f'Pose analysis failed: {exc}')
                    finally:
                        progress.empty()
            if 'pose_output' in st.session_state:
                choice,output=st.session_state['pose_output']
                st.subheader('Original video | Skeleton movement')
                show_media(st,output['video'],'video/mp4','Synchronized original and skeleton video (silent).','batter_comparison.mp4')
                if output.get('preview_png'):
                    show_media(st,output['preview_png'],'image/png','Example frame with detected joints.','skeleton_preview.png')
                if not output['tracked_frames']: st.error('No reliable skeleton was generated. Try Balanced/High quality or correct the batter selection.')
                st.caption(f"Person {choice} · {output['device']} · rendering {output['elapsed']:.2f} s (excludes initial identification/model loading) · {output['tracked_frames']}/{output['total_frames']} tracked frames")
                if output['fallback_reason']: st.warning('CUDA pose inference failed; CPU fallback used.')
                if output['tracked_frames']<output['total_frames']: st.warning('Some frames have missing or ambiguous tracking. No missing joints are fabricated.')
                frame_number=st.slider('Inspect joint angles at frame',1,output['total_frames'],1) if output['total_frames']>1 else 1
                row=output['rows'][frame_number-1]
                st.write(f"Frame {frame_number} · {row['time_seconds']:.2f} s · {row['status']}")
                cols=st.columns(4)
                for col,key in zip(cols,('left_elbow','right_elbow','left_knee','right_knee')):
                    value=row[key]; col.metric(key.replace('_',' ').title(),f'{value:.1f}°' if value is not None else 'Unavailable')
                st.download_button('Download joint angles CSV',output['csv'],'batter_joint_angles.csv','text/csv')
                st.caption('Angles are image-plane estimates. The combined video is silent and uses the source reported FPS.')
