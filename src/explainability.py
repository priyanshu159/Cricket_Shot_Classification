import numpy as np
import cv2
import torch
import torch.nn.functional as F
def explain(predictor,clip,target,original_frames=None):
    if not 0<=int(target)<10: raise ValueError('Invalid target')
    with predictor.lock, torch.enable_grad():
        x=predictor.tensor(clip).detach().requires_grad_(True); acts=[]
        hook=predictor.model.layer4.register_forward_hook(lambda m,i,o:acts.append(o))
        try:
            z=predictor.model(x); a=acts[0]; g=torch.autograd.grad(z[0,int(target)],a)[0]
            cam=(g.mean((2,3,4),keepdim=True)*a).sum(1,keepdim=True).relu()
            cam=F.interpolate(cam,size=(32,112,112),mode='trilinear',align_corners=False)[0,0]
            if not torch.isfinite(cam).all() or not torch.isfinite(z).all(): raise RuntimeError('Invalid Grad-CAM output')
            peak=float(cam.max().detach()); cam=(cam/peak if peak>0 else cam).detach().cpu().numpy()
            tiles=[]
            for i in np.linspace(0,31,6,dtype=int):
                base = clip[i] if original_frames is None else original_frames[int(i)]
                h,w = base.shape[:2]
                activation = np.clip(cv2.resize(cam[i],(w,h),interpolation=cv2.INTER_CUBIC),0,1)
                heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(activation*255),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
                alpha = (.35*activation)[...,None]
                tile = np.uint8(np.clip(base*(1-alpha)+heat*alpha,0,255))
                cv2.putText(tile,str(i+1),(8,max(18,h//12)),cv2.FONT_HERSHEY_SIMPLEX,max(.4,w/800),(255,255,255),max(1,w//400),cv2.LINE_AA)
                tiles.append(tile)
            return {'overlay':np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]),'zero_map':peak==0,
                    'fp32_predicted_index':int(z.argmax(1).item())}
        finally: hook.remove()
