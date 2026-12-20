from pathlib import Path
import hashlib, json, time, threading
import numpy as np
import torch
from .advanced_video_models import build_model
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
class Predictor:
    def __init__(self, device=None):
        self.config=json.loads((ROOT/'configs/deployment_config.json').read_text(encoding='utf-8'))
        self.names=self.config['class_names']
        mapping=json.loads((ROOT/'configs/class_mapping.json').read_text(encoding='utf-8'))
        if mapping!={str(i):s for i,s in enumerate(self.names)}: raise ValueError('Class mapping mismatch')
        p=(ROOT/self.config['checkpoint']).resolve()
        if not p.is_relative_to(ROOT) or digest(p)!=self.config['checkpoint_sha256']: raise ValueError('Checkpoint verification failed')
        if digest(ROOT/'src/advanced_video_models.py')!=self.config['architecture_module_sha256']: raise ValueError('Architecture verification failed')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.amp=self.device.type=='cuda'; self.lock=threading.RLock()
        self.model=build_model('mc3_18',pretrained=False,dropout=self.config['dropout'])
        self.model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.mean=torch.tensor(self.config['mean'],device=self.device).view(1,3,1,1,1)
        self.std=torch.tensor(self.config['std'],device=self.device).view(1,3,1,1,1)
    def tensor(self,a):
        if a.shape!=(32,112,112,3) or a.dtype!=np.uint8: raise ValueError('Invalid input clip')
        x=torch.from_numpy(a).permute(3,0,1,2).contiguous().unsqueeze(0).float().div_(255).to(self.device)
        return (x-self.mean)/self.std
    def sync(self):
        if self.amp: torch.cuda.synchronize(self.device)
    @torch.inference_mode()
    def predict(self,a):
        with self.lock:
            self.sync(); start=time.perf_counter(); x=self.tensor(a)
            with torch.autocast(device_type=self.device.type,enabled=self.amp): z=self.model(x)
            self.sync(); elapsed=time.perf_counter()-start
            if z.shape!=(1,10) or not torch.isfinite(z).all(): raise RuntimeError('Invalid model output')
            logits=z.float().cpu()[0]; probs=logits.softmax(0); top=logits.topk(3).indices.tolist()
            return {'predicted_index':int(top[0]),'predicted_class':self.names[top[0]],'confidence':float(probs[top[0]]),
                    'top3':[{'class':self.names[i],'confidence':float(probs[i])} for i in top],
                    'probabilities':{s:float(probs[i]) for i,s in enumerate(self.names)},'inference_seconds':elapsed}
