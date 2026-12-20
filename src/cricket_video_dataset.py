import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset


def augment_clip(x):
    if torch.rand(()).item() < 0.5:
        brightness = 0.9 + 0.2 * torch.rand(()).item()
        contrast = 0.9 + 0.2 * torch.rand(()).item()
        x = ((x - 0.5) * contrast + 0.5) * brightness
    return x.clamp(0, 1)


class CricketVideoDataset(Dataset):
    def __init__(self, records, root, augment=False):
        self.records = records.reset_index(drop=True).copy()
        self.root = Path(root).resolve()
        self.augment = augment
        if augment and not self.records.split.eq('train').all():
            raise ValueError('Augmentation is restricted to training')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records.iloc[index]
        path = (self.root / row.array_relative_path).resolve()
        if not path.is_relative_to(self.root / 'data/processed/frames_8_112_rgb'):
            raise ValueError(f'Unsafe cache path: {path}')
        array = np.load(path, allow_pickle=False)
        if array.shape != (8,112,112,3) or array.dtype != np.uint8:
            raise ValueError(f'Invalid array: {path}')
        x = torch.from_numpy(array).permute(3,0,1,2).contiguous().float().div_(255)
        if self.augment:
            x = augment_clip(x)
        return x, torch.tensor(int(row.class_index), dtype=torch.long)
