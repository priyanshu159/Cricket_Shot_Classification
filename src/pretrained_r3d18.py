from torch import nn
from torchvision.models.video import r3d_18, R3D_18_Weights

def build_r3d18(pretrained=False, dropout=0.3):
    model=r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None)
    model.fc=nn.Sequential(nn.Dropout(dropout),nn.Linear(model.fc.in_features,10))
    return model
