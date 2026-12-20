from torch import nn
from torchvision.models.video import mc3_18, MC3_18_Weights, r2plus1d_18, R2Plus1D_18_Weights

def build_model(name, pretrained=False, dropout=0.3):
    factories={'mc3_18':(mc3_18,MC3_18_Weights.KINETICS400_V1), 'r2plus1d_18':(r2plus1d_18,R2Plus1D_18_Weights.KINETICS400_V1)}
    factory,weights=factories[name]
    model=factory(weights=weights if pretrained else None)
    model.fc=nn.Sequential(nn.Dropout(dropout),nn.Linear(model.fc.in_features,10))
    return model
