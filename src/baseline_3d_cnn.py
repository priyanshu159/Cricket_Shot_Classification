import torch
from torch import nn

class Baseline3DCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        def block(a,b,stride=1,pool=None):
            layers = [nn.Conv3d(a,b,3,stride=stride,padding=1,bias=False),
                      nn.BatchNorm3d(b),nn.ReLU(inplace=True)]
            if pool is not None: layers.append(nn.MaxPool3d(pool))
            return nn.Sequential(*layers)
        self.features = nn.Sequential(
            block(3,16,(1,2,2),(1,2,2)),
            block(16,32,1,(2,2,2)),
            block(32,64,1,(2,2,2)),
            block(64,128))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool3d(1),nn.Flatten(),
                                        nn.Dropout(dropout),nn.Linear(128,num_classes))
    def forward(self,x):
        return self.classifier(self.features(x))
