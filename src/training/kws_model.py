"""DS-CNN keyword classifier. Needs torch (import is lazy so the other modules work without it)."""
from src.training.kws_features import N_FRAMES, N_MELS


def build_dscnn(n_classes: int, channels: int = 64, blocks: int = 4):
    import torch.nn as nn

    class DSBlock(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
            self.bn1 = nn.BatchNorm2d(c)
            self.pw = nn.Conv2d(c, c, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(c)
            self.act = nn.ReLU()

        def forward(self, x):
            x = self.act(self.bn1(self.dw(x)))
            return self.act(self.bn2(self.pw(x)))

    class DSCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, channels, (10, 4), stride=(2, 2), padding=(5, 1), bias=False),
                nn.BatchNorm2d(channels), nn.ReLU())
            self.body = nn.Sequential(*[DSBlock(channels) for _ in range(blocks)])
            self.drop = nn.Dropout(0.2)
            self.fc = nn.Linear(channels, n_classes)

        def forward(self, x):  # x: (B, 1, N_FRAMES, N_MELS)
            x = self.body(self.stem(x))
            return self.fc(self.drop(x.mean(dim=(2, 3))))

    return DSCNN()


INPUT_SHAPE = (1, 1, N_FRAMES, N_MELS)
