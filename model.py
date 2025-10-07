import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)  # -> [B, 16, 64, 64]
        self.pool  = nn.MaxPool2d(2, 2)                                    # -> [B, 16, 32, 32]
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1) # -> [B, 32, 32, 32]
                                                                           # -> [B, 32, 16, 16]
        self.fc1   = nn.Linear(32 * 16 * 16, 100)
        self.fc2   = nn.Linear(100, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 64 -> 32
        x = self.pool(F.relu(self.conv2(x)))  # 32 -> 16
        x = x.view(x.size(0), -1)             # 32*16*16 = 8192
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    m = CNNClassifier()
    y = m(torch.randn(2, 3, 64, 64))
    print(y.shape)  # [2, 10]
