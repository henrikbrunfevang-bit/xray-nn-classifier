import torch
import torch.nn as nn
import torch.nn.functional as F

class UltrasoundNet(nn.Module):
    
    def __init__(self, dropout_p = 0.1):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv1 = nn.Conv2d(1, 5, 5)
        self.conv2 = nn.Conv2d(5, 10, 5)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear(111860, 1000)
        self.output = nn.Linear(1000, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(self.dropout(x)))
        x = F.relu(self.output(x))
        return x
