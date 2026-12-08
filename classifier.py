import torch
import torch.nn as nn


class Classifier(nn.Module):
    def __init__(self, num_classes: int = 9, input_size: int = 768):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, input_size//2),
            nn.ReLU(),
            nn.Linear(input_size//2, input_size//2),
            nn.ReLU(),
            nn.Linear(input_size//2, num_classes)
        )

    def forward(self, x):
        return self.network(x)



