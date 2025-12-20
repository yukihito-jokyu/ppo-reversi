import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class OthelloDQN(nn.Module):
    def __init__(self):
        super(OthelloDQN, self).__init__()
        
        # Input: (Batch, 3, 8, 8)
        # Ch0: My Stones
        # Ch1: Opponent Stones
        # Ch2: Color plane
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        self.flatten_size = 64 * 8 * 8  # 4096
        
        self.fc1 = nn.Linear(self.flatten_size, 512)
        self.fc2 = nn.Linear(512, 64) # Output 64 Q-values
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        x: (Batch, 3, 8, 8)
        Returns:
            q_values: (Batch, 64)
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        x = x.reshape(x.size(0), -1) # Flatten
        
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        
        return q_values
