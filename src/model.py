import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np

class OthelloNet(nn.Module):
    def __init__(self):
        super(OthelloNet, self).__init__()
        
        # Backbone (共有特徴抽出部)
        # Input: (Batch, 2, 8, 8) -> 2 channels: [My Stones, Opponent Stones]
        self.conv1 = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        self.flatten_size = 64 * 8 * 8  # 4096
        
        # Actor Head (Policy)
        self.actor_fc1 = nn.Linear(self.flatten_size, 512)
        self.actor_head = nn.Linear(512, 64) # 8x8 = 64 actions
        
        # Critic Head (Value)
        self.critic_fc1 = nn.Linear(self.flatten_size, 256)
        self.critic_head = nn.Linear(256, 1) # Scalar value
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        x: (Batch, 2, 8, 8)
        Returns:
            policy_logits: (Batch, 64)
            value: (Batch, 1)
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        x = x.reshape(x.size(0), -1) # Flatten
        
        # Actor
        act_x = F.relu(self.actor_fc1(x))
        policy_logits = self.actor_head(act_x)
        
        # Critic
        crit_x = F.relu(self.critic_fc1(x))
        value = torch.tanh(self.critic_head(crit_x)) # -1 to 1 range
        
        return policy_logits, value

    def get_action(self, x, valid_moves_mask, deterministic=False):
        """
        アクションをサンプリングします。
        
        Args:
            x: (Batch, 2, 8, 8) Tensor
            valid_moves_mask: (Batch, 64) Bool Tensor (True=Valid, False=Invalid)
            deterministic: 決定論的（Greedy）にするかどうか
            
        Returns:
            action: (Batch,) Selected action indices
            log_prob: (Batch,) Log probability of selected actions
            entropy: (Batch,) Entropy of distribution
            value: (Batch, 1) Estimated value
        """
        logits, value = self(x)
        
        # Masking: 無効な手のlogitを極小値にする
        # valid_moves_mask が (Batch, 8, 8) の場合は (Batch, 64) にFlattenする
        if valid_moves_mask.dim() == 3 and valid_moves_mask.shape[-2:] == (8, 8):
            valid_moves_mask = valid_moves_mask.reshape(valid_moves_mask.size(0), -1)
            
        # マスク適用: False（無効）の場所を -1e9 にする
        # logits[~valid_moves_mask] = -1e9 # これはIn-place操作で安全でない場合がある
        
        HUGE_NEG = -1e9
        logits = torch.where(valid_moves_mask, logits, torch.tensor(HUGE_NEG, device=logits.device))
        
        dist = Categorical(logits=logits)
        
        if deterministic:
            action = torch.argmax(logits, dim=1)
        else:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value
