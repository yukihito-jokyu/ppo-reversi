import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque
from src.dqn_model import OthelloDQN

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, next_valid_moves):
        """
        state: (3, 8, 8)
        action: int
        reward: float
        next_state: (3, 8, 8)
        done: bool
        next_valid_moves: (64,) boolean mask or array of indices
        """
        # Compact storage can be considered later (e.g. uint8 for board), 
        # but for now keep as is for simplicity.
        self.buffer.append((state, action, reward, next_state, done, next_valid_moves))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, next_valid_moves = zip(*batch)
        return (
            np.array(state), 
            np.array(action), 
            np.array(reward, dtype=np.float32), 
            np.array(next_state), 
            np.array(done, dtype=np.float32),
            np.array(next_valid_moves)
        )
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, device="cpu", lr=1e-4, gamma=0.99, buffer_size=100000, batch_size=32):
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        
        self.policy_net = OthelloDQN().to(device)
        self.target_net = OthelloDQN().to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size)
    
    def get_action(self, state, valid_moves_mask, epsilon=0.0):
        """
        state: (3, 8, 8) np.array or tensor
        valid_moves_mask: (64,) bool array
        """
        if np.random.random() < epsilon:
            # Random valid move
            valid_indices = np.where(valid_moves_mask)[0]
            if len(valid_indices) == 0:
                return None # Should handle "pass" outside or treat as no-op
            return np.random.choice(valid_indices)
        
        # Greedy
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        valid_mask_tensor = torch.BoolTensor(valid_moves_mask).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            # Mask invalid moves with -infinity
            q_values[~valid_mask_tensor] = -float('inf')
            action = q_values.argmax(dim=1).item()
            
        return action

    def update(self):
        if len(self.memory) < self.batch_size:
            return None
        
        state, action, reward, next_state, done, next_valid_moves = self.memory.sample(self.batch_size)
        
        state = torch.FloatTensor(state).to(self.device)
        action = torch.LongTensor(action).unsqueeze(1).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)
        next_valid_moves = torch.BoolTensor(next_valid_moves).to(self.device)
        
        # Current Q
        curr_q = self.policy_net(state).gather(1, action)
        
        # Target Q
        with torch.no_grad():
            next_q_values = self.target_net(next_state)
            # Mask invalid moves for next state max calculation
            next_q_values[~next_valid_moves] = -float('inf')
            max_next_q = next_q_values.max(1)[0].unsqueeze(1)
            
            # Safeguard against -inf (if no valid moves found but done is False)
            # This handles the case where max_next_q becomes -inf.
            # We treat it as 0.0 value or just clamp.
            # Assuming if no moves and not done, it's weird, but let's avoid explosion.
            max_next_q[max_next_q == -float('inf')] = 0.0
            
            # If done, target is just reward
            target_q = reward + (1 - done) * self.gamma * max_next_q
        
        # Loss (Huber or MSE)
        loss = F.smooth_l1_loss(curr_q, target_q)
        
        if torch.isnan(loss) or torch.isinf(loss):
            print("Warning: Loss is NaN or Inf. Skipping update.")
            self.optimizer.zero_grad()
            return None
            
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping often helps
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)
        
    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())
