import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class RolloutBuffer:
    def __init__(self, gamma=0.99, gae_lambda=0.95):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reset()
        
    def reset(self):
        """バッファをクリアします。"""
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.masks = [] # 合法手マスク
        self.advantages = []
        self.returns = []
        
    def add(self, obs, action, log_prob, reward, done, value, mask):
        """1ステップ分のデータを追加します。"""
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
        self.masks.append(mask)
        
    def compute_gae(self, last_value):
        """Generalized Advantage Estimation (GAE) を計算します。"""
        rewards = np.array(self.rewards)
        dones = np.array(self.dones)
        values = np.array(self.values + [last_value])
        
        delta = rewards + self.gamma * values[1:] * (1 - dones) - values[:-1]
        
        advantage = 0
        self.advantages = np.zeros_like(rewards, dtype=np.float32)
        
        for t in reversed(range(len(rewards))):
            advantage = delta[t] + self.gamma * self.gae_lambda * (1 - dones[t]) * advantage
            self.advantages[t] = advantage
            
        self.returns = self.advantages + values[:-1]
        
    def get_tensors(self, device):
        """Pytorch Tensorとしてデータを取得します。"""
        obs = torch.tensor(np.array(self.obs), dtype=torch.float32).to(device)
        actions = torch.tensor(np.array(self.actions), dtype=torch.long).to(device)
        log_probs = torch.tensor(np.array(self.log_probs), dtype=torch.float32).to(device)
        advantages = torch.tensor(np.array(self.advantages), dtype=torch.float32).to(device)
        returns = torch.tensor(np.array(self.returns), dtype=torch.float32).to(device)
        masks = torch.tensor(np.array(self.masks), dtype=torch.bool).to(device)
        values = torch.tensor(np.array(self.values), dtype=torch.float32).to(device)
        
        return obs, actions, log_probs, advantages, returns, masks, values

class PPOAgent:
    def __init__(self, model, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2, 
                 value_coef=0.5, entropy_coef=0.01, device='cpu'):
        self.model = model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.device = device
        
    def update(self, buffer, batch_size=64, epochs=4):
        """バッファのデータを使ってモデルを更新します。"""
        obs, actions, old_log_probs, advantages, returns, masks, old_values = buffer.get_tensors(self.device)
        
        # Advantageの正規化 (学習安定化のため)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        dataset = TensorDataset(obs, actions, old_log_probs, advantages, returns, masks)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        total_loss_sum = 0
        policy_loss_sum = 0
        value_loss_sum = 0
        entropy_loss_sum = 0
        n_updates = 0
        
        self.model.train()
        
        for _ in range(epochs):
            for batch in loader:
                b_obs, b_actions, b_old_log_probs, b_advantages, b_returns, b_masks = batch
                
                # 現在のPolicyで評価
                _, new_log_probs, entropy, new_values = self.model.get_action(b_obs, b_masks)
                
                # --- Policy Loss ---
                # 選択したアクションのロ対数確率を取得
                # get_action は batch 全体の log_prob を返すが、すでに選ばれたアクションに対する log_prob なのでそのまま使える
                # 注意: get_actionの実装によっては、action引数を取らずにsampleするだけの場合もある。
                # 今回の src/model.py の get_action は sample するもの。
                # 既存のアクションに対する確率を計算するには、分布を再構築する必要がある。
                # 効率のため、get_action を修正するか、ここで再計算する。
                # ここでは再計算するアプローチをとる。
                
                logits, val = self.model(b_obs)
                # Masking logic duplicate (Refactor recommended later)
                if b_masks.dim() == 3: b_masks = b_masks.reshape(b_masks.size(0), -1)
                logits = torch.where(b_masks, logits, torch.tensor(-1e9, device=self.device))
                dist = torch.distributions.Categorical(logits=logits)
                
                new_log_probs = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # --- Value Loss ---
                val = val.flatten() # (Batch, 1) -> (Batch,)
                
                # Clipped Value Loss (オプション、PPOの論文推奨)
                # value_clipped = b_old_values + torch.clamp(val - b_old_values, -clip, clip)
                # 今回はシンプルにMSE
                value_loss = nn.MSELoss()(val, b_returns)
                
                # --- Total Loss ---
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # Update
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5) # Gradient Clipping
                self.optimizer.step()
                
                total_loss_sum += loss.item()
                policy_loss_sum += policy_loss.item()
                value_loss_sum += value_loss.item()
                entropy_loss_sum += entropy.item()
                n_updates += 1
                
        return {
            "loss": total_loss_sum / n_updates,
            "policy_loss": policy_loss_sum / n_updates,
            "value_loss": value_loss_sum / n_updates,
            "entropy": entropy_loss_sum / n_updates
        }
