import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from collections import deque
from src.env import OthelloEnv
from src.model import OthelloNet
from src.ppo import PPOAgent, RolloutBuffer

class Trainer:
    def __init__(self, agent: PPOAgent, env, checkpoint_basedir="checkpoints"):
        self.agent = agent
        self.env = env
        self.buffer = RolloutBuffer(gamma=agent.gamma, gae_lambda=agent.gae_lambda)
        
        # Initialize timestamped run directory
        current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_dir = os.path.join(checkpoint_basedir, current_time)
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"Run directory created: {self.run_dir}")
        
        # Metrics logs
        self.log_steps = []
        self.log_rewards = []
        self.log_lengths = []
        self.log_losses = []
        
    def train(self, total_timesteps=100000, steps_per_update=512, save_interval=10000):
        print(f"トレーニング開始 (Total Steps: {total_timesteps})")
        
        obs, _ = self.env.reset()
        
        timestep = 0
        update_count = 0
        episode_rewards = []
        episode_lengths = []
        
        # Episode memory
        episode_memory = []
        
        while timestep < total_timesteps:
            # --- Collection Phase ---
            obs_tensor = self._process_obs(obs).to(self.agent.device)
            valid_moves = self.env.game.get_valid_moves(self.env.current_player)
            valid_mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool, device=self.agent.device).unsqueeze(0)
            
            with torch.no_grad():
                action_idx, log_prob, _, value = self.agent.model.get_action(obs_tensor, valid_mask)
                
            action = action_idx.item()
            
            # Step
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            episode_memory.append({
                "obs": self._process_obs(obs).numpy()[0], 
                "action": action,
                "log_prob": log_prob.item(),
                "value": value.item(),
                "mask": valid_moves.flatten(),
                "done": done
            })
            
            timestep += 1
            obs = next_obs
            
            if done:
                # Post-process rewards
                final_reward = reward
                ep_len = len(episode_memory)
                episode_lengths.append(ep_len)
                # Store RAW reward (winner=+1, loser=-1) but usually we track avg reward from winner's perspective?
                # Or just +1 if someone won.
                # Here we just track the final reward assigned to the winner for stats.
                episode_rewards.append(final_reward if final_reward > 0 else 0)
                
                current_step_reward = final_reward
                for i in reversed(range(ep_len)):
                    trans = episode_memory[i]
                    self.buffer.add(
                        trans["obs"], trans["action"], trans["log_prob"], current_step_reward,
                        trans["done"], trans["value"], trans["mask"]
                    )
                    current_step_reward = -current_step_reward
                
                episode_memory = []
                obs, _ = self.env.reset()
                
            # --- Update Phase ---
            if len(self.buffer.obs) >= steps_per_update:
                with torch.no_grad():
                    obs_tensor = self._process_obs(obs).to(self.agent.device)
                    _, last_value = self.agent.model(obs_tensor)
                    last_value = last_value.item()
                    
                self.buffer.compute_gae(last_value)
                update_metrics = self.agent.update(self.buffer)
                self.buffer.reset()
                update_count += 1
                
                # Logging
                avg_len = np.mean(episode_lengths[-10:]) if episode_lengths else 0
                avg_rew = np.mean(episode_rewards[-10:]) if episode_rewards else 0
                loss = update_metrics['loss']
                
                print(f"Step {timestep} | Update {update_count} | Loss: {loss:.4f} | AvgReward: {avg_rew:.2f} | AvgLen: {avg_len:.1f}")
                
                self.log_steps.append(timestep)
                self.log_losses.append(loss)
                self.log_rewards.append(avg_rew)
                self.log_lengths.append(avg_len)
                
            # --- Save ---
            if timestep % save_interval == 0:
                self.save_checkpoint(timestep)
                self.plot_training_curves()

        # Final save and plot
        self.save_checkpoint(timestep)
        self.plot_training_curves()
                
    def _process_obs(self, obs):
        feature_planes = np.zeros((2, 8, 8), dtype=np.float32)
        feature_planes[0] = (obs == 1).astype(np.float32)
        feature_planes[1] = (obs == -1).astype(np.float32)
        return torch.tensor(feature_planes).unsqueeze(0) 

    def save_checkpoint(self, step):
        path = os.path.join(self.run_dir, f"model_step{step}.pth")
        torch.save(self.agent.model.state_dict(), path)
        print(f"モデルを保存しました: {path}")

    def plot_training_curves(self):
        plt.figure(figsize=(12, 8))
        
        # Loss
        plt.subplot(2, 2, 1)
        plt.plot(self.log_steps, self.log_losses, label='Total Loss')
        plt.xlabel('Timesteps')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.legend()
        plt.grid(True)
        
        # Reward
        plt.subplot(2, 2, 2)
        plt.plot(self.log_steps, self.log_rewards, color='green', label='Avg Reward (Last 10)')
        plt.xlabel('Timesteps')
        plt.ylabel('Reward')
        plt.title('Average Reward')
        plt.legend()
        plt.grid(True)
        
        # Length
        plt.subplot(2, 2, 3)
        plt.plot(self.log_steps, self.log_lengths, color='orange', label='Avg Length (Last 10)')
        plt.xlabel('Timesteps')
        plt.ylabel('Steps')
        plt.title('Average Episode Length')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        save_path = os.path.join(self.run_dir, "training_curves.png")
        plt.savefig(save_path)
        plt.close()
        print(f"学習曲線を保存しました: {save_path}")

if __name__ == "__main__":
    # Test
    env = OthelloEnv()
    model = OthelloNet()
    agent = PPOAgent(model)
    trainer = Trainer(agent, env)
    trainer.train(total_timesteps=1000, steps_per_update=200, save_interval=500)
