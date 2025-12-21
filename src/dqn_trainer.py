import numpy as np
import torch
import os
import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
from src.dqn_env import OthelloDQNEnv
from src.dqn_agent import DQNAgent

class DQNTrainer:
    def __init__(self, agent: DQNAgent, env: OthelloDQNEnv, checkpoint_basedir="checkpoints"):
        self.agent = agent
        self.env = env
        
        # Initialize timestamped run directory with "dqn" identifier
        current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_dir = os.path.join(checkpoint_basedir, f"dqn_{current_time}")
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"Run directory created: {self.run_dir}")
        
        # Metrics logs
        self.log_steps = []
        self.log_rewards = []
        self.log_lengths = []
        self.log_losses = []
        
        # Best Model Tracking
        self.best_avg_reward = -float('inf')
        
    def train(self, total_timesteps, target_update_freq=1000, save_interval=10000, 
              epsilon_start=1.0, epsilon_end=0.1, epsilon_decay=100000):
        
        epsilon = epsilon_start
        steps_done = 0
        update_count = 0
        
        # Pending transitions for each player: {player_id: (state, action, reward_accum)}
        pending_transitions = {}
        
        print(f"Starting DQN Training for {total_timesteps} steps...")
        
        # Episode stats
        episode_rewards = []
        episode_lengths = []
        
        # Current episode tracking
        current_ep_reward = 0
        current_ep_len = 0
        
        obs, _ = self.env.reset()
        terminated = False
        
        pbar = tqdm.tqdm(total=total_timesteps)
        
        while steps_done < total_timesteps:
            current_player = self.env.current_player
            valid_moves_mask = self.env.get_valid_moves_mask()
            
            # --- Transition Handling ---
            if current_player in pending_transitions:
                p_state, p_action, p_reward = pending_transitions[current_player]
                self.agent.memory.push(p_state, p_action, p_reward, obs, False, valid_moves_mask)
                del pending_transitions[current_player]
            
            # --- Action Selection ---
            action = self.agent.get_action(obs, valid_moves_mask, epsilon)
            
            # Epsilon Decay
            if steps_done < epsilon_decay:
                epsilon = epsilon_start - (steps_done / epsilon_decay) * (epsilon_start - epsilon_end)
            else:
                epsilon = epsilon_end
            
            # --- Environment Step ---
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            steps_done += 1
            pbar.update(1)
            
            current_ep_len += 1
            # Note: reward here is for the action just taken. 
            # In self-play zero-sum, it's complex to track "Episode Reward" for a single agent perspective.
            # But usually we track "Winner" or "Score" at end. 
            # Here we accumulate raw rewards returned by env.
            # If shaped reward is on, this will track the shaping.
            current_ep_reward += reward 
            
            # Update pending transition for CURRENT player
            pending_transitions[current_player] = (obs, action, reward)
            
            # --- Game Over Logic ---
            if terminated:
                # 1. Close transaction for CURRENT player
                empty_mask = np.zeros(64, dtype=bool) 
                self.agent.memory.push(obs, action, reward, next_obs, True, empty_mask)
                if current_player in pending_transitions:
                     del pending_transitions[current_player]

                # 2. Close transaction for OPPONENT
                opponent = -current_player
                if opponent in pending_transitions:
                    op_state, op_action, op_reward = pending_transitions[opponent]
                    # Calc final reward for opponent
                    winner = self.env.game.get_winner()
                    op_final_val = 0
                    if winner == opponent: op_final_val = 1.0
                    elif winner == current_player: op_final_val = -1.0
                    
                    if self.env.use_shaped_reward:
                        # Re-calculate diff shaping if needed, but simple +/- 1 is usually enough for terminal
                        pass

                    total_op_reward = op_reward + op_final_val
                    self.agent.memory.push(op_state, op_action, total_op_reward, next_obs, True, empty_mask)
                    del pending_transitions[opponent]
                
                # Logging Stats
                episode_lengths.append(current_ep_len)
                # Store final result from perspective of Black (or just winner?)
                # PPO trainer stores "final_reward if > 0 else 0", kind of "Win Rate" proxy?
                # Let's align with PPO: store final reward if it was positive (Win).
                # But wait, `current_ep_reward` is accumulated. 
                # Let's store the Winner (+1, -1, 0).
                winner = self.env.game.get_winner()
                episode_rewards.append(winner) # 1=Black Win, -1=White Win, 0=Draw
                
                # Reset
                obs, _ = self.env.reset()
                pending_transitions.clear()
                current_ep_reward = 0
                current_ep_len = 0
                terminated = False
            else:
                obs = next_obs
            
            # --- Optimization ---
            loss = self.agent.update()
            if loss is not None:
                update_count += 1
                self.log_losses.append(loss)
                
            # --- Logging ---
            log_interval = 100 # Log every 100 steps
            if steps_done % log_interval == 0 or steps_done == total_timesteps: 
                 avg_len = np.mean(episode_lengths[-10:]) if episode_lengths else 0
                 # For rewards, if we store Winner (1/-1), avg is "Advantage".
                 # If we want Win Rate for Black? 
                 # PPO trainer: "avg_rew = np.mean(episode_rewards[-10:])"
                 avg_rew = np.mean(episode_rewards[-10:]) if episode_rewards else 0
                 
                 # Record metrics
                 self.log_steps.append(steps_done)
                 # self.log_losses updated in update loop
                 self.log_rewards.append(avg_rew)
                 self.log_lengths.append(avg_len)
                 
                 last_loss = self.log_losses[-1] if self.log_losses else 0
                 
                 # Check for Best Model
                 # Only consider "Best" if we have enough episodes to form a stable average (e.g. at least 10)
                 if len(episode_rewards) >= 10:
                     if avg_rew > self.best_avg_reward:
                         self.best_avg_reward = avg_rew
                         best_path = os.path.join(self.run_dir, "best_model.pth")
                         self.agent.save(best_path)
                         # print(f"New Best Model Saved! AvgRew: {avg_rew:.2f}")

                 pbar.set_description(f"Step {steps_done} | Loss: {last_loss:.4f} | AvgRew: {avg_rew:.2f} | Best: {self.best_avg_reward:.2f}")

            # --- Target Update ---
            if steps_done % target_update_freq == 0:
                self.agent.sync_target()
                
            # --- Save ---
            if steps_done % save_interval == 0:
                self.save_checkpoint(steps_done)
                self.plot_training_curves()
        
        # Final save
        self.save_checkpoint(steps_done)
        self.plot_training_curves()
        pbar.close()
        print("Training Complete.")

    def save_checkpoint(self, step):
        path = os.path.join(self.run_dir, f"model_step{step}.pth")
        self.agent.save(path)
        # print(f"Saved model to {path}")

    def plot_training_curves(self):
        plt.figure(figsize=(12, 8))
        
        # Loss
        plt.subplot(2, 2, 1)
        # Loss is recorded every update (often per step), so it's huge array. 
        # We might want to downsample or plot average.
        # Plotting every point might be heavy. Let's plot moving average or subsample.
        if len(self.log_losses) > 0:
            # Simple subsample
            indices = np.linspace(0, len(self.log_losses)-1, min(len(self.log_losses), 1000), dtype=int)
            plt.plot(indices, np.array(self.log_losses)[indices], label='Loss')
        else:
            plt.plot([], [])
        plt.xlabel('Updates')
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
