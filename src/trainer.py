import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from collections import deque
from src.env import OthelloEnv
from src.model import OthelloNet
from src.evaluate import get_action_unified # Reuse unified action logic
from src.ppo import PPOAgent, RolloutBuffer

class Trainer:
    def __init__(self, agent: PPOAgent, env, checkpoint_basedir="checkpoints", opponent=None, opponent_type=None):
        self.agent = agent
        self.env = env
        self.buffer = RolloutBuffer(gamma=agent.gamma, gae_lambda=agent.gae_lambda)
        
        # Fixed Opponent
        self.opponent = opponent
        self.opponent_type = opponent_type # 'ppo' or 'dqn'
        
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
        
        # Best Model Tracking
        self.best_avg_reward = -float('inf')
        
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
            # Check whose turn?
            current_player = self.env.current_player
            
            # Opponent Turn
            if self.opponent is not None and current_player == -1: # Agent is Black(1)
                valid_moves = self.env.game.get_valid_moves(current_player)
                if np.any(valid_moves):
                    op_action = get_action_unified(self.opponent, self.opponent_type, obs, valid_moves, self.agent.device, current_player)
                    next_obs, reward, terminated, truncated, info = self.env.step(op_action)
                    done = terminated or truncated
                    obs = next_obs
                else:
                    # Should not happen if env handles passes correctly, but to avoid UnboundLocalError:
                    done = False 
                    
            else:
                 # Agent Turn (Collection Phase)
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
            
            # Common Episode End Handling
            if done:
                # Post-process rewards
                # Determine winner relative to Agent (Player 1)
                # OthelloEnv: 1=Black, -1=White.
                # In this Trainer, Agent is ALWAYS Player 1 (Black) if Opponent is set (Player -1).
                # If Self-Play, we assume alternating perspective handled by OthelloEnv.
                
                agent_final_reward = 0.0
                winner = self.env.game.get_winner()
                
                if self.opponent is not None:
                     # Fixed Opponent Mode: Agent is Black
                     if winner == 1:
                         agent_final_reward = 1.0
                     elif winner == -1:
                         agent_final_reward = -1.0
                     else:
                         agent_final_reward = 0.0
                     
                     # Store for stats
                     # AvgReward should reflect Agent's Win (+1) or Loss (0 in stats? or -1?)
                     # User wants logic "Winning?". Usually 1=Win, 0=Loss/Draw for WinRate.
                     # Let's check consistency.
                     # If previous AvgRewards were 0.0~1.0, then we mapped 1/-1 to 1/0?
                     # Line 78 in original: final_reward if final_reward > 0 else 0.
                     # So Win=+1, Loss/Draw=0.
                     episode_rewards.append(1.0 if agent_final_reward > 0 else 0.0)
                
                else:
                    # Self-Play Mode
                    # final_reward variable holds reward for the player who acted last (caused termination).
                    # Actually, better to check winner directly too.
                    # episode_rewards logs "Winner".
                    # If Agent (current_player?) won?
                    # Self-Play logs aggregate stats. "1.0" usually means Black Won?
                    # Or "Winner" exists?
                    # Existing code: episode_rewards.append(final_reward if final_reward > 0 else 0)
                    # This implies we log "Did the last actor win?".
                    # Let's stick to simple Winner tracking.
                    if winner != 0:
                        episode_rewards.append(1.0) # Somebody won
                    else:
                        episode_rewards.append(0.0)
                    
                    # For buffer, we need correct +1/-1 per turn.
                    # We will reconstruct it below.
                    agent_final_reward = 0.0 # Not used for self-play loop init
                
                current_step_reward = agent_final_reward # Initialize
                
                ep_len = len(episode_memory)
                episode_lengths.append(ep_len)

                # Reward Backprop Logic
                if self.opponent is not None:
                    # fixed opponent -> Sparse Reward for Agent
                    # Last step = agent_final_reward. Others = 0.
                    for i in reversed(range(ep_len)):
                        trans = episode_memory[i]
                        r = agent_final_reward if i == ep_len - 1 else 0.0
                        self.buffer.add(
                            trans["obs"], trans["action"], trans["log_prob"], r,
                            trans["done"], trans["value"], trans["mask"]
                        )
                else: 
                     # Self-Play Logic (+1/-1 alternation)
                     # We need to determine reward for the LAST frame explicitly.
                     # The last frame in episode_memory corresponds to the move that ended the game (or preceded it).
                     # Actually, `episode_memory` has `current_player` context implicitly.
                     # If Player A moved, then B moved...
                     # We need to assign Reward=+1 to steps where Actor == Winner.
                     # Reward=-1 where Actor == Loser.
                     
                     # Re-determine reward sequence based on Winner.
                     # We know current_player alternates.
                     # Winner is constant (e.g. 1).
                     # If episode_memory[i] was Player 1's turn -> Reward +1.
                     # How to know whose turn it was?
                     # We didn't store 'player'.
                     # BUT Othello alternates. 
                     # Last step (i=end) was by `current_player` (at that time) who caused `terminated`.
                     # If winner == that player, +1.
                     # `final_reward` captures this (reward for actor).
                     
                     # So: Last step reward = `final_reward` (from env).
                     # Previous step = -final_reward.
                     # And so on.
                     
                     run_reward = final_reward # from Env step
                     
                     for i in reversed(range(ep_len)):
                        trans = episode_memory[i]
                        self.buffer.add(
                            trans["obs"], trans["action"], trans["log_prob"], run_reward,
                            trans["done"], trans["value"], trans["mask"]
                        )
                        run_reward = -run_reward
                     # else keep current_step_reward constant (discounting handled by GAE later?)
                     # Actually, GAE/Returns calculation in buffer uses 'rewards' array.
                     # Here we are inserting 'rewards'.
                     # If we insert +1 for all steps, return will be sum(+1).
                     # Wait, normally 'reward' is instantaneous.
                     # In Othello, only final reward exists.
                     # So we assign Final Reward to LAST step, and 0 to others?
                     # OR we assign propagated return?
                     # The buffer.add takes 'reward'. The 'compute_gae' later calculates returns.
                     # SO: We should add 0 for all intermediate steps, and final_reward for last step.
                     # BUT the existing code `current_step_reward = -current_step_reward` implies it propagates the *Value*?
                     # No, the existing code implies valid reward for *that step*.
                     # If alternating: Last step (Win) -> +1. Prev step (Loss perspective) -> -1.
                     # The code `current_step_reward = -current_step_reward` works because Othello is zero-sum alternating.
                     # If we SKIP opponent, then:
                     # Step T (Agent): Act -> ... -> End(Win). Reward=+1?
                     # Step T-1 (Agent): Act -> ... -> End(Win). Reward=+1?
                     # NO. Reward is given by Env.
                     # In sparse reward games, usually only the last step gets non-zero reward.
                     # The existing implementation effectively does "Reward Propagation" manually here?
                     # Let's look at `episode_memory`: it stores transitions.
                     # The loop `reversed(range(ep_len))` iterates backwards.
                     # It sets `reward` for that step to `current_step_reward`.
                     # So for self-play: Last=+1, Prev=-1, PrevPrev=+1...
                     # This creates a dense reward signal (+1/-1/+1/-1) from the sparse final outcome?
                     # This is a heuristic or a specific PPO formulation for self-play Othello.
                     # IF Fixed Opponent:
                     # We want Agent to learn "All these moves led to Win".
                     # So if Win, all steps should ideally have positive advantage.
                     # But 'reward' input to GAE should reflect environment reward.
                     # If we set Reward=+1 for ALL steps, the Return will be huge (Length * 1).
                     # That is WRONG.
                     # Correct Way: 
                     # Last Step Reward = Final Outcome.
                     # Previous Steps Reward = 0.
                     # Then GAE propagates the value.
                     # THE EXISTING CODE IS WEIRD if it does +1/-1/+1/-1.
                     # Let's check `src/env.py`. `reward` is only returned at terminal.
                     # So `final_reward` is the only non-zero thing.
                     # The existing code spreads this +1/-1 back to all steps?
                     # If so, it boosts learning speed by creating dense rewards.
                     # For Fixed Opponent, if we want same effect, and all moves are Agent's:
                     # Then all moves should be +1?
                     # Or should we trust GAE to discount?
                     # If we strictly use GAE, we should set intermediate rewards to 0.
                     # The existing code `current_step_reward = -current_step_reward` is likely doing "Value Assignment".
                     # If we disable flip, and keep `current_step_reward` constant (e.g. +1),
                     # Then we are assigning +1 reward to EVERY step.
                     # Return = Sum(rewards). +10 for length 10.
                     # That changes the magnitude significantly compared to +1 sparse.
                     # BUT, if the self-play formulation assigns +1/-1/+1/-1... the return is +1 (if gamma=1 and len even?).
                     # Let's stick to "Sparse Reward" for Fixed Opponent to be safe.
                     # Last step = Final Reward. Others = 0.
                     # BUT if we want to mimic the "Dense" behavior of the existing implementation?
                     # Existing: +1, -1, +1, -1...
                     # If we skip opponent, we have: Agent, Agent, Agent...
                     # If Agent moves were Good, they should be +1?
                     # If I set all to +1, it resembles "Gamma=0" where immediate reward simulates value?
                     # Let's try: Last Step = Final Reward. Others = 0.
                     # This is standard RL.
                     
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
                p_loss = update_metrics['policy_loss']
                v_loss = update_metrics['value_loss']
                ent = update_metrics['entropy']
                
                # Check for Best Model
                if len(episode_rewards) >= 10:
                    if avg_rew > self.best_avg_reward:
                        self.best_avg_reward = avg_rew
                        best_path = os.path.join(self.run_dir, "best_model.pth")
                        self.save_checkpoint_file(best_path)
                        # print(f"New Best Model Saved! AvgRew: {avg_rew:.2f}")

                print(f"Step {timestep} | Update {update_count} | Loss: {loss:.3f} (P: {p_loss:.3f}, V: {v_loss:.3f}, E: {ent:.3f}) | AvgRew: {avg_rew:.2f} | Best: {self.best_avg_reward:.2f}")
                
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
        self.save_checkpoint_file(path)
        print(f"モデルを保存しました: {path}")

    def save_checkpoint_file(self, path):
        torch.save(self.agent.model.state_dict(), path)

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
