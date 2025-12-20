
import sys
import os
import torch
import numpy as np
import gymnasium as gym

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.env import OthelloEnv
from src.dqn_model import OthelloDQN

def test_dqn_start_action():
    # Load DQN Model
    # Use the path from user logs: checkpoints/dqn_20251220_020917/model_step40000.pth
    model_path = "checkpoints/dqn_20251220_020917/model_step40000.pth"
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    print(f"Loading DQN: {model_path}")
    model = OthelloDQN()
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint)
    model.eval()

    # Setup Environment
    env = OthelloEnv()
    obs, _ = env.reset()
    
    current_player = env.current_player # Should be 1 (Black)
    print(f"Current Player: {current_player}")
    
    # Construct input for DQN
    # DQN expects (3, 8, 8): Self, Opp, Color
    feature_planes = np.zeros((3, 8, 8), dtype=np.float32)
    feature_planes[0] = (obs == 1).astype(np.float32) # Self
    feature_planes[1] = (obs == -1).astype(np.float32) # Opp
    color_val = 1.0 if current_player == 1 else 0.0
    feature_planes[2] = np.full((8, 8), color_val, dtype=np.float32)
    
    input_tensor = torch.tensor(feature_planes).unsqueeze(0)
    
    # Get Q-values
    with torch.no_grad():
        q_values = model(input_tensor)
        print("\nRaw Q-values (first 10):", q_values[0, :10])
        
        # Apply Mask
        valid_moves = env.game.get_valid_moves(current_player)
        print(f"Valid Moves Indices: {np.argwhere(valid_moves).flatten()}")
        
        mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool).unsqueeze(0)
        q_values[~mask] = -float('inf')
        
        action = q_values.argmax(dim=1).item()
        r, c = divmod(action, 8)
        print(f"Selected Action: {action} ({r}, {c})")
        print(f"Is Action Valid? {valid_moves[r, c]}")
        
    # Validation of Hypothesis: Invalid Move Termination
    # If we force an invalid move, does it end in draw?
    print("\n--- Testing Invalid Move Termination ---")
    env.reset()
    invalid_action = 0 # (0,0) is likely invalid at start
    if not valid_moves[0,0]:
        print(f"Executing invalid action {invalid_action}...")
        obs, reward, terminated, _, info = env.step(invalid_action)
        print(f"Terminated: {terminated}")
        print(f"Reward: {reward}")
        winner = env.game.get_winner()
        print(f"Winner: {winner} (0=Draw)")
    else:
        print("Action 0 was valid?? Unexpected.")

if __name__ == "__main__":
    test_dqn_start_action()
