
import sys
import os
from unittest.mock import MagicMock
import numpy as np
import torch

# Mock pygame before importing gui
sys.modules["pygame"] = MagicMock()

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.gui import OthelloGUI
from src.dqn_model import OthelloDQN
from src.model import OthelloNet

def test_gui_model_action_input_handling():
    print("Initializing OthelloGUI with mocked Pygame...")
    try:
        gui = OthelloGUI() 
    except Exception as e:
        print(f"GUI Init failed: {e}")
        return

    # --- Test DQN ---
    print("\n--- Testing DQN Handling ---")
    dqn_model = OthelloDQN()
    dqn_model.eval()
    
    valid_moves = np.zeros((8, 8), dtype=bool)
    valid_moves[3, 2] = True
    
    # Case 1: 2D Canonical Input (e.g. from PPOEnv/OthelloEnv)
    print("Testing DQN with 2D input (8, 8)...")
    try:
        obs_2d = np.zeros((8, 8), dtype=int)
        obs_2d[3, 3] = 1 # Self
        obs_2d[4, 4] = -1 # Opponent
        
        # Should convert to (3, 8, 8) and pass to model
        action, display_q = gui._get_model_action(dqn_model, "DQN", obs_2d, valid_moves)
        print(f"Success! Action: {action}, Q-Map Shape: {display_q.shape}")
        
    except Exception as e:
        print(f"FAILED DQN 2D: {e}")
        import traceback
        traceback.print_exc()

    # Case 2: 3D Input (e.g. from OthelloDQNEnv)
    print("\nTesting DQN with 3D input (3, 8, 8)...")
    try:
        obs_3d = np.zeros((3, 8, 8), dtype=np.float32)
        action, display_q = gui._get_model_action(dqn_model, "DQN", obs_3d, valid_moves)
        print(f"Success! Action: {action}")
    except Exception as e:
        print(f"FAILED DQN 3D: {e}")
        import traceback
        traceback.print_exc()

    # --- Test PPO ---
    print("\n--- Testing PPO Handling ---")
    ppo_model = OthelloNet()
    ppo_model.eval()
    
    # Case 3: 2D Canonical Input (Standard)
    print("Testing PPO with 2D input (8, 8)...")
    try:
        obs_2d = np.zeros((8, 8), dtype=int)
        action, q = gui._get_model_action(ppo_model, "PPO", obs_2d, valid_moves)
        print(f"Success! Action: {action}, Q: {q}")
    except Exception as e:
        print(f"FAILED PPO 2D: {e}")
        import traceback
        traceback.print_exc()

    # Case 4: 3D Input (e.g. if passed from DQNEnv by mistake) using logic to strip/convert?
    # My fix logic for PPO: 
    # if obs.ndim == 3 and obs.shape[0] == 3: takes obs[:2]
    print("\nTesting PPO with 3D input (3, 8, 8)...")
    try:
        obs_3d = np.zeros((3, 8, 8), dtype=np.float32)
        action, q = gui._get_model_action(ppo_model, "PPO", obs_3d, valid_moves)
        print(f"Success! Action: {action}")
    except Exception as e:
        print(f"FAILED PPO 3D: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_gui_model_action_input_handling()
