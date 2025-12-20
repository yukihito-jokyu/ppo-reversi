import sys
import os
import torch
import numpy as np


# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.dqn_model import OthelloDQN
from src.dqn_agent import DQNAgent, ReplayBuffer
from src.dqn_env import OthelloDQNEnv

def test_dqn_model_shape():
    model = OthelloDQN()
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 8, 8)
    output = model(dummy_input)
    assert output.shape == (batch_size, 64)
    print("Model shape test passed.")

def test_replay_buffer():
    buffer = ReplayBuffer(capacity=100)
    state = np.zeros((3, 8, 8))
    next_state = np.zeros((3, 8, 8))
    action = 0
    reward = 1.0
    done = False
    valid_mask = np.ones(64, dtype=bool)
    
    buffer.push(state, action, reward, next_state, done, valid_mask)
    assert len(buffer) == 1
    
    batch = buffer.sample(1)
    s, a, r, ns, d, m = batch
    assert s.shape == (1, 3, 8, 8)
    print("Replay buffer test passed.")

def test_dqn_agent_update():
    agent = DQNAgent(buffer_size=100, batch_size=2)
    state = np.zeros((3, 8, 8), dtype=np.float32)
    valid_mask = np.ones(64, dtype=bool)
    
    # Fill buffer
    for _ in range(5):
        agent.memory.push(state, 0, 1.0, state, False, valid_mask)
        
    loss = agent.update()
    assert loss is not None
    print(f"Agent update test passed. Loss: {loss}")

def test_env_features():
    env = OthelloDQNEnv(use_shaped_reward=True)
    obs, info = env.reset()
    assert obs.shape == (3, 8, 8)
    
    # Random move
    action = 0 # Might be invalid
    # Use valid move
    valid_moves = env.get_valid_moves_mask()
    valid_idx = np.where(valid_moves)[0]
    if len(valid_idx) > 0:
        action = valid_idx[0]
        obs, reward, terminating, trunc, inf = env.step(action)
        # obs should be next state
        assert obs.shape == (3, 8, 8)
        # Check reward is float
        assert isinstance(reward, float)
    
    print("Env features test passed.")

if __name__ == "__main__":
    test_dqn_model_shape()
    test_replay_buffer()
    test_dqn_agent_update()
    test_env_features()
    print("All DQN tests passed!")
