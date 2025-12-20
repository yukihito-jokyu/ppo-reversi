import torch
import numpy as np
import sys
import os

# Ensure src can be imported if run directly
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.env import OthelloEnv
from src.dqn_env import OthelloDQNEnv # For DQN constants/logic if needed, but mainly we just need shape
from src.model import OthelloNet
from src.dqn_model import OthelloDQN

def load_model(path, device):
    """
    Load a model from path, automatically detecting if it's PPO or DQN.
    Returns: (model, model_type)
    model_type: "PPO" or "DQN"
    """
    try:
        checkpoint = torch.load(path, map_location=device)
        keys = checkpoint.keys()
        
        if 'actor_head.weight' in keys:
            model = OthelloNet().to(device)
            model_type = "PPO"
        elif 'fc2.weight' in keys:
            model = OthelloDQN().to(device)
            model_type = "DQN"
        else:
            print(f"Unknown model structure in {path}")
            return None, "Unknown"
            
        model.load_state_dict(checkpoint)
        model.eval()
        return model, model_type
        
    except FileNotFoundError:
        print(f"File not found: {path}")
        return None, "Error"
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None, "Error"

def get_action_wrapper(model, model_type, obs, valid_moves, device):
    """
    Unified action getter for PPO and DQN.
    obs: (8, 8) numpy array (canonical form: 1=Self, -1=Opponent)
    """
    mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool, device=device).unsqueeze(0)
    
    if model_type == "PPO":
        # PPO Input: (Batch, 2, 8, 8)
        # Ch0: Self(1), Ch1: Opponent(-1)
        feature_planes = np.zeros((2, 8, 8), dtype=np.float32)
        feature_planes[0] = (obs == 1).astype(np.float32)
        feature_planes[1] = (obs == -1).astype(np.float32)
        obs_tensor = torch.tensor(feature_planes).unsqueeze(0).to(device)
        
        with torch.no_grad():
            action_idx, _, _, _ = model.get_action(obs_tensor, mask, deterministic=True)
            return action_idx.item()
            
    elif model_type == "DQN":
        # DQN Input: (Batch, 3, 8, 8)
        # Ch0: Self, Ch1: Opponent, Ch2: Color (Always 1 for canonical "Self")
        # In Env, "Color" is 1 for Black, 0 for White.
        # But here we are playing from Agent's perspective using canonical obs.
        # Canonical Obs: "I am always 1 (Black-ish)".
        # Let's standardize: DQN trained with Ch2=1 (if Black) or 0 (if White).
        # PPO trained agent is color-agnostic? Or rather, Canonical form always viewed as "Player 1".
        
        # In DQNEnv._get_obs:
        # obs[0] = My Stones
        # obs[1] = Opp Stones
        # obs[2] = Color Value (1.0 or 0.0)
        
        # When evaluating, we should probably stick to what the agent saw during training.
        # If DQN was trained using self.current_player color info, we must provide it.
        # PROBLEM: 'obs' here is just board state. We don't know "Real Color".
        # But wait, `evaluate` loop tracks `agent_color`.
        
        # Wait, the `obs` passed to this function is canonical (1=Me, -1=Opp).
        # But we need to reconstruct the input tensor.
        # For Color Channel: we strictly need the Real Color information if the model relies on it.
        # However, this wrapper signature only has `obs`.
        # Taking a shortcut: Assume Canonical View implies "My Turn". 
        # But does DQN use "Color" to distinguish "Black Opening" vs "White Opening"?
        # Yes, likely.
        
        # We need to pass `color_val` to this function.
        pass
    return None

def evaluate(model_path, num_games=100, device='cpu', opponent_path=None):
    # Load Main Model
    model, model_type = load_model(model_path, device)
    if not model: return
    print(f"メインモデル ({model_type}) をロードしました: {model_path}")
    
    # Load Opponent
    opponent_model = None
    opponent_type = "Random"
    if opponent_path:
        opponent_model, opponent_type = load_model(opponent_path, device)
        if not opponent_model: return
        print(f"対戦相手モデル ({opponent_type}) をロードしました: {opponent_path}")
    
    print(f"評価モード: {model_type} vs {opponent_type}")

    env = OthelloEnv()
    
    wins = 0
    draws = 0
    losses = 0
    
    print(f"対戦開始 ({num_games} games)...")
    
    for i in range(num_games):
        # Even games: Agent is Black (1). Odd games: Agent is White (-1).
        agent_color = 1 if i % 2 == 0 else -1
        
        obs, _ = env.reset()
        done = False
        
        while not done:
            current_player = env.current_player
            valid_moves = env.game.get_valid_moves(current_player)
            
            if not np.any(valid_moves):
                # Pass: Do not attempt to get action.
                # However, we must ensure the loop proceeds or env state updates?
                # The env.step() is not called, so env state doesn't change?
                # THIS IS THE TRICKY PART.
                # If current_player has no moves, `env.current_player` should NOT be them, 
                # UNLESS the environment logic requires us to "acknowledge" the pass?
                # Our analysis of OthelloEnv.step says it automatically switches if next has valid moves.
                # But it depends on WHO called step previously.
                # If we are in this state, it means the previous step set `current_player` to someone who has NO moves.
                # This contradicts `OthelloEnv.step` analysis (lines 62-83 of src/env.py) which says
                # current_player is always set to someone with moves (or terminated).
                # SO: If we are here, it's an anomaly or start condition?
                # Let's print a warning and break to avoid infinite loop of "Pass->Pass".
                print(f"Warning: Current player {current_player} has no valid moves!")
                break

            if current_player == agent_color:
                # Agent Turn
                action = get_action_unified(model, model_type, obs, valid_moves, device, current_player)
            else:
                # Opponent Turn
                if opponent_model:
                     action = get_action_unified(opponent_model, opponent_type, obs, valid_moves, device, current_player)
                else:
                    # Random
                    indices = np.argwhere(valid_moves.flatten())
                    if len(indices) > 0:
                        action = np.random.choice(indices.flatten())
                    else:
                        action = None # Should act as pass or breaks loop if bug

            # Step
            # If action is None (pass), Env step might fail if not handled?
            # Env.step needs an action index.
            # If no valid moves, env logic usually handles transitions without step called by agent?
            # See env.py: `if not np.any(valid_moves): ...` inside step is for NEXT player.
            # But here we are strictly doing: "Whose turn is it? -> Move".
            # If current_player has NO moves, `valid_moves` is empty.
            # We should probably skip calling step and let game logic proceed?
            # But OthelloEnv.step handles the turn logic for *executed* move.
            # If no moves, we must perform a "Pass" action? 
            # Standard OthelloEnv usually requires a "Pass" mechanic or auto-skips.
            # Let's check env.py.
            # env.py: `step(action)` -> returns next obs.
            # It checks `valid_moves` for *current* player.
            # If we call step with invalid action, it errors.
            # If NO valid moves, we shouldn't act.
            # BUT: `env.current_player` should have been updated to the one who HAS moves?
            # `env.step` logic:
            #   Executes move.
            #   Checks next player. If next can't move -> check current. If current can't -> End.
            #   Else set current_player.
            # So `current_player` ALWAYS has at least 1 move unless Game Over.
            # So `valid_moves` will never be empty here if `not done`.
            
            # Step
            if action is None:
                # Should not happen if validation above works
                print("Error: Action is None")
                break
                
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
        winner = env.game.get_winner()
        if winner == agent_color:
            wins += 1
        elif winner == 0:
            draws += 1
        else:
            losses += 1
            
        if (i + 1) % 10 == 0:
             print(f"Game {i+1}/{num_games} | Win Rate: {wins/(i+1):.2%}")

    print("-" * 30)
    print(f"Result ({num_games} games):")
    print(f"Win: {wins}")
    print(f"Draw: {draws}")
    print(f"Loss: {losses}")
    print(f"Win Rate: {wins/num_games:.2%}")
    print(f"Non-Loss Rate: {(wins+draws)/num_games:.2%}")

def get_action_unified(model, model_type, obs, valid_moves, device, current_player_color):
    mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool, device=device).unsqueeze(0)
    
    if model_type == "PPO":
        # (2, 8, 8)
        feature_planes = np.zeros((2, 8, 8), dtype=np.float32)
        feature_planes[0] = (obs == 1).astype(np.float32)
        feature_planes[1] = (obs == -1).astype(np.float32)
        obs_tensor = torch.tensor(feature_planes).unsqueeze(0).to(device)
        
        with torch.no_grad():
            action_idx, _, _, _ = model.get_action(obs_tensor, mask, deterministic=True)
            return action_idx.item()

    elif model_type == "DQN":
        # (3, 8, 8)
        # Ch0: Own, Ch1: Opp, Ch2: Color (1 if Black, 0 if White)
        feature_planes = np.zeros((3, 8, 8), dtype=np.float32)
        feature_planes[0] = (obs == 1).astype(np.float32)
        feature_planes[1] = (obs == -1).astype(np.float32)
        
        # Color: 1 for Black(1), 0 for White(-1)
        color_val = 1.0 if current_player_color == 1 else 0.0
        feature_planes[2] = np.full((8, 8), color_val, dtype=np.float32)
        
        obs_tensor = torch.tensor(feature_planes).unsqueeze(0).to(device)
        
        with torch.no_grad():
            q_values = model(obs_tensor)
            
            # Check for NaNs
            if torch.isnan(q_values).any():
                # Handling NaNs: replace with -inf or handle gracefully
                # If all NaNs, we pick random valid move?
                pass
                
            q_values[~mask] = -float('inf')
            
            # If all are -inf (e.g. if NaNs made valid moves NaN -> -inf if mask logic fails? No.)
            # If NaNs are present in valid spots:
            # argmax might behave unexpectedly.
            # Safe argmax: replace NaN with -inf
            q_values[torch.isnan(q_values)] = -float('inf')
            
            action = q_values.argmax(dim=1).item()
            return action
            
    return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/evaluate.py <model_path> [num_games] [opponent_path]")
    else:
        path = sys.argv[1]
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
        # argparse would be better but keeping simple for now to match main.py call signature
        # main.py does: evaluate(args.model, args.games, opponent_path=args.opponent)
        # So we don't need to parse argv here if imported.
        # But if run as script?
        pass
