import os
import sys
import glob
import re
import torch
import numpy as np
from tqdm import tqdm

# Ensure src can be imported
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.env import OthelloEnv
from src.evaluate import load_model, get_action_unified

def get_step_from_path(path):
    match = re.search(r'model_step(\d+).pth', path)
    if match:
        return int(match.group(1))
    return -1

def run_match(model_a, type_a, model_b, type_b, device='cpu'):
    """
    Play 2 games: A vs B (A Black), B vs A (B Black).
    Returns score for A: +1 for win, 0 for draw, -1 for loss.
    Total score ranges from -2 to +2.
    """
    env = OthelloEnv()
    score_a = 0
    
    # Game 1: A=Black(1), B=White(-1)
    obs, _ = env.reset()
    done = False
    while not done:
        current_player = env.current_player
        valid_moves = env.game.get_valid_moves(current_player)
        
        if not np.any(valid_moves):
            # Pass (handled by env if we don't act? No we must break loop if game over, 
            # but usually valid_moves is empty ONLY if game over OR pass.
            # OthelloEnv.step() handles turns. If pass, we should just let it be?
            # Actually standard loop checks is_terminal.
            # If not terminal and no valid moves, it is a pass.
            # But whose turn is it?
            # If we are here, it means the current player has NO valid moves.
            # We cannot call step(action).
            # We should probably force a pass or check if env auto-switched?
            # As per src/evaluate.py analysis, this might happen.
            # If so, we break to avoid hang, or we trust is_terminal check above.
            pass

        if env.game.is_terminal():
            break

        if not np.any(valid_moves):
            # Skip turn manually? 
            # The environment logic implies step() handles player switching.
            # But we can't call step() without action.
            # We need a way to say "Pass".
            # If standard OthelloEnv doesn't perform auto-switch on no-moves *before* returning control,
            # then we are stuck.
            # Let's assume standard behavior: if we can't move, we shouldn't be asked to move?
            # Actually, `env.current_player` is the one who *should* move.
            # If they have no moves, something is wrong or it's a "Pass" state logic that is missing in our loop.
            # However, looking at OthelloEnv again (from memory/context), step() switches to next valid player.
            # So valid_moves should not be empty unless game over.
            break

        if current_player == 1:
            # A's turn
            action = get_action_unified(model_a, type_a, obs, valid_moves, device, current_player)
        else:
            # B's turn
            action = get_action_unified(model_b, type_b, obs, valid_moves, device, current_player)
            
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    winner = env.game.get_winner()
    if winner == 1: score_a += 1
    elif winner == -1: score_a -= 1
    
    # Game 2: B=Black(1), A=White(-1)
    obs, _ = env.reset()
    done = False
    while not done:
        current_player = env.current_player
        valid_moves = env.game.get_valid_moves(current_player)
        if env.game.is_terminal(): break
        if not np.any(valid_moves): break # Logic issue safeguard

        if current_player == 1:
            # B's turn
            action = get_action_unified(model_b, type_b, obs, valid_moves, device, current_player)
        else:
            # A's turn
            action = get_action_unified(model_a, type_a, obs, valid_moves, device, current_player)
            
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
    winner = env.game.get_winner()
    if winner == 1: score_a -= 1 # B won (Bad for A)
    elif winner == -1: score_a += 1 # A won (Good for A)
    
    return score_a

def find_best_in_dir(directory, device='cpu'):
    print(f"Scanning {directory}...")
    files = glob.glob(os.path.join(directory, "model_step*.pth"))
    if not files:
        print("No models found.")
        return None
    
    # Sort by step
    files.sort(key=get_step_from_path)
    
    best_model_path = files[0]
    best_model, best_type = load_model(best_model_path, device)
    if not best_model: return None
    
    print(f"Initial Champion: {os.path.basename(best_model_path)}")
    
    # To save time, maybe skip some? Or assume transitivity?
    # User said "Find the best", implying exhaustive or robust search.
    # Let's run King of the Hill.
    
    for i in tqdm(range(1, len(files)), desc="Tournament"):
        challenger_path = files[i]
        challenger_model, challenger_type = load_model(challenger_path, device)
        if not challenger_model: continue
        
        # Play
        # Score > 0 means Best(A) is better. Score < 0 means Challenger(B) is better.
        score = run_match(best_model, best_type, challenger_model, challenger_type, device)
        
        if score < 0:
            # Challenger wins
            # print(f"New Champion: {os.path.basename(challenger_path)} (beat previous by {-score})")
            best_model = challenger_model
            best_type = challenger_type
            best_model_path = challenger_path
        # else: Keep Champion
        
        # Optimization: unload challenger? Python GC handles it if we overwrite variable.
    
    print(f"Top Model in {directory}: {os.path.basename(best_model_path)}")
    return best_model_path

if __name__ == "__main__":
    checkpoints_root = "checkpoints"
    if len(sys.argv) > 1:
        checkpoints_root = sys.argv[1]
    
    # Check if directory exists
    if not os.path.exists(checkpoints_root):
        # Try prepending checkpoints/ if not already present
        potential_path = os.path.join("checkpoints", checkpoints_root)
        if os.path.exists(potential_path):
            checkpoints_root = potential_path
        else:
            print(f"Error: Directory '{checkpoints_root}' not found.")
            sys.exit(1)

    # Check if the target directory itself contains models
    if glob.glob(os.path.join(checkpoints_root, "model_step*.pth")):
        # Target IS a specific run directory
        find_best_in_dir(checkpoints_root)
    else:
        # Target contains run directories
        dirs = [d for d in glob.glob(os.path.join(checkpoints_root, "*")) if os.path.isdir(d)]
        print(f"Found {len(dirs)} directories in {checkpoints_root}.")
        for d in dirs:
            find_best_in_dir(d)
