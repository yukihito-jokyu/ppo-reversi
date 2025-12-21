import sys
import os
import argparse

# Add current directory to sys.path to ensure 'src' module is found
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from src.env import OthelloEnv
from src.model import OthelloNet
from src.ppo import PPOAgent
from src.trainer import Trainer
from src.gui import OthelloGUI
from src.evaluate import evaluate
from src.dqn_agent import DQNAgent
from src.dqn_env import OthelloDQNEnv
from src.dqn_trainer import DQNTrainer

def train(args):
    env = OthelloEnv()
    model = OthelloNet()
    
    # Load checkpoint if specified
    if args.load:
        import torch
        if os.path.exists(args.load):
            model.load_state_dict(torch.load(args.load))
            print(f"Loaded model from {args.load}")
    
    agent = PPOAgent(model, device=args.device)
    
    # Load Opponent if specified
    opponent_agent = None
    opponent_type = None
    if args.opponent:
        from src.evaluate import load_model
        opponent_model, opponent_type = load_model(args.opponent, device=args.device)
        if opponent_model:
            print(f"Opponent loaded: {args.opponent} ({opponent_type})")
            opponent_agent = opponent_model
        else:
            print(f"Error: Failed to load opponent from {args.opponent}")
            sys.exit(1)

    trainer = Trainer(agent, env, opponent=opponent_agent, opponent_type=opponent_type)
    
    trainer.train(
        total_timesteps=args.timesteps,
        steps_per_update=args.steps_per_update,
        save_interval=args.save_interval
    )

def gui(args):
    gui = OthelloGUI(model_path=args.model, opponent_path=args.opponent)
    
    if args.opponent:
        gui.run_model_vs_model()
    else:
        gui.run_human_vs_ai(ai_player=args.ai_color, debug=args.debug) # -1=White, 1=Black

def train_dqn(args):
    env = OthelloDQNEnv(use_shaped_reward=args.shaped_reward)
    agent = DQNAgent(device=args.device, lr=args.lr, buffer_size=args.buffer_size, batch_size=args.batch_size)
    
    if args.load:
        import os
        if os.path.exists(args.load):
            agent.load(args.load)
            print(f"Loaded DQN model from {args.load}")

    trainer = DQNTrainer(agent, env)
    trainer.train(
        total_timesteps=args.timesteps,
        target_update_freq=args.target_update_freq,
        save_interval=args.save_interval,
        epsilon_decay=args.epsilon_decay
    )

def main():
    parser = argparse.ArgumentParser(description="PPO Reversi")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("--timesteps", type=int, default=100000)
    train_parser.add_argument("--steps_per_update", type=int, default=512)
    train_parser.add_argument("--save_interval", type=int, default=10000)
    train_parser.add_argument("--device", type=str, default="cpu")
    train_parser.add_argument("--load", type=str, default=None, help="Path to checkpoint load")
    train_parser.add_argument('--opponent', type=str, default=None, help='Path to opponent model (PPO or DQN). If set, trains against this fixed opponent.')
    
    # Train DQN command
    dqn_parser = subparsers.add_parser("train_dqn", help="Train DQN model")
    dqn_parser.add_argument("--timesteps", type=int, default=1000000)
    dqn_parser.add_argument("--buffer_size", type=int, default=100000)
    dqn_parser.add_argument("--batch_size", type=int, default=32)
    dqn_parser.add_argument("--lr", type=float, default=1e-4, help="Learning Rate")
    dqn_parser.add_argument("--target_update_freq", type=int, default=1000)
    dqn_parser.add_argument("--save_interval", type=int, default=10000)
    dqn_parser.add_argument("--epsilon_decay", type=int, default=100000)
    dqn_parser.add_argument("--device", type=str, default="cpu")
    dqn_parser.add_argument("--load", type=str, default=None)
    dqn_parser.add_argument("--shaped_reward", action="store_true", help="Use stone difference reward")
    
    # GUI command
    gui_parser = subparsers.add_parser("gui", help="Run GUI")
    gui_parser.add_argument("--model", type=str, default=None, help="Path to model checkpoint")
    gui_parser.add_argument("--opponent", type=str, default=None, help="Path to opponent model (optional)")
    gui_parser.add_argument("--ai_color", type=int, default=-1, help="AI color: 1 for Black, -1 for White (default)")
    gui_parser.add_argument("--debug", action="store_true", help="Show model evaluation in Human vs AI mode")

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate model against Random Agent or another model")
    eval_parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    eval_parser.add_argument("--opponent", type=str, default=None, help="Path to opponent model checkpoint (optional)")
    eval_parser.add_argument("--games", type=int, default=100, help="Number of games")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train(args)
    elif args.command == "train_dqn":
        train_dqn(args)
    elif args.command == "gui":
        gui(args)
    elif args.command == "evaluate":
        evaluate(args.model, args.games, opponent_path=args.opponent)

if __name__ == "__main__":
    main()
