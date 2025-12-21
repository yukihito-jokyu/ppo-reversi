import pygame
import torch
import numpy as np
import time
from src.env import OthelloEnv
from src.model import OthelloNet
from src.dqn_model import OthelloDQN
from src.dqn_env import OthelloDQNEnv

class OthelloGUI:
    def __init__(self, model_path=None, opponent_path=None):
        pygame.init()
        self.width = 640
        self.width = 640
        self.height = 800 # Increased to accommodate UI
        self.rows = 8
        self.cols = 8
        self.sq_size = self.width // self.cols
        
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("PPO Reversi")
        
        # Colors
        self.GREEN = (34, 139, 34)
        self.BLACK = (0, 0, 0)
        self.WHITE = (255, 255, 255)
        self.GREY = (128, 128, 128)
        self.YELLOW_HIGHLIGHT = (255, 255, 0)
        self.BUTTON_COLOR = (70, 130, 180)
        self.TEXT_COLOR = (255, 255, 255)
        
        self.font = pygame.font.SysFont(None, 40)
        self.large_font = pygame.font.SysFont(None, 60)
        
        # Helper env (for logic)
        self.env = OthelloEnv()
        self.obs, _ = self.env.reset()
        
        # Load Model
        self.model = None
        self.model_type = "Random"
        
        if model_path:
            try:
                # Attempt to load as PPO (OthelloNet)
                checkpoint = torch.load(model_path, map_location='cpu')
                # Simple check based on keys
                keys = checkpoint.keys()
                if 'actor_head.weight' in keys:
                    self.model = OthelloNet()
                    self.model_type = "PPO"
                elif 'fc2.weight' in keys: # DQN usually has fc2 as output
                    self.model = OthelloDQN()
                    self.model_type = "DQN"
                else:
                    print("Unknown model architecture. Defaulting to Random.")
                    self.model = None
                
                if self.model:
                    self.model.load_state_dict(checkpoint)
                    self.model.eval()
                    print(f"モデルをロードしました ({self.model_type}): {model_path}")

                    # If DQN, we need DQN Env wrapper properties?
                    # Actually valid moves logic is same, but observation shape differs.
                    if self.model_type == "DQN":
                        self.env = OthelloDQNEnv() # Replace env with DQN env for consistency
                        self.obs, _ = self.env.reset()

            except FileNotFoundError:
                print(f"モデルが見つかりません。ランダムAIとして動作します。")
            except Exception as e:
                print(f"モデルロードエラー: {e}")

        # Load Opponent Model (for Model vs Model)
        self.opponent_model = None
        self.opponent_type = "Random"
        if opponent_path:
            try:
                checkpoint = torch.load(opponent_path, map_location='cpu')
                keys = checkpoint.keys()
                if 'actor_head.weight' in keys:
                    self.opponent_model = OthelloNet()
                    self.opponent_type = "PPO"
                elif 'fc2.weight' in keys:
                    self.opponent_model = OthelloDQN()
                    self.opponent_type = "DQN"
                else:
                    self.opponent_model = None
                
                if self.opponent_model:
                    self.opponent_model.load_state_dict(checkpoint)
                    self.opponent_model.eval()
                    print(f"対戦相手モデルをロードしました ({self.opponent_type}): {opponent_path}")
            except Exception as e:
                print(f"対戦相手モデルロードエラー: {e}")
        
    def draw_board(self, valid_moves=None, q_values=None, black_label="Black", white_label="White"):
        self.screen.fill(self.GREEN)
        
        # Grid lines
        for i in range(self.rows + 1):
            pygame.draw.line(self.screen, self.BLACK, (0, i * self.sq_size), (self.width, i * self.sq_size))
            pygame.draw.line(self.screen, self.BLACK, (i * self.sq_size, 0), (i * self.sq_size, self.height))
            
        # Stones
        board = self.env.game.board
        for r in range(self.rows):
            for c in range(self.cols):
                center = (c * self.sq_size + self.sq_size // 2, r * self.sq_size + self.sq_size // 2)
                radius = self.sq_size // 2 - 5
                
                if board[r, c] == 1:
                    pygame.draw.circle(self.screen, self.BLACK, center, radius)
                elif board[r, c] == -1:
                    pygame.draw.circle(self.screen, self.WHITE, center, radius)
                    
        # Highlight valid moves
        if valid_moves is not None:
            idxs = np.argwhere(valid_moves)
            for r, c in idxs:
                center = (c * self.sq_size + self.sq_size // 2, r * self.sq_size + self.sq_size // 2)
                pygame.draw.circle(self.screen, self.YELLOW_HIGHLIGHT, center, 5)

        # Draw Q-values / Heatmap
        if q_values is not None and valid_moves is not None:
            # Normalize if needed
            # PPO: already 0-1 (mostly)
            # DQN: unbounded float
            
            # Extract valid values for normalization
            valid_indices = np.where(valid_moves)
            valid_vals = []
            if len(valid_indices[0]) > 0:
                valid_vals = q_values[valid_moves].flatten()
            
            min_val = np.min(valid_vals) if len(valid_vals) > 0 else 0
            max_val = np.max(valid_vals) if len(valid_vals) > 0 else 1
            
            # Avoid divide by zero
            if max_val == min_val:
                max_val = min_val + 1e-6

            for r, c in zip(*valid_indices):
                val = q_values[r, c]
                
                # Normalize to 0-1
                # If PPO (prob), it's already 0-1, but min-max spreading helps visualize relative diffs even if all low.
                # User asked for "Highlight high values".
                # PPO probs form a distribution summing to 1.
                # DQN Q-values are absolute.
                
                # Let's try Min-Max normalization for BOTH to maximize contrast.
                norm_val = (val - min_val) / (max_val - min_val)
                norm_val = np.clip(norm_val, 0.0, 1.0)
                
                # Color Map: Blue (Low) -> Red (High)
                # Simple interpolation
                # 0.0 -> (0, 0, 255)
                # 0.5 -> (255, 255, 0) ? Or just Blue-Red gradient
                # Let's do Blue -> Red
                red = int(255 * norm_val)
                blue = int(255 * (1 - norm_val))
                color = (red, 0, blue)
                
                center = (c * self.sq_size + self.sq_size // 2, r * self.sq_size + self.sq_size // 2)
                
                # Draw filled circle (heatmap)
                pygame.draw.circle(self.screen, color, center, self.sq_size // 3)
                
                # Highlight valid move ring on top for structure
                pygame.draw.circle(self.screen, self.YELLOW_HIGHLIGHT, center, self.sq_size // 3 + 2, 2)

                # Text
                text_surf = self.font.render(f"{val:.2f}", True, self.WHITE) # White text on colored bg
                text_rect = text_surf.get_rect(center=center)
                self.screen.blit(text_surf, text_rect)

        # Draw Score and Labels
        black_score = np.sum(board == 1)
        white_score = np.sum(board == -1)
        
        info_y_start = self.rows * self.sq_size + 20
        
        # Black Info
        b_text = f"Black: {black_score} [{black_label}]"
        b_surf = self.font.render(b_text, True, self.BLACK)
        self.screen.blit(b_surf, (20, info_y_start))
        
        # White Info
        w_text = f"White: {white_score} [{white_label}]"
        w_surf = self.font.render(w_text, True, self.BLACK) # Use Black text for readability
        self.screen.blit(w_surf, (self.width // 2, info_y_start))

    def draw_controls(self):
        # Draw "Next" button in Model vs Model mode
        # Bottom area
        btn_rect = pygame.Rect(self.width//2 - 100, self.height - 60, 200, 50)
        pygame.draw.rect(self.screen, self.BUTTON_COLOR, btn_rect)
        text = self.font.render("Next", True, self.TEXT_COLOR)
        self.screen.blit(text, (btn_rect.centerx - text.get_width()//2, btn_rect.centery - text.get_height()//2))
        return btn_rect

    def _process_obs(self, obs):
        if self.model_type == "DQN":
             # DQN Expects (3, 8, 8) and obs is already (3, 8, 8) from env
             return torch.tensor(obs).unsqueeze(0).float()
        else:
            # PPO Expects (2, 8, 8) - likely canonical
            # PPO Env (old) returned (8, 8) array with -1, 1?
            # src/env.py: return (self.board * self.current_player) -> Shape (8, 8)
            # PPO Model needs (2, 8, 8) from (Batch, 2, 8, 8) forward input.
            # But the PPOAgent likely handled this transform? 
            # In gui run_human_vs_ai (old), it was:
            # feature_planes[0] = (obs == 1)
            feature_planes = np.zeros((2, 8, 8), dtype=np.float32)
            feature_planes[0] = (obs == 1).astype(np.float32) # Own
            # If obs is canonical, then -1 is Opponent
            feature_planes[1] = (obs == -1).astype(np.float32) # Opponent
            return torch.tensor(feature_planes).unsqueeze(0)

    def _get_model_action(self, model, model_type, obs, valid_moves, current_player=1):
        with torch.no_grad():
            if model_type == "DQN":
                # Check input shape
                # If obs is (8, 8), convert to (3, 8, 8)
                if obs.ndim == 2:
                    feature_planes = np.zeros((3, 8, 8), dtype=np.float32)
                    feature_planes[0] = (obs == 1).astype(np.float32) # Canonical Self
                    feature_planes[1] = (obs == -1).astype(np.float32) # Canonical Opponent
                    # Color Channel
                    # Env color: Black=1, White=-1. 
                    # DQN trained with: Black=1.0, White=0.0 in 3rd channel.
                    # run_model_vs_model uses env.current_player which is 1 or -1.
                    color_val = 1.0 if current_player == 1 else 0.0
                    feature_planes[2] = np.full((8, 8), color_val, dtype=np.float32)
                    obs_tensor = torch.tensor(feature_planes).unsqueeze(0)
                else:
                    # Already (3, 8, 8)
                    obs_tensor = torch.tensor(obs).unsqueeze(0).float()
                
                q_values = model(obs_tensor)
                display_q = q_values.squeeze().numpy().reshape(8, 8)
                
                mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool).unsqueeze(0)
                q_values[~mask] = -float('inf')
                action = q_values.argmax(dim=1).item()
                return action, display_q
            else: # PPO
                # PPO expects (2, 8, 8)
                if obs.ndim == 3 and obs.shape[0] == 3:
                     # If format is DQN (3, 8, 8), convert to PPO (2, 8, 8)
                     # Take first 2 channels
                     obs_tensor = torch.tensor(obs[:2]).unsqueeze(0).float()
                elif obs.ndim == 2:
                    feature_planes = np.zeros((2, 8, 8), dtype=np.float32)
                    feature_planes[0] = (obs == 1).astype(np.float32)
                    feature_planes[1] = (obs == -1).astype(np.float32)
                    obs_tensor = torch.tensor(feature_planes).unsqueeze(0)
                else:
                     obs_tensor = torch.tensor(obs).unsqueeze(0).float()

                mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool).unsqueeze(0)
                
                # Calculate Probabilities for Display
                logits, value = model(obs_tensor)
                
                # Mask invalid moves
                HUGE_NEG = -1e9
                # If mask is (1, 64) and logits is (1, 64)
                logits = torch.where(mask, logits, torch.tensor(HUGE_NEG, device=logits.device))
                
                # Probabilities
                probs = torch.nn.functional.softmax(logits, dim=1)
                display_q = probs.squeeze().detach().numpy().reshape(8, 8)
                
                # Get Action (Deterministic for GUI usually, but maybe stochastic?)
                # Evaluating usually implies deterministic (argmax of probs)
                action_idx = torch.argmax(probs, dim=1)
                
                return action_idx.item(), display_q

    def show_game_over_screen(self, winner):
        if winner == 1:
            text = "Winner: Black (1)"
        elif winner == -1:
            text = "Winner: White (-1)"
        else:
            text = "Draw"
            
        # Overlay
        s = pygame.Surface((self.width, self.height))
        s.set_alpha(200)
        s.fill((0,0,0))
        self.screen.blit(s, (0,0))
        
        # Text
        text_surf = self.large_font.render(text, True, self.WHITE)
        self.screen.blit(text_surf, (self.width//2 - text_surf.get_width()//2, self.height//2 - 100))
        
        # Buttons
        rematch_btn = pygame.Rect(self.width//2 - 100, self.height//2, 200, 50)
        quit_btn = pygame.Rect(self.width//2 - 100, self.height//2 + 70, 200, 50)
        
        pygame.draw.rect(self.screen, self.BUTTON_COLOR, rematch_btn)
        pygame.draw.rect(self.screen, self.BUTTON_COLOR, quit_btn)
        
        rematch_text = self.font.render("Rematch", True, self.TEXT_COLOR)
        quit_text = self.font.render("Quit", True, self.TEXT_COLOR)
        
        self.screen.blit(rematch_text, (rematch_btn.centerx - rematch_text.get_width()//2, rematch_btn.centery - rematch_text.get_height()//2))
        self.screen.blit(quit_text, (quit_btn.centerx - quit_text.get_width()//2, quit_btn.centery - quit_text.get_height()//2))
        
        pygame.display.flip()
        
        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return "quit"
                if event.type == pygame.MOUSEBUTTONDOWN:
                    x, y = event.pos
                    if rematch_btn.collidepoint(x, y):
                        return "rematch"
                    if quit_btn.collidepoint(x, y):
                        return "quit"
            pygame.time.wait(100)

    def run_human_vs_ai(self, ai_player=-1, debug=False): # AI defaults to White (-1)
        # Main Loop
        app_running = True
        
        print("Human vs AI モード開始")
        print("Human: BLACK (先手), AI: WHITE (後手)" if ai_player == -1 else "AI: BLACK (先手), Human: WHITE (後手)")
        
        while app_running:
            # Game Loop
            game_running = True
            clock = pygame.time.Clock()
            self.obs, _ = self.env.reset()
            
            while game_running:
                # Check game over
                if self.env.game.is_terminal():
                    winner = self.env.game.get_winner()
                    print(f"Game Over! Winner: {winner}")
                    
                    # Draw final state
                    self.draw_board()
                    pygame.display.flip()
                    pygame.time.wait(500)
                    
                    result = self.show_game_over_screen(winner)
                    if result == "quit":
                        app_running = False
                    game_running = False # Break inner loop to restart or quit
                    continue
                
                current_player = self.env.current_player
                valid_moves = self.env.game.get_valid_moves(current_player)
                
                # Draw
                # Determine labels
                b_label = "Human" if ai_player == -1 else f"AI ({self.model_type})"
                w_label = f"AI ({self.model_type})" if ai_player == -1 else "Human"
                
                display_q = None
                
                # Debug Visualization (Show what AI thinks even only for current player)
                if debug and self.model and not self.env.game.is_terminal():
                     # Calculate evaluation for CURRENT player
                     # Note: _get_model_action uses current_player logic
                     # User Request: Show ONLY for AI turn
                     if current_player == ai_player and np.any(valid_moves):
                         _, display_q = self._get_model_action(self.model, self.model_type, self.obs, valid_moves, current_player)

                # If debug is on, we want to show the heatmap, which strictly requires valid_moves to be passed to draw_board.
                # So we pass valid_moves if (Human Turn OR Debug Mode).
                show_moves = valid_moves if (current_player != ai_player or debug) else None
                self.draw_board(show_moves, q_values=display_q, black_label=b_label, white_label=w_label)
                
                # If Debug, show "Next" button and wait for click during AI turn
                if debug and current_player == ai_player and not self.env.game.is_terminal():
                    btn_rect = self.draw_controls()
                    pygame.display.flip()
                    
                    waiting_for_next = True
                    while waiting_for_next:
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT:
                                app_running = False
                                game_running = False
                                waiting_for_next = False
                            
                            if event.type == pygame.MOUSEBUTTONDOWN:
                                x, y = event.pos
                                if btn_rect.collidepoint(x, y):
                                    waiting_for_next = False
                        
                        if not app_running: break
                        pygame.time.wait(50)
                else:
                    pygame.display.flip()
                
                if not app_running: break
                
                if not np.any(valid_moves) and not self.env.game.is_terminal():
                     # Pass handling (auto-skip loop iteration essentially)
                     pass
                
                # AI Turn
                if current_player == ai_player and not self.env.game.is_terminal():
                    # AI makes move
                    pygame.event.pump() # Keep window responsive
                    
                    # If NOT debug, we sleep. If debug, we already waited for click above.
                    if not debug:
                        time.sleep(0.5) # Thinking time
                    
                    if self.model:
                        with torch.no_grad():
                            obs_tensor = self._process_obs(self.obs)
                            # Mask invalid moves
                            mask = torch.tensor(valid_moves.flatten(), dtype=torch.bool).unsqueeze(0)
                            
                            if self.model_type == "DQN":
                                q_values = self.model(obs_tensor)
                                # Q-values for display
                                display_q = q_values.squeeze().numpy().reshape(8, 8)
                                # For action selection
                                q_values[~mask] = -float('inf')
                                action = q_values.argmax(dim=1).item()
                                
                                # Redraw board with Q values before moving
                                b_label = "Human" if ai_player == -1 else f"AI ({self.model_type})"
                                w_label = f"AI ({self.model_type})" if ai_player == -1 else "Human"
                                self.draw_board(valid_moves, display_q, black_label=b_label, white_label=w_label)
                                pygame.display.flip()
                                pygame.time.wait(500) # Wait a bit to show Q values
                            else:
                                action_idx, _, _, _ = self.model.get_action(obs_tensor, mask, deterministic=True)
                                action = action_idx.item()
                    else:
                        # Random
                        indices = np.argwhere(valid_moves.flatten())
                        action = np.random.choice(indices.flatten())
                    
                    self.obs, reward, terminated, truncated, _ = self.env.step(action)
                    print(f"AI plays: {divmod(action, 8)}")
                    continue

                # Event Loop (Human Turn)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        game_running = False
                        app_running = False
                        
                    if event.type == pygame.MOUSEBUTTONDOWN and current_player != ai_player:
                        if self.env.game.is_terminal(): continue
                        
                        x, y = pygame.mouse.get_pos()
                        c = x // self.sq_size
                        r = y // self.sq_size
                        
                        if valid_moves[r, c]:
                            action = r * 8 + c
                            self.obs, reward, terminated, truncated, _ = self.env.step(action)
                            print(f"Human plays: {(r, c)}")
                
                clock.tick(30)
            
        pygame.quit()

    def run_model_vs_model(self):
        app_running = True
        print("Model vs Model モード開始")
        print(f"Black: {self.model_type}, White: {self.opponent_type}")
        
        while app_running:
            game_running = True
            clock = pygame.time.Clock()
            self.obs, _ = self.env.reset()
            current_q_display = None
            
            # Pre-calculate for the FIRST turn
            current_player = self.env.current_player
            valid_moves = self.env.game.get_valid_moves(current_player)
            active_model = self.model if current_player == 1 else self.opponent_model
            active_type = self.model_type if current_player == 1 else self.opponent_type
            
            pending_action = None
            current_q_display = None
            
            if active_model and not self.env.game.is_terminal() and np.any(valid_moves):
                 pending_action, current_q_display = self._get_model_action(active_model, active_type, self.obs, valid_moves, current_player)
            
            while game_running:
                # 1. State Check (Terminal)
                if self.env.game.is_terminal():
                    winner = self.env.game.get_winner()
                    print(f"Game Over! Winner: {winner}")
                    self.draw_board()
                    # Just in case, show final board
                    pygame.display.flip()
                    pygame.time.wait(500)
                    result = self.show_game_over_screen(winner)
                    if result == "quit": app_running = False
                    game_running = False
                    continue
                
                # Check for Pass logic (No valid moves but game not over)
                # OthelloEnv step() automatically switches turn if current has no moves.
                # However, we need to detect if we ARE in a state where we should display "Pass" or just skip?
                # If valid_moves is empty here, it means the previous step didn't switch to a player with moves?
                # No, env.step guarantees next player has moves or game over.
                # So valid_moves should NOT be empty here unless game over.
                
                # Draw
                # Ensure we use labels correctly
                b_label = f"{self.model_type}"
                w_label = f"{self.opponent_type}"
                self.draw_board(valid_moves, current_q_display, black_label=b_label, white_label=w_label) 
                
                btn_rect = self.draw_controls() # Draw button on top
                
                # Turn Info
                info_text = f"Turn: {'Black (1)' if current_player==1 else 'White (-1)'}"
                text_surf = self.font.render(info_text, True, self.BLACK)
                self.screen.blit(text_surf, (10, 10))
                
                pygame.display.flip()
                
                # Wait for interaction
                waiting_input = True
                while waiting_input:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            game_running = False
                            app_running = False
                            waiting_input = False
                        
                        if event.type == pygame.MOUSEBUTTONDOWN:
                            x, y = event.pos
                            if btn_rect.collidepoint(x, y):
                                # Next Step Clicked
                                # Execute Move
                                waiting_input = False
                                
                                if pending_action is not None:
                                    self.obs, reward, terminated, truncated, _ = self.env.step(pending_action)
                                    print(f"Player {current_player} plays: {divmod(pending_action, 8)}")
                                else:
                                    # Fallback for Random or No Model
                                    # If no pending action but valid moves exist (Random Agent)
                                    if not active_model:
                                         indices = np.argwhere(valid_moves.flatten())
                                         if len(indices) > 0:
                                            action = np.random.choice(indices.flatten())
                                            self.obs, reward, terminated, truncated, _ = self.env.step(action)
                                            print(f"Player {current_player} (Random) plays: {divmod(action, 8)}")
                                
                                # Prepare for NEXT Turn
                                if not terminated and not self.env.game.is_terminal():
                                    current_player = self.env.current_player
                                    valid_moves = self.env.game.get_valid_moves(current_player)
                                    active_model = self.model if current_player == 1 else self.opponent_model
                                    active_type = self.model_type if current_player == 1 else self.opponent_type
                                    
                                    pending_action = None
                                    current_q_display = None
                                    
                                    if active_model and np.any(valid_moves):
                                        pending_action, current_q_display = self._get_model_action(active_model, active_type, self.obs, valid_moves, current_player)

                                
                    clock.tick(30)
                    if not app_running: break
                
            if not app_running: break
        pygame.quit()

if __name__ == "__main__":
    # Test
    gui = OthelloGUI()
    gui.run_human_vs_ai()
