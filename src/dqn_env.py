import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.game import OthelloGame

class OthelloDQNEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self, render_mode=None, use_shaped_reward=False):
        self.game = OthelloGame()
        self.action_space = spaces.Discrete(64) # 0-63
        # Observation: (3, 8, 8)
        # Ch0: My Data (1 if my stone, else 0)
        # Ch1: Opponent Data (1 if opp stone, else 0)
        # Ch2: Color (1 if Black, 0 if White) - Constant plane
        self.observation_space = spaces.Box(low=0, high=1, shape=(3, 8, 8), dtype=np.float32)
        
        self.render_mode = render_mode
        self.use_shaped_reward = use_shaped_reward
        
        self.current_player = 1 # 1=Black, -1=White
        self.board = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = self.game.reset()
        self.current_player = 1
        return self._get_obs(), {}

    def step(self, action):
        """
        Execute action for current player.
        Returns:
            obs: Next state (from NEXT player's perspective, or current if repeat)
            reward: Reward for CURRENT player
            terminated: Boolean
            truncated: Boolean
            info: Dict
        """
        r, c = divmod(action, 8)
        
        # 1. Check validity
        # In DQN, we usually Mask actions. If invalid action is chosen despite masking,
        # it's a severe error or we punish heavily.
        # Here we assume the agent MIGHT pick invalid if epsilon-greedy picks random.
        valid_moves = self.game.get_valid_moves(self.current_player)
        if not valid_moves[r, c]:
            # Invalid move punishment
            return self._get_obs(), -1.0, True, False, {"error": "Invalid Move", "valid_moves": valid_moves}

        # 2. Execute Move
        self.board, flips = self.game.step((r, c), self.current_player)
        
        # 3. Check Game State (Next player logic)
        terminated = False
        reward = 0.0
        
        next_player = -self.current_player
        
        # Check if next player can move
        if not np.any(self.game.get_valid_moves(next_player)):
            # Pass
            if not np.any(self.game.get_valid_moves(self.current_player)):
                # Game Over
                terminated = True
                winner = self.game.get_winner()
                reward = self._calculate_reward(winner)
            else:
                # Next player enters pass state, control returns to current_player
                # But in standard RL loop, we return state for "Next Agent".
                # If Next Agent is SAME agent (self-play), it's fine.
                # If Next Agent is Opponent, we need to return Opponent's state.
                # WAIT: If it is PASS, the "Next Agent" to act IS `self.current_player`.
                # So we do NOT switch `next_player`.
                next_player = self.current_player
        
        self.current_player = next_player
        obs = self._get_obs()
        
        return obs, reward, terminated, False, {}

    def _calculate_reward(self, winner):
        if winner == self.current_player:
            base_reward = 1.0
        elif winner == -self.current_player:
            base_reward = -1.0
        else:
            base_reward = 0.0
            
        if self.use_shaped_reward:
            # Add stone difference fraction
            black, white = self.game.get_scores()
            my_stones = black if self.current_player == 1 else white
            opp_stones = white if self.current_player == 1 else black
            diff = (my_stones - opp_stones) / 64.0
            # Combine: mainly win/loss, but diff helps distinguish "big win" vs "small win"?
            # Or just use diff? User asked for "adjustment mechanism".
            # Let's add diff to base.
            return base_reward + diff * 0.1 # Small factor
        else:
            return base_reward

    def _get_obs(self):
        # Create (3, 8, 8) tensor
        obs = np.zeros((3, 8, 8), dtype=np.float32)
        
        # My stones (1 if board==current_player)
        obs[0] = (self.board == self.current_player).astype(np.float32)
        
        # Opponent stones (1 if board==-current_player)
        obs[1] = (self.board == -self.current_player).astype(np.float32)
        
        # Color plane
        # If current_player is Black (1), fill with 1.
        # If current_player is White (-1), fill with 0.
        color_val = 1.0 if self.current_player == 1 else 0.0
        obs[2] = np.full((8, 8), color_val, dtype=np.float32)
        
        return obs

    def get_valid_moves_mask(self):
         # Helper to get flat mask for DQN
         mask_2d = self.game.get_valid_moves(self.current_player)
         return mask_2d.flatten().astype(bool)

