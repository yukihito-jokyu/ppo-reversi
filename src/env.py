import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.game import OthelloGame

class OthelloEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}

    def __init__(self, render_mode=None):
        self.game = OthelloGame()
        self.action_space = spaces.Discrete(64) # 0-63
        # Observation: 8x8 grid.
        # We will use canonical form: I am always 1, opponent is -1.
        self.observation_space = spaces.Box(low=-1, high=1, shape=(8, 8), dtype=np.float32)
        
        self.render_mode = render_mode
        self.window = None
        self.clock = None
        
        self.current_player = 1 # 1=Black, -1=White
        self.board = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = self.game.reset()
        self.current_player = 1
        
        return self._get_obs(), {}

    def step(self, action):
        """
        現在の手番プレイヤーのアクションを実行します。
        戻り値:
            obs: 次の状態 (次のプレイヤー視点のCanonical Form)
            reward: 現在のプレイヤー（アクションした側）への報酬
            terminated: 終了フラグ
            truncated: 打ち切りフラグ
            info: 追加情報
        """
        # アクションインデックスを(r, c)に変換
        r, c = divmod(action, 8)
        
        # 有効性のチェック (エージェント側でマスク処理すべき)
        # 無効な手が来た場合はエラーにするか、大きなペナルティを与える。
        # PPOではAction Maskingを使うのが前提。
        try:
            self.board, flips = self.game.step((r, c), self.current_player)
        except ValueError:
            # 無効な手
            # PPOではAction Maskingが必須。もし無効な手がすり抜けてきたらバグ。
            # ここではエピソードを終了させる。
            return self._get_obs(), -1.0, True, False, {"error": "無効な手です"}

        # ゲーム終了またはパスの判定
        terminated = False
        reward = 0.0
        
        # 手番交代
        next_player = -self.current_player
        
        # 次のプレイヤーに打てる手があるか確認
        if not np.any(self.game.get_valid_moves(next_player)):
            # パス発生
            # 元のプレイヤー（current_player）に打てる手があるか再確認 -> あれば連続手番
            # もし元のプレイヤーも打てなければ -> ゲーム終了
            if not np.any(self.game.get_valid_moves(self.current_player)):
                terminated = True
                winner = self.game.get_winner()
                if winner == self.current_player:
                    reward = 1.0
                elif winner == -self.current_player:
                    reward = -1.0
                else:
                    reward = 0.0 # 引き分け
            else:
                # パスして元のプレイヤーの手番に戻る
                # 注: パス自体に報酬はなし、状態遷移のみ
                next_player = self.current_player
        else:
            # 次のプレイヤーへ
            pass

        self.current_player = next_player
        
        # 次の手番プレイヤー視点の観測（Canonical Form）
        obs = self._get_obs()
        
        return obs, reward, terminated, False, {}

    def _get_obs(self):
        # Canonical Form: 盤面 × current_player
        # これにより、常に「自分の石=1」「相手の石=-1」に見えるようになる
        return (self.board * self.current_player).astype(np.float32)

    def render(self):
        if self.render_mode == 'human':
            self._render_pygame()

    def _render_pygame(self):
        # We will implement this in Step 5 or whenever requested.
        # Placeholder for now.
        print(self.game)

    def close(self):
        if self.window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
