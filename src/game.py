import numpy as np
from typing import List, Tuple, Optional

class OthelloGame:
    def __init__(self, board_size: int = 8):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=np.int8)
        self.reset()
        
        # Directions: (row_delta, col_delta)
        self.directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]

    def reset(self):
        """盤面を初期状態にリセットします。"""
        self.board.fill(0)
        center = self.board_size // 2
        # 一般的なオセロの初期配置:
        #  3 4
        # 3 O X
        # 4 X O
        # O=白(-1), X=黒(1)
        self.board[center-1, center-1] = -1
        self.board[center, center] = -1
        self.board[center-1, center] = 1
        self.board[center, center-1] = 1
        return self.board.copy()

    def get_valid_moves(self, player: int) -> np.ndarray:
        """指定されたプレイヤーの合法手（置ける場所）のバイナリマスクを返します。"""
        valid_moves = np.zeros((self.board_size, self.board_size), dtype=bool)
        
        # 最適化: 空いているマスのみをチェック
        empty_squares = np.argwhere(self.board == 0)
        
        for r, c in empty_squares:
            if self._count_flips(r, c, player) > 0:
                valid_moves[r, c] = True
                
        return valid_moves

    def _count_flips(self, r: int, c: int, player: int) -> int:
        """(r, c) に置いた場合に裏返せる石の数を計算します。"""
        if self.board[r, c] != 0:
            return 0
            
        total_flips = 0
        opponent = -player
        
        for dr, dc in self.directions:
            nr, nc = r + dr, c + dc
            flips_in_direction = 0
            
            # 相手の石がある間、その方向に進む
            while 0 <= nr < self.board_size and 0 <= nc < self.board_size and self.board[nr, nc] == opponent:
                flips_in_direction += 1
                nr += dr
                nc += dc
                
            # 自分の石で挟めた場合
            if 0 <= nr < self.board_size and 0 <= nc < self.board_size and self.board[nr, nc] == player:
                total_flips += flips_in_direction
            else:
                # 端に到達、または空きマスに到達した場合は裏返せない
                pass
                
        return total_flips

    def step(self, action: Tuple[int, int], player: int):
        """
        手を実行します。
        戻り値:
            board: 新しい盤面
            total_flips: 裏返した石の総数（0の場合は無効手だが、通常は事前のチェックを想定）
        """
        r, c = action
        if self.board[r, c] != 0:
            raise ValueError(f"無効な手: マス ({r}, {c}) は空いていません。")
            
        total_flips = 0
        opponent = -player
        self.board[r, c] = player # 石を置く
        
        for dr, dc in self.directions:
            nr, nc = r + dr, c + dc
            stones_to_flip = []
            
            while 0 <= nr < self.board_size and 0 <= nc < self.board_size and self.board[nr, nc] == opponent:
                stones_to_flip.append((nr, nc))
                nr += dr
                nc += dc
                
            if 0 <= nr < self.board_size and 0 <= nc < self.board_size and self.board[nr, nc] == player:
                for fr, fc in stones_to_flip:
                    self.board[fr, fc] = player
                total_flips += len(stones_to_flip)
        
        if total_flips == 0:
            # 無効な手の場合に戻す（呼び出し元でチェックすべき）
            self.board[r, c] = 0
            raise ValueError(f"無効な手: ({r}, {c}) は石を裏返せません。")
            
        return self.board.copy(), total_flips

    def is_terminal(self) -> bool:
        """ゲーム終了判定（両者とも打つ場所がない場合）。"""
        return not (np.any(self.get_valid_moves(1)) or np.any(self.get_valid_moves(-1)))

    def get_winner(self) -> int:
        """1 (黒), -1 (白), 0 (引き分け) を返します。"""
        score = np.sum(self.board)
        if score > 0:
            return 1
        elif score < 0:
            return -1
        else:
            return 0
    
    def get_scores(self) -> Tuple[int, int]:
        """(黒の石数, 白の石数) を返します。"""
        black = np.sum(self.board == 1)
        white = np.sum(self.board == -1)
        return black, white

    def __str__(self):
        s = "  0 1 2 3 4 5 6 7\n"
        for r in range(self.board_size):
            s += f"{r} "
            for c in range(self.board_size):
                if self.board[r, c] == 1:
                    s += "● "
                elif self.board[r, c] == -1:
                    s += "○ "
                else:
                    s += "· "
            s += "\n"
        return s
