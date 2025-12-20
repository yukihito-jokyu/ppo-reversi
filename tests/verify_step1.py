import sys
import os
sys.path.append(os.getcwd())

import numpy as np
from src.env import OthelloEnv

def test_random_game():
    env = OthelloEnv()
    obs, info = env.reset()
    done = False
    step = 0
    
    print("ゲーム開始")
    print(env.game)
    
    while not done:
        # 現在のプレイヤーの合法手を取得
        # env.game.board は生の盤面
        # env.current_player は手番プレイヤー
        
        valid_moves = env.game.get_valid_moves(env.current_player)
        valid_indices = np.argwhere(valid_moves.flatten())
        
        if len(valid_indices) == 0:
            print("打てる手がありません。Env側でパスまたは終了処理が行われるはずです。")
            break
            
        # ランダムに合法手を選択
        action = np.random.choice(valid_indices.flatten())
        
        print(f"ステップ {step}: プレイヤー {env.current_player} が {divmod(action, 8)} に置きました")
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        print(env.game)
        if reward != 0:
            print(f"報酬: {reward}")
            
        step += 1
        
    print("ゲーム終了")
    print(f"勝者: {env.game.get_winner()}")
    print(f"スコア: {env.game.get_scores()}")

if __name__ == "__main__":
    test_random_game()
