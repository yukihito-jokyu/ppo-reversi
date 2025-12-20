import sys
import os
sys.path.append(os.getcwd())

import torch
import numpy as np
from src.model import OthelloNet
from src.ppo import PPOAgent, RolloutBuffer

def test_ppo():
    print("PPOアルゴリズムのテストを開始します...")
    
    device = "cpu"
    model = OthelloNet()
    agent = PPOAgent(model, device=device)
    buffer = RolloutBuffer()
    
    # ダミーデータの生成 (タイムステップ数: 10)
    steps = 10
    
    print(f"ダミーデータを {steps} ステップ生成中...")
    
    for _ in range(steps):
        obs = np.random.randn(2, 8, 8).astype(np.float32)
        action = np.random.randint(0, 64)
        log_prob = -1.0 # ダミー
        reward = 0.0
        done = False
        value = 0.5 # ダミー
        mask = np.ones((64,), dtype=bool) # 全アクション有効
        
        buffer.add(obs, action, log_prob, reward, done, value, mask)
        
    # GAE計算
    last_value = 0.0
    buffer.compute_gae(last_value)
    
    print("GAE計算完了。")
    print(f"Advantages: {buffer.advantages[:5]}...")
    print(f"Returns: {buffer.returns[:5]}...")
    
    # 更新ステップのテスト
    print("モデル更新を開始します...")
    
    logs = agent.update(buffer, batch_size=4, epochs=2)
    
    print("更新完了。ログ:")
    for k, v in logs.items():
        print(f"  {k}: {v:.4f}")
        
    # 値の健全性チェック
    assert not np.isnan(logs['loss']), "Loss NaN Check"
    
    print("\nすべてのテストを通過しました。")

if __name__ == "__main__":
    test_ppo()
