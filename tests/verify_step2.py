import sys
import os
sys.path.append(os.getcwd())

import torch
import numpy as np
from src.model import OthelloNet

def test_model():
    print("モデルのテストを開始します...")
    
    # モデル初期化
    net = OthelloNet()
    batch_size = 4
    
    # ダミー入力 (Batch, 2, 8, 8)
    dummy_input = torch.randn(batch_size, 2, 8, 8)
    
    print(f"入力シェイプ: {dummy_input.shape}")
    
    # Forward Pass
    logits, value = net(dummy_input)
    
    print(f"Logits シェイプ: {logits.shape} (期待値: [{batch_size}, 64])")
    print(f"Value シェイプ: {value.shape} (期待値: [{batch_size}, 1])")
    
    assert logits.shape == (batch_size, 64)
    assert value.shape == (batch_size, 1)
    
    # get_action と Masking のテスト
    print("\nMasking テスト:")
    
    # 全てTrueのマスク（全アクションValid）
    full_mask = torch.ones(batch_size, 64, dtype=torch.bool)
    
    # 特定のアクションだけValidなマスク
    # Batch 0: index 0 のみ Valid
    limited_mask = torch.zeros(batch_size, 64, dtype=torch.bool)
    limited_mask[0, 0] = True
    limited_mask[0, 10] = True # 2箇所valid
    # 他のバッチは適当に
    limited_mask[1:] = True 
    
    action, log_prob, entropy, val = net.get_action(dummy_input, limited_mask)
    
    print(f"Action: {action}")
    print(f"LogProb: {log_prob}")
    print(f"Value: {val.flatten()}")
    
    # Batch 0 のアクションが 0 か 10 であることを確認
    assert action[0].item() in [0, 10], f"Batch 0 Action was {action[0].item()}, expected 0 or 10"
    
    # 無効なアクションの確率がほぼ0になっているか確認（Logitsが非常に小さいか）
    # 手動でLogitsを見てみる
    raw_logits, _ = net(dummy_input)
    masked_logits = torch.where(limited_mask, raw_logits, torch.tensor(-1e9))
    probs = torch.softmax(masked_logits, dim=1)
    
    print(f"Batch 0 Index 1 (Invalid) Probability: {probs[0, 1].item()}")
    
    assert probs[0, 1].item() < 1e-5, "Invalid move should have near-zero probability"
    
    print("\nすべてのテストを通過しました。")

if __name__ == "__main__":
    test_model()
