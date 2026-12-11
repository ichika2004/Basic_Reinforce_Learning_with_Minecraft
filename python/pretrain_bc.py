import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from minecraft_env import MinecraftEnv

def pretrain_model():
    print("========================================")
    print(" 啟動行為複製 (Behavioral Cloning) 預訓練")
    print("========================================")

    data_path = "../models/expert_data.npz"
    model_save_path = "../models/minecraft_ppo_pretrained"

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到 {data_path}，請先執行 collect_data.py！")

    # 1. 載入教材
    data = np.load(data_path)
    states = torch.tensor(data["states"], dtype=torch.float32)
    actions = torch.tensor(data["actions"], dtype=torch.long)

    # 建立 DataLoader (批次訓練用)
    dataset = TensorDataset(states, actions)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # 2. 建立 PPO 模型與環境
    print("正在建立 PPO 模型...")
    # 注意：預訓練不需要連線到 Node.js，這裡只是為了拿到維度架構
    env = DummyVecEnv([lambda: MinecraftEnv()])
    model = PPO("MlpPolicy", env, verbose=0, device="auto")

    # 3. 設定 PyTorch 優化器與損失函數 (Loss)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    # 4. 開始瘋狂背書 (Supervised Learning)
    epochs = 15  # 訓練 15 輪
    model.policy.train()
    
    print(f"開始訓練神經網路，共 {epochs} 輪 (Epochs)...")
    for epoch in range(epochs):
        total_loss = 0.0
        
        for batch_states, batch_actions in dataloader:
            batch_states = batch_states.to(model.device)
            batch_actions = batch_actions.to(model.device)

            # 將狀態輸入神經網路，取得 12 個動作的預測機率 (Logits)
            features = model.policy.extract_features(batch_states)
            latent_pi, _ = model.policy.mlp_extractor(features)
            logits = model.policy.action_net(latent_pi)

            # 計算誤差 (AI 預測的動作 vs 專家腳本的動作)
            loss = loss_fn(logits, batch_actions)
            
            # 反向傳播更新權重
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1:02d}/{epochs} - 誤差 (Loss): {avg_loss:.4f}")

    # 5. 儲存成為滿級大老
    model.save(model_save_path)
    print(f"\n✅ 預訓練完成！已儲存至：{model_save_path}")

if __name__ == "__main__":
    pretrain_model()