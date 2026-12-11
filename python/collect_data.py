import time
import random
import numpy as np
from minecraft_env import MinecraftEnv

def collect_expert_data(num_steps=2000):
    print("========================================")
    print(" 啟動外掛腳本：開始收集專家資料 (Debug 模式)")
    print("========================================")
    
    env = MinecraftEnv(ws_url="ws://localhost:8765", max_steps=5000)
    
    try:
        obs, info = env.reset()
    except Exception as e:
        print(f"❌ 無法連線到環境，錯誤訊息: {e}")
        return
    
    expert_states = []
    expert_actions = []
    success_crafts = 0
    
    for step in range(num_steps):
        raw_obs = info.get("raw_observation", {})
        inventory = raw_obs.get("inventory", {})
        nearby = raw_obs.get("blocks", {})
        
        # 計算庫存
        logs_count = inventory.get("oak_log", 0) + inventory.get("birch_log", 0) + inventory.get("spruce_log", 0)
        planks_count = inventory.get("oak_planks", 0) + inventory.get("birch_planks", 0) + inventory.get("spruce_planks", 0)
        sticks_count = inventory.get("stick", 0)
        
        front_block = nearby.get("front", "unknown")
        
        # ==================================================
        # 專家規則大腦
        # ==================================================
        action = 0
        
        if logs_count > 0 and planks_count < 8:
            action = 10  # CRAFT_PLANKS
            success_crafts += 1
            
        elif planks_count > 0 and sticks_count < 4:
            action = 11  # CRAFT_STICKS
            success_crafts += 1
            
        elif front_block in ["oak_log", "birch_log", "spruce_log"]:
            action = 8   # DIG_FRONT
            
        elif front_block not in ["air", "cave_air", "void_air", "water", "tallgrass", "unknown"]:
            action = random.choice([3, 4, 6])  # 隨機閃避
            
        else:
            action = 1   # FORWARD
            
        # ==================================================
        # 🌟 超級除錯訊息 (Debug Print)
        # ==================================================
        print(f"步數 [{step:03d}] | 眼前: {front_block:10s} | 背包 [原木:{logs_count:2.0f} 木板:{planks_count:2.0f} 木棒:{sticks_count:2.0f}] | 決策動作: {action}")
        
        # 記錄狀態
        expert_states.append(obs)
        expert_actions.append(action)
        
        # 執行動作
        try:
            obs, reward, terminated, truncated, info = env.step(action)
        except Exception:
            obs, info = env.reset()
            continue
        
        if terminated or truncated:
            try:
                obs, info = env.reset()
            except Exception:
                pass
            
    # 儲存
    save_path = "../models/expert_data.npz"
    np.savez(save_path, states=np.array(expert_states), actions=np.array(expert_actions))
    print(f"\n✅ 收集完成！共儲存 {len(expert_states)} 筆，觸發合成: {success_crafts} 次")
    env.close()

if __name__ == "__main__":
    collect_expert_data()