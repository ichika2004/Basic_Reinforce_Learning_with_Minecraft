# python/train_ppo.py

import os
import time

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from affordance_monitor import AffordanceMonitor
from minecraft_env import MinecraftEnv


# ============================================================
# Paths & Settings
# ============================================================

MODEL_DIR = "../models"
LOG_DIR = "../logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ============================================================
# Training Settings
# ============================================================

TOTAL_TIMESTEPS = 100000

# 每 5000 個 environment steps 存一次
SAVE_FREQ = 5000


# ============================================================
# Current Action Space
# ============================================================

# MultiDiscrete:
#
# [move, strafe, jump, sprint, look_x, look_y, interaction]
#
# move:
#   0 = NONE
#   1 = FORWARD
#   2 = BACKWARD
#
# strafe:
#   0 = NONE
#   1 = LEFT
#   2 = RIGHT
#
# jump:
#   0 = NO
#   1 = YES
#
# sprint:
#   0 = NO
#   1 = YES
#
# look_x:
#   0 = NONE
#   1 = LOOK_LEFT
#   2 = LOOK_RIGHT
#
# look_y:
#   0 = NONE
#   1 = LOOK_UP
#   2 = LOOK_DOWN
#
# interaction:
#   0 = NONE
#   1 = DIG
#   2 = PLACE
#   3 = CRAFT
#   4 = RESERVED


ACTION_SPACE_SHAPE = [3, 3, 2, 2, 3, 3, 5]


# ============================================================
# Action Description
# ============================================================

def describe_action(action):
    """
    將目前 MultiDiscrete(7) action
    轉成人類看得懂的文字。
    """

    action = np.asarray(action).flatten()

    if len(action) != 7:
        return f"INVALID_ACTION({action})"

    move = int(action[0])
    strafe = int(action[1])
    jump = int(action[2])
    sprint = int(action[3])
    look_x = int(action[4])
    look_y = int(action[5])
    interaction = int(action[6])

    actions = []

    # --------------------------------------------------------
    # Movement
    # --------------------------------------------------------

    if move == 1:
        actions.append("FORWARD")
    elif move == 2:
        actions.append("BACKWARD")

    if strafe == 1:
        actions.append("STRAFE_LEFT")
    elif strafe == 2:
        actions.append("STRAFE_RIGHT")

    # --------------------------------------------------------
    # Jump / Sprint
    # --------------------------------------------------------

    if jump == 1:
        actions.append("JUMP")

    if sprint == 1:
        actions.append("SPRINT")

    # --------------------------------------------------------
    # Camera
    # --------------------------------------------------------

    if look_x == 1:
        actions.append("LOOK_LEFT")
    elif look_x == 2:
        actions.append("LOOK_RIGHT")

    if look_y == 1:
        actions.append("LOOK_UP")
    elif look_y == 2:
        actions.append("LOOK_DOWN")

    # --------------------------------------------------------
    # Interaction
    # --------------------------------------------------------

    if interaction == 1:
        actions.append("DIG")
    elif interaction == 2:
        actions.append("PLACE")
    elif interaction == 3:
        actions.append("CRAFT")
    elif interaction == 4:
        actions.append("RESERVED")

    if not actions:
        return "NO_OP"

    return " + ".join(actions)


# ============================================================
# Custom Logging Callback
# ============================================================

class LoggingCallback(BaseCallback):

    def __init__(self, print_freq=1000, verbose=1):
        super().__init__(verbose)
        self.print_freq = print_freq
        self.monitor = AffordanceMonitor()

    def _on_step(self):

        # 取得真正的 MinecraftEnv
        env = self.training_env.envs[0].unwrapped

        try:
            state = env.get_monitor_state()

            action = self.locals["actions"][0]

            reward = float(self.locals["rewards"][0])

            self.monitor.update(
                frame=state["frame"],
                nearby_blocks=state["nearby_blocks"],
                action=str(action.tolist()),
                reward=reward
            )

            # 即時顯示
            if not self.monitor.render():
                return False

        except Exception as e:
            print("[MONITOR]", e)

        if self.n_calls % self.print_freq == 0:

            print(
                f"[TRAIN] {self.num_timesteps}/{TOTAL_TIMESTEPS}"
            )

        return True

    def _on_training_end(self):
        self.monitor.close()

# ============================================================
# Environment Factory
# ============================================================

def make_env():

    def _init():

        print(
            "[ENV] Creating MinecraftEnv..."
        )

        # 使用目前 minecraft_env.py 的實際 constructor
        env = MinecraftEnv()

        env = Monitor(env)

        return env

    return _init
# ============================================================
# Create PPO Model
# ============================================================

def create_model(vec_env):

    print()
    print("========================================")
    print(" Creating NEW PPO model")
    print("========================================")

    print(
        f"[TRAIN] Observation space: "
        f"{vec_env.observation_space}"
    )

    print(
        f"[TRAIN] Action space: "
        f"{vec_env.action_space}"
    )

    # --------------------------------------------------------
    # Check Action Space
    # --------------------------------------------------------

    print()
    print("[TRAIN] Current primitive action space:")

    print(
        "  MultiDiscrete("
        f"{ACTION_SPACE_SHAPE}"
        ")"
    )

    print()

    print("[TRAIN] Action dimensions:")

    print("  [0] move        : 0 NONE / 1 FORWARD / 2 BACKWARD")
    print("  [1] strafe      : 0 NONE / 1 LEFT / 2 RIGHT")
    print("  [2] jump        : 0 NO / 1 YES")
    print("  [3] sprint      : 0 NO / 1 YES")
    print("  [4] look_x      : 0 NONE / 1 LEFT / 2 RIGHT")
    print("  [5] look_y      : 0 NONE / 1 UP / 2 DOWN")
    print("  [6] interaction : 0 NONE / 1 DIG / 2 PLACE / 3 CRAFT / 4 RESERVED")

    print()

    # --------------------------------------------------------
    # Verify actual environment action space
    # --------------------------------------------------------

    expected_nvec = np.array(
        ACTION_SPACE_SHAPE,
        dtype=np.int64,
    )

    actual_nvec = np.asarray(
        vec_env.action_space.nvec,
        dtype=np.int64,
    )

    if not np.array_equal(
        actual_nvec,
        expected_nvec,
    ):

        raise RuntimeError(
            "\n[TRAIN] Action space mismatch!\n"
            f"Expected: MultiDiscrete({expected_nvec.tolist()})\n"
            f"Actual:   {vec_env.action_space}\n"
            "\n"
            "請確認 minecraft_env.py 使用的是：\n"
            "MultiDiscrete([3,3,2,2,3,3,5])"
        )

    print(
        "[TRAIN] ✓ Action space verified."
    )

    # --------------------------------------------------------
    # PPO
    # --------------------------------------------------------

    model = PPO(

        policy="MlpPolicy",

        env=vec_env,

        learning_rate=3e-4,

        n_steps=256,

        batch_size=64,

        n_epochs=10,

        gamma=0.99,

        gae_lambda=0.95,

        clip_range=0.2,

        ent_coef=0.02,

        vf_coef=0.5,

        max_grad_norm=0.5,

        verbose=1,

        tensorboard_log=LOG_DIR,

        device="auto",
    )

    return model


# ============================================================
# Main
# ============================================================

def main():

    print("========================================")
    print(" Minecraft PPO Training")
    print(" Current Primitive Action Version")
    print("========================================")

    print()
    print("Action Space:")
    print(
        "  MultiDiscrete([3, 3, 2, 2, 3, 3, 5])"
    )

    print()

    print("Actions:")

    print(
        "  [0] move        = NONE / FORWARD / BACKWARD"
    )

    print(
        "  [1] strafe      = NONE / LEFT / RIGHT"
    )

    print(
        "  [2] jump        = NO / YES"
    )

    print(
        "  [3] sprint      = NO / YES"
    )

    print(
        "  [4] look_x      = NONE / LEFT / RIGHT"
    )

    print(
        "  [5] look_y      = NONE / UP / DOWN"
    )

    print(
        "  [6] interaction = NONE / DIG / PLACE / CRAFT / RESERVED"
    )

    print()

    # ========================================================
    # Create Environment
    # ========================================================

    print(
        "[TRAIN] 建立 Minecraft Environment..."
    )

    vec_env = DummyVecEnv(
        [
            make_env()
        ]
    )

    print()

    print(
        f"[TRAIN] Observation space: "
        f"{vec_env.observation_space}"
    )

    print(
        f"[TRAIN] Action space: "
        f"{vec_env.action_space}"
    )

    # ========================================================
    # Verify environment
    # ========================================================

    expected_action_space = np.array(
        ACTION_SPACE_SHAPE,
        dtype=np.int64,
    )

    actual_action_space = np.asarray(
        vec_env.action_space.nvec,
        dtype=np.int64,
    )

    if not np.array_equal(
        actual_action_space,
        expected_action_space,
    ):

        vec_env.close()

        raise RuntimeError(
            "\n"
            "========================================\n"
            " ACTION SPACE ERROR\n"
            "========================================\n"
            f"Expected: MultiDiscrete({expected_action_space.tolist()})\n"
            f"Actual:   {vec_env.action_space}\n"
            "\n"
            "請確認 minecraft_env.py：\n"
            "gym.spaces.MultiDiscrete(\n"
            "    np.array([3,3,2,2,3,3,5], dtype=np.int64)\n"
            ")\n"
        )

    print(
        "[TRAIN] ✓ Environment action space verified."
    )

    # ========================================================
    # Create NEW PPO model
    # ========================================================

    # --------------------------------------------------------
    # 不載入舊模型。
    #
    # 舊模型很可能使用：
    #   MultiBinary(7)
    #
    # 現在環境是：
    #   MultiDiscrete([3,3,2,2,3,3,5])
    #
    # 因此直接建立新的 PPO。
    # --------------------------------------------------------

    model = create_model(vec_env)

    print()
    print("========================================")
    print(" PPO model created successfully")
    print("========================================")

    # ========================================================
    # Callbacks
    # ========================================================

    checkpoint_callback = CheckpointCallback(

        save_freq=SAVE_FREQ,

        save_path=MODEL_DIR,

        name_prefix="minecraft_ppo",

        verbose=1,
    )

    logging_callback = LoggingCallback(

        print_freq=1000,

        verbose=1,
    )

    callbacks = CallbackList(
        [
            checkpoint_callback,
            logging_callback,
        ]
    )

    # ========================================================
    # Training
    # ========================================================

    try:

        while model.num_timesteps < TOTAL_TIMESTEPS:

            remaining_steps = (
                TOTAL_TIMESTEPS
                - model.num_timesteps
            )

            print()
            print("========================================")

            print(
                "[TRAIN] 開始訓練"
            )

            print(
                f"[TRAIN] Current steps: "
                f"{model.num_timesteps}"
            )

            print(
                f"[TRAIN] Remaining steps: "
                f"{remaining_steps}"
            )

            print("========================================")

            try:

                model.learn(

                    total_timesteps=remaining_steps,

                    callback=callbacks,

                    reset_num_timesteps=False,

                    tb_log_name="PPO_primitive",
                )

            # =================================================
            # Minecraft / WebSocket connection error
            # =================================================

            except (
                ConnectionError,
                TimeoutError,
            ) as error:

                print()
                print(
                    "[TRAIN] ⚠️ Minecraft "
                    "連線中斷！"
                )

                print(
                    f"[TRAIN] Error: {error}"
                )

                # ---------------------------------------------
                # Emergency save
                # ---------------------------------------------

                emergency_path = os.path.join(

                    MODEL_DIR,

                    (
                        "minecraft_ppo_recovery_"
                        f"{model.num_timesteps}"
                    ),
                )

                try:

                    model.save(
                        emergency_path
                    )

                    print(
                        "[TRAIN] 已儲存緊急模型:"
                    )

                    print(
                        f"  {emergency_path}"
                    )

                except Exception as save_error:

                    print(
                        "[TRAIN] 緊急模型儲存失敗:"
                    )

                    print(
                        save_error
                    )

                # ---------------------------------------------
                # Close environment
                # ---------------------------------------------

                print(
                    "[TRAIN] 關閉舊環境..."
                )

                try:

                    vec_env.close()

                except Exception:
                    pass

                time.sleep(3)

                # ---------------------------------------------
                # Recreate environment
                # ---------------------------------------------

                print(
                    "[TRAIN] 重新建立 Minecraft Environment..."
                )

                vec_env = DummyVecEnv(
                    [
                        make_env()
                    ]
                )

                # ---------------------------------------------
                # Verify new environment
                # ---------------------------------------------

                actual_action_space = np.asarray(
                    vec_env.action_space.nvec,
                    dtype=np.int64,
                )

                if not np.array_equal(
                    actual_action_space,
                    np.array(
                        ACTION_SPACE_SHAPE,
                        dtype=np.int64,
                    ),
                ):

                    raise RuntimeError(
                        "Reconnected environment "
                        "action space mismatch: "
                        f"{vec_env.action_space}"
                    )

                model.set_env(
                    vec_env
                )

                print(
                    "[TRAIN] 🔄 Environment "
                    "reconnected."
                )

                continue

            # =================================================
            # Unknown training error
            # =================================================

            except Exception as error:

                print()
                print(
                    "[TRAIN] ❌ 發生未知錯誤:"
                )

                print(
                    repr(error)
                )

                error_path = os.path.join(

                    MODEL_DIR,

                    (
                        "minecraft_ppo_error_"
                        f"{model.num_timesteps}"
                    ),
                )

                try:

                    model.save(
                        error_path
                    )

                    print(
                        "[TRAIN] 已儲存錯誤狀態模型:"
                    )

                    print(
                        f"  {error_path}"
                    )

                except Exception as save_error:

                    print(
                        "[TRAIN] 錯誤模型儲存失敗:"
                    )

                    print(
                        save_error
                    )

                break

    # ========================================================
    # Keyboard Interrupt
    # ========================================================

    except KeyboardInterrupt:

        print()
        print(
            "[TRAIN] 🛑 使用者手動中斷訓練"
        )

        interrupt_path = os.path.join(

            MODEL_DIR,

            "minecraft_ppo_interrupted",
        )

        try:

            model.save(
                interrupt_path
            )

            print(
                "[TRAIN] 已儲存中斷模型:"
            )

            print(
                f"  {interrupt_path}"
            )

        except Exception as error:

            print(
                "[TRAIN] 中斷模型儲存失敗:"
            )

            print(
                error
            )

    # ========================================================
    # Finally
    # ========================================================

    finally:

        final_path = os.path.join(

            MODEL_DIR,

            "minecraft_ppo_final",
        )

        try:

            model.save(
                final_path
            )

            print()
            print(
                "[TRAIN] 🎉 最終模型已儲存:"
            )

            print(
                f"  {final_path}"
            )

        except Exception as error:

            print(
                "[TRAIN] 無法儲存最終模型:"
            )

            print(
                error
            )

        # ----------------------------------------------------
        # Close environment
        # ----------------------------------------------------

        try:

            vec_env.close()

        except Exception:
            pass

        print()
        print(
            "[TRAIN] Environment 已安全關閉。"
        )

        print(
            "[TRAIN] 訓練腳本結束。"
        )


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":

    main()

