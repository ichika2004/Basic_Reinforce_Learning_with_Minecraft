import os
import time

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from affordance_monitor import AffordanceMonitor
from minecraft_env_vision import VisionMinecraftEnv


MODEL_DIR = "../models"
LOG_DIR = "../logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

TOTAL_TIMESTEPS = 100000
SAVE_FREQ = 5000
ACTION_SPACE_SHAPE = [3, 3, 2, 2, 3, 3, 5]


class LoggingCallback(BaseCallback):
    def __init__(self, print_freq=1000, monitor_freq=10, verbose=1):
        super().__init__(verbose)
        self.print_freq = print_freq
        self.monitor_freq = monitor_freq
        self.monitor = AffordanceMonitor()

    def _on_step(self):
        env = self.training_env.envs[0].unwrapped

        try:
            # Per-step rewards must be recorded every step, even if HUD renders less often.
            state = env.get_monitor_state()
            action = self.locals["actions"][0]
            reward = float(self.locals["rewards"][0])
            self.monitor.update(
                frame=state["frame"],
                nearby_blocks=state["nearby_blocks"],
                raw_observation=state["observation"],
                action=str(np.asarray(action).tolist()),
                reward=reward,
            )
            if self.n_calls % self.monitor_freq == 0:
                if not self.monitor.render():
                    return False
        except Exception as e:
            print("[MONITOR]", e)

        if self.n_calls % self.print_freq == 0:
            print(f"[TRAIN] {self.num_timesteps}/{TOTAL_TIMESTEPS}")

        return True

    def _on_training_end(self):
        self.monitor.close()



def make_env():
    def _init():
        print("[ENV] Creating VisionMinecraftEnv...")
        env = VisionMinecraftEnv(
            image_size=(84, 84),
            frame_stack=4,
            include_state=True,
        )
        env = Monitor(env)
        return env

    return _init



def create_model(vec_env):
    print("========================================")
    print(" Creating NEW Vision PPO model")
    print("========================================")
    print(f"[TRAIN] Observation space: {vec_env.observation_space}")
    print(f"[TRAIN] Action space: {vec_env.action_space}")

    expected_nvec = np.array(ACTION_SPACE_SHAPE, dtype=np.int64)
    actual_nvec = np.asarray(vec_env.action_space.nvec, dtype=np.int64)

    if not np.array_equal(actual_nvec, expected_nvec):
        raise RuntimeError(
            "Action space mismatch!\n"
            f"Expected: MultiDiscrete({expected_nvec.tolist()})\n"
            f"Actual:   {vec_env.action_space}"
        )

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 128], vf=[256, 128]),
    )

    model = PPO(
        policy="MultiInputPolicy",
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
        policy_kwargs=policy_kwargs,
    )

    return model



def main():
    print("========================================")
    print(" Minecraft PPO Training (Vision)")
    print("========================================")

    vec_env = DummyVecEnv([make_env()])

    expected_action_space = np.array(ACTION_SPACE_SHAPE, dtype=np.int64)
    actual_action_space = np.asarray(vec_env.action_space.nvec, dtype=np.int64)

    if not np.array_equal(actual_action_space, expected_action_space):
        vec_env.close()
        raise RuntimeError(
            "ACTION SPACE ERROR\n"
            f"Expected: MultiDiscrete({expected_action_space.tolist()})\n"
            f"Actual:   {vec_env.action_space}"
        )

    model = create_model(vec_env)

    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ,
        save_path=MODEL_DIR,
        name_prefix="minecraft_ppo_vision",
        verbose=1,
    )

    logging_callback = LoggingCallback(
        print_freq=1000,
        monitor_freq=10,
        verbose=1,
    )

    callbacks = CallbackList([
        checkpoint_callback,
        logging_callback,
    ])

    try:
        while model.num_timesteps < TOTAL_TIMESTEPS:
            remaining_steps = TOTAL_TIMESTEPS - model.num_timesteps
            print("========================================")
            print("[TRAIN] 開始視覺 PPO 訓練")
            print(f"[TRAIN] Current steps: {model.num_timesteps}")
            print(f"[TRAIN] Remaining steps: {remaining_steps}")
            print("========================================")

            try:
                model.learn(
                    total_timesteps=remaining_steps,
                    callback=callbacks,
                    reset_num_timesteps=False,
                    tb_log_name="PPO_vision",
                )
            except (ConnectionError, TimeoutError) as error:
                print(f"[TRAIN] Minecraft 連線中斷: {error}")
                emergency_path = os.path.join(
                    MODEL_DIR,
                    f"minecraft_ppo_vision_recovery_{model.num_timesteps}",
                )
                try:
                    model.save(emergency_path)
                except Exception:
                    pass

                try:
                    vec_env.close()
                except Exception:
                    pass

                time.sleep(3)
                vec_env = DummyVecEnv([make_env()])
                model.set_env(vec_env)
                continue

            except Exception as error:
                print("[TRAIN] 未知錯誤:", repr(error))
                error_path = os.path.join(
                    MODEL_DIR,
                    f"minecraft_ppo_vision_error_{model.num_timesteps}",
                )
                try:
                    model.save(error_path)
                except Exception:
                    pass
                break

    except KeyboardInterrupt:
        interrupt_path = os.path.join(MODEL_DIR, "minecraft_ppo_vision_interrupted")
        try:
            model.save(interrupt_path)
        except Exception:
            pass

    finally:
        final_path = os.path.join(MODEL_DIR, "minecraft_ppo_vision_final")
        try:
            model.save(final_path)
        except Exception as error:
            print("[TRAIN] 無法儲存最終模型:", error)

        try:
            vec_env.close()
        except Exception:
            pass

        print("[TRAIN] Vision training script finished.")


if __name__ == "__main__":
    main()
