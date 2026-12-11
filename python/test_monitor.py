import time
import cv2

from minecraft_env import MinecraftEnv
from affordance_monitor import AffordanceMonitor


def main():
    print("=" * 60)
    print("Minecraft RL - Affordance Monitor Test")
    print("=" * 60)

    env = MinecraftEnv(
        ws_url="ws://localhost:8765"
    )

    monitor = AffordanceMonitor(
        width=320,
        height=240
    )

    try:
        print("[TEST] Resetting environment...")

        obs, info = env.reset()

        print("[TEST] Environment reset successful")
        print("[TEST] Observation shape:", obs.shape)

        print("[TEST] Starting monitor...")
        print("[TEST] Press Q to quit.")

        while True:

            # ==================================================
            # Minecraft 畫面
            # ==================================================

            frame = env.get_frame()

            if frame is None:
                print("[WARN] No frame received")
                time.sleep(0.5)
                continue

            # ==================================================
            # Minecraft State
            # ==================================================

            raw = env.get_raw_observation()

            if raw is None:
                print("[WARN] No observation received")
                time.sleep(0.5)
                continue

            # ==================================================
            # Nearby Blocks
            #
            # Node.js 使用 "blocks"
            # Python 同時相容 "nearby_blocks"
            # ==================================================

            nearby_blocks = raw.get(
                "nearby_blocks",
                raw.get("blocks", {})
            )

            # ==================================================
            # Debug
            # ==================================================

            print(
                "[BLOCKS]",
                nearby_blocks
            )

            # ==================================================
            # Affordance Monitor
            # ==================================================

            monitor.update(
                frame=frame,
                nearby_blocks=nearby_blocks,
                action="NONE",
                reward=0.0
            )

            # ==================================================
            # Render
            # ==================================================

            if not monitor.render():
                print("[TEST] Monitor closed.")
                break

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n[TEST] Interrupted.")

    except Exception as e:
        print(
            "[ERROR]",
            type(e).__name__,
            e
        )

    finally:
        monitor.close()
        env.close()

        print("[TEST] Done.")


if __name__ == "__main__":
    main()