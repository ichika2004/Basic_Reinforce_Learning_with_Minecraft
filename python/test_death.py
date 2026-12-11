from minecraft_env import MinecraftEnv


def print_position(obs):
    return {
        "x": float(obs[0]),
        "y": float(obs[1]),
        "z": float(obs[2])
    }


def main():

    print("=" * 60)
    print("Minecraft RL - Death / Termination Test")
    print("=" * 60)

    env = MinecraftEnv()

    try:

        # ============================================================
        # 1. Reset
        # ============================================================
        print("\n[1] Reset environment")

        obs, info = env.reset()

        print("Reset successful.")
        print("Position:", print_position(obs))
        print("Health:", obs[6])
        print("Food:", obs[7])

        # ============================================================
        # 2. Initial observation
        # ============================================================
        print("\n[2] Initial observation")

        print("Observation shape:", obs.shape)
        print("Observation dtype:", obs.dtype)

        print("Position:", print_position(obs))
        print("Health:", obs[6])
        print("Food:", obs[7])
        print("Alive:", obs[10])

        # ============================================================
        # 3. Normal action
        # ============================================================
        print("\n[3] Normal action test")

        action = 0

        obs, reward, terminated, truncated, info = env.step(action)

        print("Action:", action)
        print("Position:", print_position(obs))
        print("Reward:", reward)
        print("Health:", obs[6])
        print("Food:", obs[7])
        print("Terminated:", terminated)
        print("Truncated:", truncated)

        # ============================================================
        # 4. Death test
        # ============================================================
        print("\n[4] Testing death")

        print("請在 Minecraft 裡讓 RL_Bot 死亡。")
        print("例如：")
        print("  - 讓 Bot 從高處掉落")
        print("  - 讓殭屍攻擊 Bot")
        print("  - 讓 Bot 掉進岩漿")
        print()
        print("不要使用 /kill。")
        print()

        input("準備好後按 Enter，開始監控 Bot...")

        # ============================================================
        # 5. Monitor death
        # ============================================================
        print("\n[5] Monitoring death...")

        max_steps = 300
        death_detected = False

        for step in range(max_steps):

            obs, reward, terminated, truncated, info = env.step(0)

            health = float(obs[6])
            food = float(obs[7])

            position = print_position(obs)

            print(
                f"step={step:03d} "
                f"pos=({position['x']:.2f}, "
                f"{position['y']:.2f}, "
                f"{position['z']:.2f}) "
                f"health={health:.1f} "
                f"food={food:.1f} "
                f"reward={reward:+.4f} "
                f"terminated={terminated} "
                f"truncated={truncated}"
            )

            # --------------------------------------------------------
            # Death detected
            # --------------------------------------------------------
            if terminated:

                print()
                print("=" * 60)
                print("DEATH DETECTED")
                print("=" * 60)

                print("Step:", step)
                print("Position:", position)
                print("Health:", health)
                print("Food:", food)
                print("Terminated:", terminated)
                print("Truncated:", truncated)

                death_detected = True
                break

            # --------------------------------------------------------
            # Episode truncated
            # --------------------------------------------------------
            if truncated:

                print()
                print("=" * 60)
                print("EPISODE TRUNCATED")
                print("=" * 60)

                print("Step:", step)
                print("Position:", position)
                print("Health:", health)
                print("Food:", food)

                break

        # ============================================================
        # 6. Check result
        # ============================================================
        if not death_detected:

            print()
            print("=" * 60)
            print("WARNING")
            print("=" * 60)
            print("在指定步數內沒有偵測到死亡。")
            print("請確認 Bot 是否真的死亡。")

        # ============================================================
        # 7. Reset after episode end
        # ============================================================
        print()
        print("=" * 60)
        print("Testing reset after episode end")
        print("=" * 60)

        obs, info = env.reset()

        position = print_position(obs)

        print()
        print("Reset successful!")
        print("Position:", position)
        print("Health:", obs[6])
        print("Food:", obs[7])
        print("Observation shape:", obs.shape)
        print("Observation dtype:", obs.dtype)

        # ============================================================
        # 8. Verify reset
        # ============================================================
        print()
        print("Reset verification:")

        if (
            abs(obs[0] - (-136.5)) < 1.0
            and abs(obs[1] - 64.0) < 1.0
            and abs(obs[2] - (-107.5)) < 1.0
        ):
            print("  [OK] Position reset correctly")
        else:
            print("  [WARNING] Position is different from expected spawn")

        if obs[6] >= 19.0:
            print("  [OK] Health reset correctly")
        else:
            print("  [WARNING] Health did not reset to 20")

        if obs[7] >= 19.0:
            print("  [OK] Food reset correctly")
        else:
            print("  [WARNING] Food did not reset to 20")

        print()
        print("=" * 60)
        print("Death / Reset test completed.")
        print("=" * 60)

    except KeyboardInterrupt:

        print("\nTest interrupted by user.")

    except Exception as e:

        print()
        print("=" * 60)
        print("TEST FAILED")
        print("=" * 60)

        print(type(e).__name__)
        print(e)

        raise

    finally:

        env.close()


if __name__ == "__main__":
    main()