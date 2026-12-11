import numpy as np
from minecraft_env import MinecraftEnv


def action_name(action):
    names = []

    move = action[0]
    strafe = action[1]
    jump = action[2]
    sprint = action[3]
    look_x = action[4]
    look_y = action[5]
    interaction = action[6]

    # Movement
    if move == 1:
        names.append("FORWARD")
    elif move == 2:
        names.append("BACKWARD")

    if strafe == 1:
        names.append("STRAFE_LEFT")
    elif strafe == 2:
        names.append("STRAFE_RIGHT")

    # Modifiers
    if jump == 1:
        names.append("JUMP")

    if sprint == 1:
        names.append("SPRINT")

    # Camera
    if look_x == 1:
        names.append("LOOK_LEFT")
    elif look_x == 2:
        names.append("LOOK_RIGHT")

    if look_y == 1:
        names.append("LOOK_UP")
    elif look_y == 2:
        names.append("LOOK_DOWN")

    # Interaction
    if interaction == 1:
        names.append("DIG")
    elif interaction == 2:
        names.append("PLACE")
    elif interaction == 3:
        names.append("CRAFT")
    elif interaction == 4:
        names.append("RESERVED")

    if not names:
        return "NOOP"

    return " + ".join(names)


def run_step(env, step_id, action):
    print("=" * 60)
    print(f"STEP {step_id}")
    print(f"Action: {action}")
    print(f"Behavior: {action_name(action)}")
    print("=" * 60)

    obs, reward, terminated, truncated, info = env.step(
        np.array(action, dtype=np.int64)
    )

    print(f"Reward: {reward}")
    print(f"Terminated: {terminated}")
    print(f"Truncated: {truncated}")

    action_result = info.get("action_result", {})

    print("Action Result:")
    print(f"  success: {action_result.get('success')}")
    print(f"  interaction: {action_result.get('interaction')}")
    print(f"  distance: {action_result.get('distance')}")
    print(f"  action_name: {action_result.get('action_name')}")
    print(f"  action_count: {action_result.get('action_count')}")

    raw = info.get("raw_observation", {})

    if raw:
        print("State:")
        print(f"  position: {raw.get('position')}")
        print(f"  health: {raw.get('health')}")
        print(f"  food: {raw.get('food')}")
        print(f"  onGround: {raw.get('onGround')}")

        blocks = raw.get("blocks", {})

        print("  blocks:")

        for direction in ["front", "back", "left", "right"]:
            values = blocks.get(direction, [])

            if isinstance(values, list):
                short = [
                    f"{item.get('distance')}:{item.get('name')}"
                    for item in values
                    if isinstance(item, dict)
                ]
                print(f"    {direction}: {short}")
            else:
                print(f"    {direction}: {values}")

        print(f"    up: {blocks.get('up')}")
        print(f"    down: {blocks.get('down')}")

        inventory = raw.get("inventory", {})

        non_zero_inventory = {
            k: v for k, v in inventory.items()
            if isinstance(v, (int, float)) and v > 0
        }

        print(f"  inventory: {non_zero_inventory}")

    print(f"Observation shape: {obs.shape}")

    return obs, reward, terminated, truncated, info


def main():
    print("=" * 60)
    print("Minecraft Gymnasium Environment Test")
    print("=" * 60)

    env = MinecraftEnv()

    try:
        print("\n[RESET]")

        obs, info = env.reset()

        print(f"Observation shape: {obs.shape}")
        print(f"Observation dtype: {obs.dtype}")

        print("\nInitial position:")
        raw = info.get("raw_observation", {})

        if raw:
            print(f"  position: {raw.get('position')}")
            print(f"  health: {raw.get('health')}")
            print(f"  food: {raw.get('food')}")

        print("\nInitial observation:")
        print(obs)

        # ---------------------------------------------------------
        # Basic movement
        # ---------------------------------------------------------

        test_actions = [

            # 1
            [1, 0, 0, 0, 0, 0, 0],

            # 2
            [1, 0, 0, 0, 1, 0, 0],

            # 3
            [0, 0, 1, 0, 0, 0, 0],

            # 4
            [0, 0, 0, 1, 0, 0, 0],

            # 5
            [0, 0, 0, 0, 0, 1, 0],

            # 6
            [0, 0, 0, 0, 0, 0, 1],

            # 7
            [1, 0, 0, 0, 1, 1, 0],

            # 8
            [0, 1, 0, 0, 0, 0, 0],

            # 9
            [0, 2, 0, 0, 0, 0, 0],

            # 10
            [2, 0, 0, 0, 0, 0, 0],

            # 11
            [0, 0, 0, 0, 2, 0, 0],

            # 12
            [0, 0, 0, 0, 0, 2, 0],
        ]

        for i, action in enumerate(test_actions, start=1):

            _, _, terminated, truncated, _ = run_step(
                env,
                i,
                action
            )

            if terminated or truncated:
                print("\n[TEST] Episode ended early.")
                break

        # ---------------------------------------------------------
        # PLACE
        # ---------------------------------------------------------

        print("\n")
        print("=" * 60)
        print("PLACE TEST")
        print("=" * 60)

        place_action = [0, 0, 0, 0, 0, 0, 2]

        run_step(
            env,
            len(test_actions) + 1,
            place_action
        )

        # ---------------------------------------------------------
        # CRAFT
        # ---------------------------------------------------------

        print("\n")
        print("=" * 60)
        print("CRAFT TEST")
        print("=" * 60)

        craft_action = [0, 0, 0, 0, 0, 0, 3]

        run_step(
            env,
            len(test_actions) + 2,
            craft_action
        )

        print("\n")
        print("=" * 60)
        print("TEST FINISHED")
        print("=" * 60)

    finally:
        env.close()


if __name__ == "__main__":
    main()