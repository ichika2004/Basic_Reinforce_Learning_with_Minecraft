#python/minecraft_env.py
import base64
import json
import time

import cv2
import gymnasium as gym
import numpy as np
import websocket


class MinecraftEnv(gym.Env):

    metadata = {
        "render_modes": []
    }

    # ========================================================
    # BLOCKS
    # ========================================================

    BLOCK_TYPES = [
        "air",
        "dirt",
        "stone",
        "cobblestone",
        "oak_log",
        "birch_log",
        "spruce_log",
        "oak_planks",
        "birch_planks",
        "spruce_planks",
        "unknown"
    ]

    NEARBY_KEYS = [
        "front",
        "back",
        "left",
        "right",
        "up",
        "down"
    ]

    INVENTORY_KEYS = [
        "dirt",
        "cobblestone",
        "stone",
        "oak_log",
        "birch_log",
        "spruce_log",
        "oak_planks",
        "birch_planks",
        "spruce_planks",
        "stick",
        "bread",
        "apple"
    ]

    # ========================================================
    # REWARD
    # ========================================================

    TECH_TREE_REWARDS = {
        "dirt": 0.0,
        "stone": 0.5,
        "cobblestone": 1.0,

        "oak_log": 2.0,
        "birch_log": 2.0,
        "spruce_log": 2.0,

        "oak_planks": 1.5,
        "birch_planks": 1.5,
        "spruce_planks": 1.5,

        "stick": 2.5,

        "bread": 1.0,
        "apple": 1.0
    }

    # ========================================================
    # INIT
    # ========================================================

    def __init__(
        self,
        ws_url="ws://localhost:8765",
        max_episode_steps=5000,
        timeout=10.0
    ):
        super().__init__()

        self.ws_url = ws_url
        self.max_episode_steps = max_episode_steps
        self.timeout = timeout

        self.ws = None

        self.current_step = 0

        self.last_observation = None
        self.last_raw_observation = None

        self.last_inventory = {}

        self.last_action_result = None

        self.last_action = None

        # ----------------------------------------------------
        # 7D MultiDiscrete action
        #
        # [0] move
        #     0 none
        #     1 forward
        #     2 backward
        #
        # [1] strafe
        #     0 none
        #     1 left
        #     2 right
        #
        # [2] jump
        #     0 / 1
        #
        # [3] sprint
        #     0 / 1
        #
        # [4] look_x
        #     0 none
        #     1 left
        #     2 right
        #
        # [5] look_y
        #     0 none
        #     1 up
        #     2 down
        #
        # [6] interaction
        #     0 none
        #     1 dig
        #     2 place
        #     3 craft
        #     4 reserved
        # ----------------------------------------------------

        self.action_space = gym.spaces.MultiDiscrete(
            np.array(
                [3, 3, 2, 2, 3, 3, 5],
                dtype=np.int64
            )
        )

        # ----------------------------------------------------
        # Observation
        #
        # position       3
        # velocity       3
        # health         1
        # food           1
        # yaw sin/cos    2
        # pitch          1
        # isAlive        1
        # onGround       1
        #
        # nearby         6 * 11 = 66
        #
        # inventory      12
        #
        # total = 91
        # ----------------------------------------------------

        self.OBSERVATION_SIZE = (
            3 +
            3 +
            1 +
            1 +
            2 +
            1 +
            1 +
            1 +
            (
                len(self.NEARBY_KEYS) *
                len(self.BLOCK_TYPES)
            ) +
            len(self.INVENTORY_KEYS)
        )

        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.OBSERVATION_SIZE,),
            dtype=np.float32
        )

        print(
            "========================================"
        )
        print("[ENV] MinecraftEnv")
        print(
            f"[ENV] Observation size: "
            f"{self.OBSERVATION_SIZE}"
        )
        print(
            f"[ENV] Action space: "
            f"{self.action_space}"
        )
        print(
            "========================================"
        )

        self._connect()

    # ========================================================
    # WEBSOCKET
    # ========================================================

    def _connect(self):

        if self.ws is not None:

            try:
                self.ws.close()
            except Exception:
                pass

        print(
            f"[ENV] Connecting to {self.ws_url}"
        )

        self.ws = websocket.create_connection(
            self.ws_url,
            timeout=self.timeout
        )

        print(
            "[ENV] WebSocket connected."
        )

        try:
            self.ws.settimeout(
                self.timeout
            )
        except Exception:
            pass

        # ----------------------------------------------------
        # Consume initial connected message
        # ----------------------------------------------------

        try:

            message = self._recv()

            print(
                "[ENV] Initial message:",
                message.get("type", "unknown")
            )

        except Exception as e:

            print(
                "[ENV] No initial message:",
                e
            )

    # ========================================================
    # SEND
    # ========================================================

    def _send(self, message):

        if self.ws is None:
            self._connect()

        try:

            self.ws.send(
                json.dumps(message)
            )

        except Exception as e:

            print(
                "[ENV] Send failed:",
                type(e).__name__,
                e
            )

            print(
                "[ENV] Reconnecting..."
            )

            self._connect()

            self.ws.send(
                json.dumps(message)
            )

    # ========================================================
    # RECEIVE
    # ========================================================

    def _recv(self):

        if self.ws is None:

            raise RuntimeError(
                "WebSocket is not connected."
            )

        raw = self.ws.recv()

        if isinstance(raw, bytes):

            raw = raw.decode(
                "utf-8"
            )

        return json.loads(raw)

    # ========================================================
    # WAIT MESSAGE
    # ========================================================

    def _wait_for_message_type(
        self,
        message_type,
        timeout=None
    ):

        timeout = (
            timeout
            if timeout is not None
            else self.timeout
        )

        old_timeout = None

        try:
            old_timeout = self.ws.gettimeout()
            self.ws.settimeout(timeout)
        except Exception:
            pass

        received = []

        start = time.time()

        try:

            while time.time() - start < timeout:

                try:
                    message = self._recv()

                except websocket.WebSocketTimeoutException:
                    break

                msg_type = message.get("type")

                received.append(msg_type)

                if msg_type == message_type:
                    return message

                if msg_type == "observation":

                    raw = message.get("observation")

                    if raw is not None:
                        self.last_raw_observation = raw

                    continue

                if msg_type in (
                    "pong",
                    "connected",
                    "bot_ready",
                    "frame",
                    "death"
                ):
                    continue

        finally:

            if old_timeout is not None:
                try:
                    self.ws.settimeout(old_timeout)
                except Exception:
                    pass

        print("\n----------------------------------------")
        print("[ENV] WEBSOCKET TIMEOUT")
        print(f"[ENV] Waiting for: {message_type}")
        print(f"[ENV] Received: {received}")
        print("----------------------------------------\n")

        return None

        timeout = (
            timeout
            if timeout is not None
            else self.timeout
        )

        if self.ws is None:

            raise RuntimeError(
                "WebSocket is not connected."
            )

        old_timeout = None

        try:

            old_timeout = (
                self.ws.gettimeout()
            )

            self.ws.settimeout(
                timeout
            )

        except Exception:
            pass

        start = time.time()

        received_types = []

        try:

            while True:

                elapsed = (
                    time.time() - start
                )

                if elapsed >= timeout:

                    print(
                        "\n"
                        "----------------------------------------"
                    )

                    print(
                        "[ENV] MESSAGE TIMEOUT"
                    )

                    print(
                        f"[ENV] Waiting for: "
                        f"{message_type}"
                    )

                    print(
                        f"[ENV] Timeout: "
                        f"{timeout:.2f}s"
                    )

                    print(
                        f"[ENV] Received: "
                        f"{received_types[-20:]}"
                    )

                    print(
                        "----------------------------------------"
                    )

                    return None

                message = self._recv()

                if not isinstance(
                    message,
                    dict
                ):
                    continue

                msg_type = message.get(
                    "type",
                    "unknown"
                )

                received_types.append(
                    msg_type
                )

                # ------------------------------------------------
                # Target message
                # ------------------------------------------------

                if msg_type == message_type:

                    return message

                # ------------------------------------------------
                # Observation
                # ------------------------------------------------

                if msg_type == "observation":

                    raw_obs = message.get(
                        "observation"
                    )

                    if raw_obs is not None:

                        self.last_raw_observation = (
                            raw_obs
                        )

        except (
            websocket.WebSocketTimeoutException,
            TimeoutError
        ):

            print(
                "\n"
                "----------------------------------------"
            )

            print(
                "[ENV] WEBSOCKET TIMEOUT"
            )

            print(
                f"[ENV] Waiting for: "
                f"{message_type}"
            )

            print(
                f"[ENV] Received: "
                f"{received_types[-20:]}"
            )

            print(
                "----------------------------------------"
            )

            return None

        except Exception as e:

            print(
                "\n"
                "----------------------------------------"
            )

            print(
                "[ENV] RECEIVE ERROR"
            )

            print(
                f"[ENV] Waiting for: "
                f"{message_type}"
            )

            print(
                f"[ENV] Error: "
                f"{type(e).__name__}: {e}"
            )

            print(
                "----------------------------------------"
            )

            raise

        finally:

            if old_timeout is not None:

                try:

                    self.ws.settimeout(
                        old_timeout
                    )

                except Exception:
                    pass

    # ========================================================
    # RESET
    # ========================================================

    def reset(
        self,
        *,
        seed=None,
        options=None
    ):

        super().reset(
            seed=seed
        )

        print(
            "\n"
            "========================================"
        )

        print(
            "[ENV] RESET"
        )

        print(
            "========================================"
        )

        for attempt in range(3):

            try:

                print(
                    f"[ENV] Reset attempt "
                    f"{attempt + 1}/3"
                )

                self._send({
                    "type": "reset"
                })

                message = (
                    self._wait_for_message_type(
                        "reset_complete",
                        timeout=15.0
                    )
                )

                if message is None:

                    print(
                        "[ENV] Reset timeout"
                    )

                    continue

                if not message.get(
                    "success",
                    False
                ):

                    print(
                        "[ENV] Reset failed:",
                        message
                    )

                    continue

                raw_obs = message.get(
                    "observation"
                )

                if raw_obs is None:

                    print(
                        "[ENV] Reset returned "
                        "no observation"
                    )

                    continue

                self.last_raw_observation = (
                    raw_obs
                )

                self.last_inventory = dict(
                    raw_obs.get(
                        "inventory",
                        {}
                    )
                )

                self.last_action_result = None

                self.last_action = None

                self.current_step = 0

                obs = (
                    self._encode_observation(
                        raw_obs
                    )
                )

                self.last_observation = obs

                print(
                    "[ENV] Reset successful"
                )

                print(
                    f"[ENV] Observation shape: "
                    f"{obs.shape}"
                )

                return obs, {}

            except Exception as e:

                print(
                    f"[ENV] Reset attempt "
                    f"{attempt + 1}/3 failed:"
                )

                print(
                    f"       "
                    f"{type(e).__name__}: {e}"
                )

                time.sleep(1)

                try:
                    self._connect()
                except Exception:
                    pass

        raise RuntimeError(
            "Minecraft reset failed."
        )

    # ========================================================
    # ACTION DESCRIPTION
    # ========================================================

    def _describe_action(
        self,
        action
    ):

        names = []

        move = int(action[0])
        strafe = int(action[1])
        jump = int(action[2])
        sprint = int(action[3])
        look_x = int(action[4])
        look_y = int(action[5])
        interaction = int(action[6])

        if move == 1:
            names.append("FORWARD")

        elif move == 2:
            names.append("BACKWARD")

        if strafe == 1:
            names.append("STRAFE_LEFT")

        elif strafe == 2:
            names.append("STRAFE_RIGHT")

        if jump == 1:
            names.append("JUMP")

        if sprint == 1:
            names.append("SPRINT")

        if look_x == 1:
            names.append("LOOK_LEFT")

        elif look_x == 2:
            names.append("LOOK_RIGHT")

        if look_y == 1:
            names.append("LOOK_UP")

        elif look_y == 2:
            names.append("LOOK_DOWN")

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

    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        action = np.asarray(
            action,
            dtype=np.int64
        )

        if action.shape != (7,):

            raise ValueError(
                f"Invalid action shape: "
                f"{action.shape}, "
                f"expected (7,)"
            )

        action = np.clip(
            action,
            np.zeros(
                7,
                dtype=np.int64
            ),
            np.array(
                [2, 2, 1, 1, 2, 2, 4],
                dtype=np.int64
            )
        )

        self.last_action = (
            action.copy()
        )

        action_name = (
            self._describe_action(
                action
            )
        )

        step_number = (
            self.current_step + 1
        )

        print(
            f"[ENV] STEP {step_number} "
            f"action={action.tolist()} "
            f"({action_name})"
        )

        before_obs = (
            self.last_raw_observation
        )

        # ----------------------------------------------------
        # Send action
        # ----------------------------------------------------

        try:

            self._send({
                "type": "action",
                "action": action.tolist()
            })

        except Exception as e:

            print(
                "[ENV] Action send failed:",
                type(e).__name__,
                e
            )

            raise

        # ----------------------------------------------------
        # Wait action result
        # ----------------------------------------------------

        action_result = (
            self._wait_for_message_type(
                "action_result",
                timeout=15.0
            )
        )

        if action_result is None:

            print(
                "\n"
                "========================================"
            )

            print(
                "[ENV] ❌ ACTION RESULT TIMEOUT"
            )

            print(
                f"[ENV] step       = "
                f"{step_number}"
            )

            print(
                f"[ENV] action     = "
                f"{action.tolist()}"
            )

            print(
                f"[ENV] action_name = "
                f"{action_name}"
            )

            print(
                f"[ENV] ws_url     = "
                f"{self.ws_url}"
            )

            print(
                "========================================"
            )

            raise RuntimeError(
                "Action result timeout."
            )

        self.last_action_result = (
            action_result
        )

        print(
            f"[ENV] <- action_result "
            f"success={action_result.get('success')} "
            f"interaction="
            f"{action_result.get('interaction', 'none')}"
        )

        # ----------------------------------------------------
        # Wait observation
        # ----------------------------------------------------

        observation_message = (
            self._wait_for_message_type(
                "observation",
                timeout=5.0
            )
        )

        if observation_message is None:

            raw_obs = (
                self.last_raw_observation
            )

            if raw_obs is None:

                raise RuntimeError(
                    "Observation timeout."
                )

        else:

            raw_obs = (
                observation_message.get(
                    "observation"
                )
            )

            if raw_obs is None:

                raw_obs = (
                    self.last_raw_observation
                )

        if raw_obs is None:

            raise RuntimeError(
                "No observation received."
            )

        self.last_raw_observation = (
            raw_obs
        )

        # ----------------------------------------------------
        # Encode observation
        # ----------------------------------------------------

        obs = (
            self._encode_observation(
                raw_obs
            )
        )

        # ----------------------------------------------------
        # Reward
        # ----------------------------------------------------

        reward = (
            self._calculate_reward(
                before_obs,
                raw_obs,
                action_result
            )
        )

        self.current_step += 1

        # ----------------------------------------------------
        # Termination
        # ----------------------------------------------------

        terminated = not bool(
            raw_obs.get(
                "isAlive",
                True
            )
        )

        truncated = (
            self.current_step
            >= self.max_episode_steps
        )

        if terminated:

            reward -= 10.0

        # ----------------------------------------------------
        # State
        # ----------------------------------------------------

        self.last_observation = obs

        self.last_inventory = dict(
            raw_obs.get(
                "inventory",
                {}
            )
        )

        info = {
            "action_result": action_result,
            "raw_observation": raw_obs,
            "action": action.tolist(),
            "action_name": action_name
        }

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info
        )

    # ========================================================
    # BLOCK NORMALIZATION
    # ========================================================

    def _normalize_block_name(
        self,
        value
    ):

        if value is None:
            return "unknown"

        # ----------------------------------------------------
        # String
        # ----------------------------------------------------

        if isinstance(
            value,
            str
        ):

            name = value.lower().strip()

            if name in self.BLOCK_TYPES:
                return name

            return "unknown"

        # ----------------------------------------------------
        # Dict
        # ----------------------------------------------------

        if isinstance(
            value,
            dict
        ):

            name = value.get(
                "name",
                value.get(
                    "type",
                    "unknown"
                )
            )

            if isinstance(
                name,
                str
            ):

                name = (
                    name.lower()
                    .strip()
                )

                if name in self.BLOCK_TYPES:
                    return name

            return "unknown"

        return "unknown"

    # ========================================================
    # NEARBY BLOCK
    # ========================================================

    def _get_nearest_block(
        self,
        value
    ):

        # ----------------------------------------------------
        # Simple string
        # ----------------------------------------------------

        if isinstance(
            value,
            str
        ):

            return self._normalize_block_name(
                value
            )

        # ----------------------------------------------------
        # Single dictionary
        # ----------------------------------------------------

        if isinstance(
            value,
            dict
        ):

            return self._normalize_block_name(
                value
            )

        # ----------------------------------------------------
        # List
        #
        # Example:
        #
        # [
        #   {"distance": 1, "name": "air"},
        #   {"distance": 2, "name": "stone"},
        #   ...
        # ]
        # ----------------------------------------------------

        if isinstance(
            value,
            list
        ):

            entries = []

            for item in value:

                if isinstance(
                    item,
                    dict
                ):

                    distance = item.get(
                        "distance",
                        999
                    )

                    try:
                        distance = float(
                            distance
                        )
                    except Exception:
                        distance = 999

                    name = (
                        self._normalize_block_name(
                            item
                        )
                    )

                    entries.append(
                        (
                            distance,
                            name
                        )
                    )

                elif isinstance(
                    item,
                    str
                ):

                    entries.append(
                        (
                            999,
                            self._normalize_block_name(
                                item
                            )
                        )
                    )

            # ------------------------------------------------
            # First prefer closest non-air block
            # ------------------------------------------------

            valid_blocks = [
                item
                for item in entries
                if (
                    item[1] != "air"
                    and item[1] != "unknown"
                )
            ]

            if valid_blocks:

                valid_blocks.sort(
                    key=lambda x: x[0]
                )

                return valid_blocks[0][1]

            # ------------------------------------------------
            # If everything is air, return air
            # ------------------------------------------------

            if any(
                name == "air"
                for _, name in entries
            ):

                return "air"

            return "unknown"

        return "unknown"

    # ========================================================
    # NEARBY BLOCKS
    # ========================================================

    def _get_nearby_blocks(
        self,
        raw
    ):

        if not isinstance(
            raw,
            dict
        ):
            return {}

        # ----------------------------------------------------
        # Current Bot format
        # ----------------------------------------------------

        blocks = raw.get(
            "blocks"
        )

        if isinstance(
            blocks,
            dict
        ):
            return blocks

        # ----------------------------------------------------
        # Alternative format
        # ----------------------------------------------------

        blocks = raw.get(
            "nearby_blocks"
        )

        if isinstance(
            blocks,
            dict
        ):
            return blocks

        return {}

    # ========================================================
    # REWARD
    # ========================================================

    def _calculate_reward(
        self,
        before_obs,
        after_obs,
        action_result
    ):

        reward = -0.01

        if before_obs is None:
            before_obs = after_obs

        if after_obs is None:
            return float(reward)

        # ----------------------------------------------------
        # Movement
        # ----------------------------------------------------

        before_pos = (
            before_obs.get(
                "position",
                {}
            )
        )

        after_pos = (
            after_obs.get(
                "position",
                {}
            )
        )

        try:

            dx = (
                after_pos.get("x", 0)
                - before_pos.get("x", 0)
            )

            dy = (
                after_pos.get("y", 0)
                - before_pos.get("y", 0)
            )

            dz = (
                after_pos.get("z", 0)
                - before_pos.get("z", 0)
            )

            distance = np.sqrt(
                dx * dx +
                dy * dy +
                dz * dz
            )

            reward += (
                float(distance) * 0.05
            )

        except Exception:
            pass

        # ----------------------------------------------------
        # Inventory
        # ----------------------------------------------------

        before_inventory = (
            before_obs.get(
                "inventory",
                {}
            )
        )

        after_inventory = (
            after_obs.get(
                "inventory",
                {}
            )
        )

        for (
            item,
            value
        ) in self.TECH_TREE_REWARDS.items():

            before_count = int(
                before_inventory.get(
                    item,
                    0
                )
            )

            after_count = int(
                after_inventory.get(
                    item,
                    0
                )
            )

            delta = (
                after_count
                - before_count
            )

            if delta > 0:

                reward += (
                    delta * value
                )

        # ----------------------------------------------------
        # Interaction
        # ----------------------------------------------------

        interaction = (
            action_result.get(
                "interaction",
                "none"
            )
        )

        success = bool(
            action_result.get(
                "success",
                False
            )
        )

        if interaction == "dig":

            if success:
                reward += 0.10
            else:
                reward -= 0.05

        elif interaction == "place":

            if success:
                reward += 0.05
            else:
                reward -= 0.03

        elif interaction == "craft":

            if success:
                reward += 0.20
            else:
                reward -= 0.02

        # ----------------------------------------------------
        # Health
        # ----------------------------------------------------

        before_health = float(
            before_obs.get(
                "health",
                20.0
            )
        )

        after_health = float(
            after_obs.get(
                "health",
                20.0
            )
        )

        health_delta = (
            after_health
            - before_health
        )

        if health_delta < 0:

            reward += (
                health_delta * 0.5
            )

        return float(reward)

    # ========================================================
    # OBSERVATION ENCODER
    # ========================================================

    def _encode_observation(
        self,
        raw
    ):

        if not isinstance(
            raw,
            dict
        ):

            raise RuntimeError(
                "Invalid raw observation."
            )

        values = []

        # ----------------------------------------------------
        # Position
        # ----------------------------------------------------

        position = raw.get(
            "position",
            {}
        )

        if not isinstance(
            position,
            dict
        ):
            position = {}

        values.extend([
            np.clip(
                float(
                    position.get(
                        "x",
                        0
                    )
                ) / 100.0,
                -1,
                1
            ),

            np.clip(
                float(
                    position.get(
                        "y",
                        0
                    )
                ) / 100.0,
                -1,
                1
            ),

            np.clip(
                float(
                    position.get(
                        "z",
                        0
                    )
                ) / 100.0,
                -1,
                1
            )
        ])

        # ----------------------------------------------------
        # Velocity
        # ----------------------------------------------------

        velocity = raw.get(
            "velocity",
            {}
        )

        if not isinstance(
            velocity,
            dict
        ):
            velocity = {}

        values.extend([
            np.clip(
                float(
                    velocity.get(
                        "x",
                        0
                    )
                ),
                -1,
                1
            ),

            np.clip(
                float(
                    velocity.get(
                        "y",
                        0
                    )
                ),
                -1,
                1
            ),

            np.clip(
                float(
                    velocity.get(
                        "z",
                        0
                    )
                ),
                -1,
                1
            )
        ])

        # ----------------------------------------------------
        # Health
        # ----------------------------------------------------

        values.append(
            np.clip(
                float(
                    raw.get(
                        "health",
                        0
                    )
                ) / 20.0,
                0,
                1
            )
        )

        # ----------------------------------------------------
        # Food
        # ----------------------------------------------------

        values.append(
            np.clip(
                float(
                    raw.get(
                        "food",
                        0
                    )
                ) / 20.0,
                0,
                1
            )
        )

        # ----------------------------------------------------
        # Yaw
        # ----------------------------------------------------

        yaw = float(
            raw.get(
                "yaw",
                0
            )
        )

        values.extend([
            np.sin(yaw),
            np.cos(yaw)
        ])

        # ----------------------------------------------------
        # Pitch
        # ----------------------------------------------------

        pitch = float(
            raw.get(
                "pitch",
                0
            )
        )

        values.append(
            np.clip(
                pitch / (
                    np.pi / 2
                ),
                -1,
                1
            )
        )

        # ----------------------------------------------------
        # Alive
        # ----------------------------------------------------

        values.append(
            1.0
            if raw.get(
                "isAlive",
                False
            )
            else -1.0
        )

        # ----------------------------------------------------
        # On ground
        # ----------------------------------------------------

        values.append(
            1.0
            if raw.get(
                "onGround",
                False
            )
            else -1.0
        )

        # ----------------------------------------------------
        # Nearby blocks
        # ----------------------------------------------------

        blocks = (
            self._get_nearby_blocks(
                raw
            )
        )

        for key in self.NEARBY_KEYS:

            raw_block = blocks.get(
                key,
                "unknown"
            )

            block_name = (
                self._get_nearest_block(
                    raw_block
                )
            )

            for block_type in (
                self.BLOCK_TYPES
            ):

                values.append(
                    1.0
                    if (
                        block_name
                        == block_type
                    )
                    else 0.0
                )

        # ----------------------------------------------------
        # Inventory
        # ----------------------------------------------------

        inventory = raw.get(
            "inventory",
            {}
        )

        if not isinstance(
            inventory,
            dict
        ):
            inventory = {}

        for item in self.INVENTORY_KEYS:

            count = float(
                inventory.get(
                    item,
                    0
                )
            )

            values.append(
                np.clip(
                    count / 64.0,
                    0,
                    1
                )
            )

        # ----------------------------------------------------
        # Convert
        # ----------------------------------------------------

        result = np.asarray(
            values,
            dtype=np.float32
        )

        if result.shape[0] != (
            self.OBSERVATION_SIZE
        ):

            raise RuntimeError(
                "Observation size mismatch: "
                f"{result.shape[0]} != "
                f"{self.OBSERVATION_SIZE}"
            )

        return np.clip(
            result,
            -1.0,
            1.0
        ).astype(
            np.float32
        )

    # ========================================================
    # GET RAW OBSERVATION
    # ========================================================

    def get_raw_observation(self):

        if (
            self.last_raw_observation
            is None
        ):

            self._send({
                "type": "get_observation"
            })

            message = (
                self._wait_for_message_type(
                    "observation",
                    timeout=5.0
                )
            )

            if message is None:
                return None

            self.last_raw_observation = (
                message.get(
                    "observation"
                )
            )

        return self.last_raw_observation

    # ========================================================
    # GET RGB FRAME
    # ========================================================

    def get_frame(self):

        self._send({
            "type": "get_frame"
        })

        message = (
            self._wait_for_message_type(
                "frame",
                timeout=15.0
            )
        )

        if message is None:
            return None

        if not message.get(
            "success",
            False
        ):
            return None

        image_data = message.get(
            "image"
        )

        if not image_data:
            return None

        try:

            raw_bytes = (
                base64.b64decode(
                    image_data
                )
            )

            array = np.frombuffer(
                raw_bytes,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                array,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                return None

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            return frame

        except Exception as e:

            print(
                "[ENV] Frame decode error:",
                e
            )

            return None

    # ========================================================
    # MONITOR STATE
    # ========================================================

    def get_monitor_state(self):

        raw = (
            self.get_raw_observation()
        )

        frame = self.get_frame()

        nearby_blocks = {}

        if raw is not None:

            nearby_blocks = (
                self._get_nearby_blocks(
                    raw
                )
            )

        return {
            "frame": frame,
            "nearby_blocks": nearby_blocks,
            "observation": raw
        }

    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        print(
            "[ENV] Closing environment..."
        )

        if self.ws is not None:

            try:
                self.ws.close()
            except Exception:
                pass

            self.ws = None

        super().close()

        print(
            "[ENV] Environment closed."
        )