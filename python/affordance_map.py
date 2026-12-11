import numpy as np


class AffordanceMap:

    # ============================================================
    # Block Value
    # ============================================================

    BLOCK_VALUE = {

        # 空氣
        "air": 0.00,

        # Terrain
        "grass_block": 0.10,
        "dirt": 0.25,
        "sand": 0.20,
        "red_sand": 0.20,
        "gravel": 0.20,

        # Stone
        "stone": 0.55,
        "cobblestone": 0.70,

        # Wood
        "oak_log": 0.90,
        "birch_log": 0.90,
        "spruce_log": 0.90,

        "oak_planks": 0.65,
        "birch_planks": 0.65,
        "spruce_planks": 0.65,

        # Building
        "orange_terracotta": 0.45,
        "terracotta": 0.45,
    }

    # ============================================================
    # Target Blocks
    # ============================================================

    TARGET_BLOCKS = {

        "oak_log",
        "birch_log",
        "spruce_log",

        "stone",
        "cobblestone",

        "dirt",

        "sand",
        "red_sand",

        "orange_terracotta",
        "terracotta",
    }

    # ============================================================
    # Direction → Screen Position
    # ============================================================

    DIRECTION_POSITION = {

        "front": (0.50, 0.42),

        "back": (0.50, 0.78),

        "left": (0.22, 0.58),

        "right": (0.78, 0.58),

        "up": (0.50, 0.20),

        "down": (0.50, 0.85),
    }

    # ============================================================
    # Initialization
    # ============================================================

    def __init__(
        self,
        width=320,
        height=240,
        sigma=25
    ):

        self.width = width
        self.height = height
        self.sigma = sigma

        self.map = np.zeros(
            (height, width),
            dtype=np.float32
        )

        self.targets = []

        self.previous_best_score = 0.0

    # ============================================================
    # Reset
    # ============================================================

    def reset(self):

        self.map.fill(0.0)

        self.targets = []

        self.previous_best_score = 0.0

    # ============================================================
    # Direction → Screen
    # ============================================================

    def _direction_to_screen(
        self,
        direction
    ):

        return self.DIRECTION_POSITION.get(
            direction,
            (0.50, 0.50)
        )

    # ============================================================
    # Distance → Weight
    # ============================================================

    def _distance_weight(
        self,
        distance
    ):

        try:
            distance = float(distance)

        except (TypeError, ValueError):
            distance = 1.0

        # 1 → 1.00
        # 2 → 0.80
        # 3 → 0.60
        # 4 → 0.40
        # 5 → 0.20

        weight = 1.0 - (
            (distance - 1.0) * 0.20
        )

        return float(
            np.clip(
                weight,
                0.0,
                1.0
            )
        )

    # ============================================================
    # Gaussian Blob
    # ============================================================

    def _gaussian(
        self,
        cx,
        cy,
        score
    ):

        y, x = np.mgrid[
            0:self.height,
            0:self.width
        ]

        px = cx * self.width
        py = cy * self.height

        dist = (
            (x - px) ** 2
            +
            (y - py) ** 2
        )

        blob = np.exp(
            -dist /
            (2 * self.sigma ** 2)
        )

        return blob * score

    # ============================================================
    # Block Score
    # ============================================================

    def _block_score(
        self,
        block_name
    ):

        if not block_name:
            return 0.0

        return float(
            self.BLOCK_VALUE.get(
                block_name,
                0.05
            )
        )

    # ============================================================
    # Parse Block Entry
    # ============================================================

    def _parse_block_entry(
        self,
        entry,
        default_distance=1
    ):

        # --------------------------------------------------------
        # 新格式
        #
        # {
        #     "distance": 4,
        #     "name": "oak_log"
        # }
        # --------------------------------------------------------

        if isinstance(entry, dict):

            name = entry.get(
                "name",
                "unknown"
            )

            distance = entry.get(
                "distance",
                default_distance
            )

            return name, distance

        # --------------------------------------------------------
        # 舊格式
        #
        # "oak_log"
        # --------------------------------------------------------

        if isinstance(entry, str):

            return entry, default_distance

        return "unknown", default_distance

    # ============================================================
    # Build Map
    # ============================================================

    def build_map(
        self,
        nearby_blocks,
        frame=None
    ):

        self.map.fill(0.0)

        self.targets = []

        if not isinstance(
            nearby_blocks,
            dict
        ):
            return self.map

        # ========================================================
        # Iterate Directions
        # ========================================================

        for direction, data in nearby_blocks.items():

            if direction not in self.DIRECTION_POSITION:
                continue

            # ----------------------------------------------------
            # Multi-distance format
            #
            # [
            #   {"distance": 1, "name": "air"},
            #   {"distance": 2, "name": "oak_log"}
            # ]
            # ----------------------------------------------------

            if isinstance(data, list):

                entries = data

            else:

                # ------------------------------------------------
                # Legacy format
                # ------------------------------------------------

                entries = [data]

            # ====================================================
            # Process Blocks
            # ====================================================

            for index, entry in enumerate(
                entries,
                start=1
            ):

                block_name, distance = (
                    self._parse_block_entry(
                        entry,
                        index
                    )
                )

                # -----------------------------------------------
                # Skip empty
                # -----------------------------------------------

                if (
                    not block_name
                    or
                    block_name == "air"
                    or
                    block_name == "unknown"
                ):
                    continue

                # -----------------------------------------------
                # Base value
                # -----------------------------------------------

                block_score = self._block_score(
                    block_name
                )

                if block_score <= 0:
                    continue

                # -----------------------------------------------
                # Distance decay
                # -----------------------------------------------

                distance_weight = (
                    self._distance_weight(
                        distance
                    )
                )

                score = (
                    block_score
                    *
                    distance_weight
                )

                # -----------------------------------------------
                # Screen position
                # -----------------------------------------------

                x, y = (
                    self._direction_to_screen(
                        direction
                    )
                )

                # -----------------------------------------------
                # Gaussian
                # -----------------------------------------------

                blob = self._gaussian(
                    x,
                    y,
                    score
                )

                self.map = np.maximum(
                    self.map,
                    blob
                )

                # -----------------------------------------------
                # Target
                # -----------------------------------------------

                if block_name in self.TARGET_BLOCKS:

                    self.targets.append({

                        "target": block_name,

                        "direction": direction,

                        "distance": int(distance),

                        "score": float(score),

                        "x": float(x),

                        "y": float(y),
                    })

        # ========================================================
        # Normalize
        # ========================================================

        maximum = self.map.max()

        if maximum > 0:

            self.map /= maximum

        return self.map

    # ============================================================
    # Best Target
    # ============================================================

    def get_best_target(self):

        if not self.targets:
            return None

        return max(
            self.targets,
            key=lambda x: x["score"]
        )

    # ============================================================
    # Affordance Score
    # ============================================================

    def get_affordance_score(self):

        target = self.get_best_target()

        if target is None:
            return 0.0

        return float(
            target["score"]
        )

    # ============================================================
    # Intrinsic Reward
    # ============================================================

    def compute_intrinsic_reward(self):

        current_score = (
            self.get_affordance_score()
        )

        reward = (
            current_score
            -
            self.previous_best_score
        )

        self.previous_best_score = (
            current_score
        )

        return float(reward)

    # ============================================================
    # State
    # ============================================================

    def get_state(self):

        target = self.get_best_target()

        return {

            "affordance_score":
                self.get_affordance_score(),

            "target":
                target,

            "num_targets":
                len(self.targets),
        }