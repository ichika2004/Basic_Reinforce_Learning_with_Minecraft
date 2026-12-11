import time
import cv2
import numpy as np

from affordance_monitor import AffordanceMonitor


def create_test_frame(width=320, height=240):

    frame = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    # Minecraft-like sky
    frame[:, :] = (180, 120, 60)

    # Ground
    frame[
        height // 2:,
        :
    ] = (70, 130, 70)

    # Crosshair
    cx = width // 2
    cy = height // 2

    cv2.line(
        frame,
        (cx - 8, cy),
        (cx + 8, cy),
        (255, 255, 255),
        1
    )

    cv2.line(
        frame,
        (cx, cy - 8),
        (cx, cy + 8),
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "AFFORDANCE TEST",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return frame


def main():

    print("========================================")
    print(" Minecraft Affordance Monitor Test")
    print("========================================")

    monitor = AffordanceMonitor(
        width=320,
        height=240
    )

    frame = create_test_frame()

    # ========================================================
    # 測試用 nearby blocks
    # ========================================================

    nearby_blocks = {

        "front": [
            {
                "distance": 1,
                "name": "air"
            },
            {
                "distance": 2,
                "name": "stone"
            },
            {
                "distance": 3,
                "name": "oak_log"
            },
            {
                "distance": 4,
                "name": "air"
            },
            {
                "distance": 5,
                "name": "air"
            }
        ],

        "back": [
            {
                "distance": 1,
                "name": "dirt"
            },
            {
                "distance": 2,
                "name": "air"
            },
            {
                "distance": 3,
                "name": "air"
            },
            {
                "distance": 4,
                "name": "air"
            },
            {
                "distance": 5,
                "name": "air"
            }
        ],

        "left": [
            {
                "distance": 1,
                "name": "cobblestone"
            },
            {
                "distance": 2,
                "name": "air"
            },
            {
                "distance": 3,
                "name": "air"
            },
            {
                "distance": 4,
                "name": "air"
            },
            {
                "distance": 5,
                "name": "air"
            }
        ],

        "right": [
            {
                "distance": 1,
                "name": "air"
            },
            {
                "distance": 2,
                "name": "air"
            },
            {
                "distance": 3,
                "name": "oak_log"
            },
            {
                "distance": 4,
                "name": "air"
            },
            {
                "distance": 5,
                "name": "air"
            }
        ],

        "up": "air",

        "down": "grass_block"
    }

    print()
    print("[MONITOR] 啟動...")
    print("[MONITOR] 按 Q 離開")
    print()

    running = True

    step = 0

    while running:

        step += 1

        monitor.update(
            frame=frame,
            nearby_blocks=nearby_blocks,
            action="FORWARD",
            reward=0.05
        )

        running = monitor.render()

        time.sleep(0.03)

    monitor.close()

    print(
        "[MONITOR] 已關閉。"
    )


if __name__ == "__main__":

    main()