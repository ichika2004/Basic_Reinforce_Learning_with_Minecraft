import json
import time
import websocket


WS_URL = "ws://localhost:8765"


def print_observation(data):
    print("\n========== OBSERVATION ==========")

    print("position :", data.get("position"))
    print("velocity :", data.get("velocity"))
    print("health   :", data.get("health"))
    print("food     :", data.get("food"))
    print("yaw      :", data.get("yaw"))
    print("pitch    :", data.get("pitch"))
    print("onGround :", data.get("onGround"))
    print("isAlive  :", data.get("isAlive"))

    print("nearby_blocks:")
    for key, value in data.get("nearby_blocks", {}).items():
        print(f"  {key}: {value}")

    print("inventory:")
    for key, value in data.get("inventory", {}).items():
        if value > 0:
            print(f"  {key}: {value}")

    print("================================")


def recv_message(ws, timeout=5):
    ws.settimeout(timeout)

    try:
        raw = ws.recv()

        if not raw:
            return None

        data = json.loads(raw)

        print("\n[PYTHON] Received:")
        print(data)

        return data

    except websocket.WebSocketTimeoutException:
        print("[PYTHON] Receive timeout.")
        return None

    except Exception as e:
        print("[PYTHON] Receive error:", e)
        return None


def send_message(ws, data):
    print("\n[PYTHON] Sending:")
    print(data)

    ws.send(
        json.dumps(data)
    )


def main():

    print("========================================")
    print("Python WebSocket Test")
    print("========================================")

    print(f"[PYTHON] Connecting to {WS_URL}")

    ws = websocket.create_connection(
        WS_URL,
        timeout=5
    )

    print("[PYTHON] Connected.")

    # ========================================================
    # 1. 等待 Bot 自動送 Observation
    # ========================================================

    print("\n[TEST 1] Waiting for initial observation...")

    data = recv_message(ws)

    if data and data.get("type") == "observation":
        print_observation(data)
    else:
        print("[TEST 1] Unexpected message.")


    # ========================================================
    # 2. Ping
    # ========================================================

    print("\n[TEST 2] Ping")

    send_message(
        ws,
        {
            "type": "ping"
        }
    )

    data = recv_message(ws)

    if data and data.get("type") == "pong":
        print("[TEST 2] PASS")
    else:
        print("[TEST 2] FAIL")


    # ========================================================
    # 3. Get Observation
    # ========================================================

    print("\n[TEST 3] Get observation")

    send_message(
        ws,
        {
            "type": "get_observation"
        }
    )

    data = recv_message(ws)

    if data and data.get("type") == "observation":
        print("[TEST 3] PASS")
        print_observation(data)
    else:
        print("[TEST 3] FAIL")


    # ========================================================
    # 4. Forward action
    # ========================================================

    print("\n[TEST 4] Forward action")

    send_message(
        ws,
        {
            "type": "action",
            "action": {
                "forward": True,
                "back": False,
                "left": False,
                "right": False,
                "jump": False,
                "sprint": False,
                "sneak": False,
                "attack": False,
                "use": False
            }
        }
    )

    data = recv_message(ws, timeout=5)

    if data and data.get("type") == "observation":
        print("[TEST 4] PASS")
        print_observation(data)
    else:
        print("[TEST 4] FAIL")


    # ========================================================
    # 5. Stop
    # ========================================================

    print("\n[TEST 5] Stop movement")

    send_message(
        ws,
        {
            "type": "action",
            "action": {
                "forward": False,
                "back": False,
                "left": False,
                "right": False,
                "jump": False,
                "sprint": False,
                "sneak": False,
                "attack": False,
                "use": False
            }
        }
    )

    data = recv_message(ws, timeout=5)

    if data and data.get("type") == "observation":
        print("[TEST 5] PASS")
        print_observation(data)
    else:
        print("[TEST 5] FAIL")


    # ========================================================
    # 6. Reset
    # ========================================================

    print("\n[TEST 6] Reset")

    send_message(
        ws,
        {
            "type": "reset"
        }
    )

    reset_received = False

    deadline = time.time() + 10

    while time.time() < deadline:

        data = recv_message(
            ws,
            timeout=2
        )

        if not data:
            continue

        if data.get("type") == "reset_complete":

            print("\n[RESET COMPLETE]")
            print(json.dumps(
                data,
                indent=2,
                ensure_ascii=False
            ))

            reset_received = True
            break

        if data.get("type") == "observation":

            print_observation(data)

    if reset_received:
        print("[TEST 6] PASS")
    else:
        print("[TEST 6] FAIL")


    # ========================================================
    # 7. 最後再取得 Observation
    # ========================================================

    print("\n[TEST 7] Observation after reset")

    send_message(
        ws,
        {
            "type": "get_observation"
        }
    )

    data = recv_message(ws)

    if data and data.get("type") == "observation":
        print("[TEST 7] PASS")
        print_observation(data)
    else:
        print("[TEST 7] FAIL")


    # ========================================================
    # 完成
    # ========================================================

    print("\n========================================")
    print("ALL TESTS FINISHED")
    print("========================================")

    ws.close()


if __name__ == "__main__":
    main()