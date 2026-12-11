from minecraft_env import MinecraftEnv
import cv2

print("=" * 60)
print("Minecraft Screenshot Test")
print("=" * 60)

env = MinecraftEnv(
    ws_url="ws://localhost:8765"
)

print("[TEST] Requesting frame...")

frame = env.get_frame()

if frame is None:
    print("[FAIL] No frame received.")
    env.close()
    raise SystemExit(1)

print("[SUCCESS]")
print("Frame shape:", frame.shape)
print("Frame dtype:", frame.dtype)
print("Min:", frame.min())
print("Max:", frame.max())

# RGB -> BGR
frame_bgr = cv2.cvtColor(
    frame,
    cv2.COLOR_RGB2BGR
)

output = "/tmp/minecraft_test.jpg"

cv2.imwrite(
    output,
    frame_bgr
)

print("Saved:", output)

env.close()