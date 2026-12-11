"""Synchronized image+state Minecraft RL environment.

Requires upgraded bot.js that returns a single step_result per action.
"""
import base64
from collections import deque

import cv2
import gymnasium as gym
import numpy as np

from minecraft_env import MinecraftEnv


class VisionMinecraftEnv(MinecraftEnv):
    def __init__(self, ws_url='ws://localhost:8765', max_episode_steps=1500,
                 timeout=15.0, image_size=(84, 84), frame_stack=4,
                 include_state=True, exploration_cell_size=4.0):
        self.image_size = tuple(map(int, image_size))
        self.frame_stack = int(frame_stack)
        self.include_state = bool(include_state)
        self.exploration_cell_size = float(exploration_cell_size)
        self.frames = deque(maxlen=self.frame_stack)
        self.latest_rgb_frame = None
        self.visited_cells = set()
        self.max_counts = {}
        self.completed_milestones = set()
        self.episode_step_id = 0
        super().__init__(ws_url=ws_url, max_episode_steps=max_episode_steps, timeout=timeout)
        spaces = {'image': gym.spaces.Box(0, 255,
                    shape=(self.frame_stack, *self.image_size), dtype=np.uint8)}
        if self.include_state:
            spaces['state'] = gym.spaces.Box(-1, 1, shape=(self.OBSERVATION_SIZE,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    @staticmethod
    def _decode_image(data):
        if not data:
            raise RuntimeError('Missing frame data (no stale frames accepted)')
        pixels = cv2.imdecode(np.frombuffer(base64.b64decode(data), dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise RuntimeError('Invalid screenshot JPEG')
        # A valid JPEG is not necessarily a valid Minecraft scene.
        # Reject the near-uniform white screenshots seen when WebGL fails.
        mean = float(pixels.mean())
        std = float(pixels.std())
        if mean > 245.0 and std < 8.0:
            raise RuntimeError(
                f'Blank white viewer frame (mean={mean:.1f}, std={std:.1f}); '
                'check Prismarine Viewer WebGL on port 3000'
            )
        return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)

    def _read_frame(self):
        self._send({'type': 'get_frame'})
        message = self._wait_for_message_type('frame', timeout=20.0)
        if not message or not message.get('success'):
            raise RuntimeError('Reset screenshot unavailable; check viewer/Puppeteer')
        return self._decode_image(message.get('image'))

    def _push_frame(self, frame, first=False):
        self.latest_rgb_frame = frame
        gray = cv2.cvtColor(cv2.resize(frame, self.image_size[::-1], interpolation=cv2.INTER_AREA),
                            cv2.COLOR_RGB2GRAY).astype(np.uint8)
        if first:
            self.frames.clear()
            for _ in range(self.frame_stack):
                self.frames.append(gray.copy())
        else:
            self.frames.append(gray)

    def _observation(self, state):
        result = {'image': np.stack(tuple(self.frames), axis=0)}
        if self.include_state:
            result['state'] = state.astype(np.float32)
        assert self.observation_space.contains(result), 'Invalid observation'
        return result

    def reset(self, *, seed=None, options=None):
        state, info = super().reset(seed=seed, options=options)
        frame = self._read_frame()
        self._push_frame(frame, first=True)
        self.visited_cells.clear()
        self.completed_milestones.clear()
        self.max_counts = dict((self.last_raw_observation or {}).get('inventory') or {})
        self.episode_step_id = 0
        start = (self.last_raw_observation or {}).get('position', {})
        self.visited_cells.add(self._cell(start))
        return self._observation(state), info

    def _cell(self, pos):
        return (int(np.floor(float(pos.get('x', 0)) / self.exploration_cell_size)),
                int(np.floor(float(pos.get('z', 0)) / self.exploration_cell_size)))

    def _calculate_reward(self, before_obs, after_obs, action_result):
        """No raw-distance farming; exploration once/cell; milestones once/episode.

        Item milestones are first acquisition, not repeated inventory increments.
        Craft / dig shaping is deliberately small compared to achievements.
        """
        reward = -0.01
        before_obs = before_obs or after_obs
        health_before = float(before_obs.get('health', 20))
        health_after = float(after_obs.get('health', 20))
        reward -= max(0.0, health_before - health_after) * 0.5

        position = after_obs.get('position') or {}
        cell = self._cell(position)
        if cell not in self.visited_cells:
            self.visited_cells.add(cell)
            reward += 0.04

        inv = after_obs.get('inventory') or {}
        for item, score in self.TECH_TREE_REWARDS.items():
            if score <= 0:
                continue
            count = int(inv.get(item, 0))
            prev_max = int(self.max_counts.get(item, 0))
            if count > prev_max:
                self.max_counts[item] = count
            if count > 0 and item not in self.completed_milestones and prev_max == 0:
                reward += min(float(score), 2.5)
                self.completed_milestones.add(item)

        interaction = action_result.get('interaction', 'none')
        success = bool(action_result.get('success', False))
        if interaction in ('dig', 'craft', 'place'):
            if not success:
                reward -= 0.025
            # No positive reward simply for repeatable interactions.
        return float(reward)

    def step(self, action):
        action = np.asarray(action, dtype=np.int64)
        if action.shape != (7,) or not self.action_space.contains(action):
            raise ValueError(f'Invalid action {action!r}')

        before = self.last_raw_observation
        expected_id = self.episode_step_id + 1
        self._send({'type': 'action', 'step_id': expected_id, 'action': action.tolist()})
        response = self._wait_for_message_type('step_result', timeout=25.0)
        if response is None or response.get('step_id') != expected_id:
            raise RuntimeError(f'Missing/mismatched step_result: expected {expected_id}, got {response}')
        if not response.get('success'):
            raise RuntimeError(f"Step capture failed: {response.get('reason')}")
        raw = response.get('observation')
        frame_meta = response.get('frame') or {}
        if not isinstance(raw, dict):
            raise RuntimeError('Missing step observation')
        frame = self._decode_image(frame_meta.get('image'))
        action_result = response.get('action_result') or {}

        self._push_frame(frame)
        encoded = self._encode_observation(raw)
        reward = self._calculate_reward(before, raw, action_result)
        self.current_step += 1
        self.episode_step_id = expected_id
        terminated = not bool(raw.get('isAlive', True))
        truncated = self.current_step >= self.max_episode_steps
        if terminated:
            reward -= 10.0
        self.last_raw_observation = raw
        self.last_observation = encoded
        self.last_inventory = dict(raw.get('inventory') or {})
        self.last_action_result = action_result
        self.last_action = action.copy()
        return self._observation(encoded), float(reward), terminated, truncated, {
            'action_result': action_result, 'raw_observation': raw,
            'step_id': expected_id, 'visited_cells': len(self.visited_cells),
            'milestones': sorted(self.completed_milestones),
        }

    def get_monitor_state(self):
        raw = self.last_raw_observation
        return {'frame': self.latest_rgb_frame,
                'nearby_blocks': self._get_nearby_blocks(raw) if raw else {},
                'observation': raw}
