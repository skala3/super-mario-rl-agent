"""
Environment wrapper for Super Mario Bros with preprocessing
"""
import gym
import numpy as np
from gym import spaces
from gym.wrappers import FrameStack
from nes_py.wrappers import JoypadSpace
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import cv2


class LegacyGymWrapper(gym.Wrapper):
    """Wrapper to handle legacy gym environments that don't return (obs, info) from reset and (obs, reward, terminated, truncated, info) from step"""
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return obs, {}

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info  # Add truncated=False
        return result


class SkipFrame(gym.Wrapper):
    """Return only every `skip`-th frame"""
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        truncated = False
        for _ in range(self._skip):
            result = self.env.step(action)
            if len(result) == 5:
                obs, reward, done, truncated, info = result
            else:
                obs, reward, done, info = result
                truncated = False
            total_reward += reward
            if done or truncated:
                break
        if len(result) == 5:
            return obs, total_reward, done, truncated, info
        return obs, total_reward, done, info


class GrayScaleObservation(gym.ObservationWrapper):
    """Convert observations to grayscale"""
    def __init__(self, env):
        super().__init__(env)
        obs_shape = self.observation_space.shape[:2]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )

    def observation(self, observation):
        observation = cv2.cvtColor(observation, cv2.COLOR_RGB2GRAY)
        return observation


class ResizeObservation(gym.ObservationWrapper):
    """Resize observation to specified shape"""
    def __init__(self, env, shape=(84, 84)):
        super().__init__(env)
        self.shape = shape
        obs_shape = self.shape + self.observation_space.shape[2:]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=obs_shape, dtype=np.uint8
        )

    def observation(self, observation):
        observation = cv2.resize(
            observation, self.shape, interpolation=cv2.INTER_AREA
        )
        return observation


class NormalizeObservation(gym.ObservationWrapper):
    """Normalize observations to [0, 1]"""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=self.observation_space.shape,
            dtype=np.float32
        )

    def observation(self, observation):
        return np.array(observation, dtype=np.float32) / 255.0


class RewardShaper(gym.Wrapper):
    """Shape rewards to encourage progress"""
    def __init__(self, env):
        super().__init__(env)
        self.current_x = 0
        self.current_score = 0
        self.current_time = 400

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if isinstance(result, tuple):
            obs, info = result
        else:
            obs = result
            info = {}
        self.current_x = 0
        self.current_score = 0
        self.current_time = 400
        return obs if not isinstance(result, tuple) else (obs, info)

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 5:
            obs, reward, done, truncated, info = result
        else:
            obs, reward, done, info = result
            truncated = False

        # Reward for moving right
        x_reward = (info['x_pos'] - self.current_x) * 0.1
        self.current_x = info['x_pos']

        # Penalty for standing still
        if x_reward == 0:
            reward -= 0.1

        # Reward for score increase
        score_reward = (info['score'] - self.current_score) * 0.01
        self.current_score = info['score']

        # Time penalty
        time_penalty = (self.current_time - info['time']) * -0.01
        self.current_time = info['time']

        # Big reward for reaching the flag
        if info['flag_get']:
            reward += 500

        # Death penalty
        if done and not info['flag_get']:
            reward -= 50

        reward = reward + x_reward + score_reward + time_penalty

        if len(result) == 5:
            return obs, reward, done, truncated, info
        return obs, reward, done, info


class VideoRecordingWrapper(gym.Wrapper):
    """Wrapper to capture RGB frames before they are processed for video recording"""
    def __init__(self, env):
        super().__init__(env)
        self.frames = []
        self._capture_enabled = True

    def reset(self, **kwargs):
        self.frames = []
        result = self.env.reset(**kwargs)
        # Capture first frame
        if self._capture_enabled:
            try:
                frame = self.env.render(mode='rgb_array')
                if frame is not None:
                    self.frames.append(frame)
            except Exception as e:
                print(f"Warning: Failed to capture frame during reset: {e}")
                self._capture_enabled = False
        return result

    def step(self, action):
        result = self.env.step(action)
        # Capture frame
        if self._capture_enabled:
            try:
                frame = self.env.render(mode='rgb_array')
                if frame is not None:
                    self.frames.append(frame)
            except Exception as e:
                print(f"Warning: Failed to capture frame during step: {e}")
                self._capture_enabled = False
        return result


def create_mario_env(world='1-1', skip_frames=4, stack_frames=4, capture_video=False):
    """Create and wrap Super Mario Bros environment

    Args:
        world: Which world/level to play (e.g., '1-1')
        skip_frames: Number of frames to skip
        stack_frames: Number of frames to stack
        capture_video: If True, adds VideoRecordingWrapper to capture RGB frames
    """
    from gym.wrappers import TimeLimit

    # Create base environment and remove time limit
    env = gym_super_mario_bros.make(f'SuperMarioBros-{world}-v0', apply_api_compatibility=False)

    # Remove time limit wrapper if present
    if isinstance(env, TimeLimit):
        env = env.env

    env = LegacyGymWrapper(env)  # Add compatibility layer
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    # Add video recording wrapper BEFORE processing if requested
    if capture_video:
        env = VideoRecordingWrapper(env)

    env = SkipFrame(env, skip=skip_frames)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, shape=(84, 84))
    env = NormalizeObservation(env)
    # RewardShaper removed - using reward shaping in training script instead to avoid double shaping
    env = FrameStack(env, num_stack=stack_frames)
    return env


if __name__ == "__main__":
    # Test the environment
    env = create_mario_env()
    obs = env.reset()
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Observation shape: {obs.shape}")

    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)
        if done:
            break

    env.close()
    print("Environment test successful!")
