from __future__ import annotations

import logging
from functools import partial
from typing import Any, Callable, List, Optional, Sequence, Tuple, Dict

import gymnasium as gym
from gymnasium.wrappers.vector import (
    NormalizeObservation,
    NormalizeReward,
)
from gymnasium.wrappers import FrameStackObservation
import numpy as np
import torch

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def resolve_device(device: Optional[str | torch.device] = None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EnvManager:
    """Create and manage vectorized environments with optional normalization.

    Parameters
    ----------
    env_fns:
        Sequence of callables that return a fresh gym.Env when called. Usually
        created with a lambda: ``[lambda: make_env(i) for i in range(n_envs)]``.
    n_envs:
        If env_fns is None, env_fn is duplicated n_envs times.
    use_subproc:
        If True and SubprocVecEnv is available, use SubprocVecEnv. Otherwise use DummyVecEnv.
    norm_obs, norm_reward:
        Whether to wrap with VecNormalize (if available).
    """

    def __init__(
        self,
        env_id: str,
        training: bool = True,
        env_fns: Optional[Sequence[Callable[[], Any]]] = None,
        env_fn: Optional[Callable[[], Any]] = None,
        n_envs: int = 1,
        use_subproc: bool = True,
        use_direct: bool = False,
        frame_stack: bool = False,
        n_stack: int  = 4,
        norm_obs: bool = False,
        clip_obs: float = 10.0,
        epsilon: float = 1e-8,
        gamma: float = 0.99,
        norm_reward: bool = False,
        as_tensor: bool = True,
        device: Optional[str | torch.device] = None,
    ) -> None:

        self.env_id = env_id
        self.training = training
        self.n_envs = len(env_fns) if env_fns is not None else n_envs
        self.use_subproc = use_subproc
        self.use_direct = use_direct
        self.frame_stack = frame_stack
        self.n_stack = n_stack
        self.norm_obs = norm_obs
        self.clip_obs = clip_obs
        self.epsilon = epsilon
        self.gamma = gamma
        self.norm_reward = norm_reward
        self.as_tensor = as_tensor
        self.device = resolve_device(device)

        if env_fns is not None:
            self.env_fns: List[Callable[[], gym.Env]] = list(env_fns)
        elif env_fn is not None:
            self.env_fns = [partial(env_fn) for _ in range(self.n_envs)]
        else:
            self.env_fns = [partial(gym.make, env_id) for _ in range(self.n_envs)]

        self.vec_env: Any = None
        self._obs_wrapper: Optional[NormalizeObservation] = None
        self._reward_wrapper: Optional[NormalizeReward] = None
        self._create_vec_env()
        self.set_training(training)

    def _create_vec_env(self) -> None:
        if self.use_direct:
            logger.info("Creating direct single env (%s)", self.env_id)
            self.vec_env = self.env_fns[0]()
            return

        vectorization_mode = "async" if (self.use_subproc and self.n_envs > 1) else "sync"
        logger.info(
            "Creating Gymnasium vector env (%s, n_envs=%d, mode=%s)",
            self.env_id,
            self.n_envs,
            vectorization_mode,
        )
        env_wrappers = (
            [partial(FrameStackObservation, stack_size=self.n_stack)]
            if self.frame_stack
            else None
        )
        self.vec_env = gym.make_vec(
            self.env_id,
            num_envs=self.n_envs,
            vectorization_mode=vectorization_mode,
            wrappers=env_wrappers,
        )

        if self.norm_obs:
            self._obs_wrapper = NormalizeObservation(self.vec_env, epsilon=self.epsilon)
            self.vec_env = self._obs_wrapper

        if self.norm_reward:
            self._reward_wrapper = NormalizeReward(
                self.vec_env, gamma=self.gamma, epsilon=self.epsilon
            )
            self.vec_env = self._reward_wrapper

    def set_training(self, training: bool) -> None:
        """Freeze or unfreeze running normalization statistics."""
        self.training = training
        if self._obs_wrapper is not None:
            self._obs_wrapper.update_running_mean = training
        if self._reward_wrapper is not None:
            self._reward_wrapper.update_running_mean = training

    def _flatten_tensor(self, tensor: Any):
        if self.frame_stack and tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)
        return tensor
    
    def _to_device_tensor(self, value: Any, dtype: torch.dtype):
        value = self._flatten_tensor(value)
        if not self.as_tensor:
            return value
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=dtype)
        return torch.as_tensor(np.asarray(value), device=self.device, dtype=dtype)

    def reset(self, **kwargs) -> Any:
        obs, _ = self.vec_env.reset(**kwargs)
        return self._to_device_tensor(obs, torch.float32)

    def step(self, actions: Any) -> Tuple[Any, Any, Any, List[Dict[str, Any]]]:
        if isinstance(actions, torch.Tensor):
            action_input = actions.detach().cpu().numpy()
        else:
            action_input = np.asarray(actions)

        if self.use_direct:
            if self.n_envs == 1 and np.ndim(action_input) > self.vec_env.action_space.shape.__len__():
                action_input = action_input[0]
            obs, reward, terminated, truncated, info = self.vec_env.step(action_input)
            done = bool(terminated or truncated)
            return (
                self._to_device_tensor(obs, torch.float32),
                self._to_device_tensor(np.asarray([reward], dtype=np.float32), torch.float32),
                self._to_device_tensor(np.asarray([done], dtype=bool), torch.bool),
                [info],
            )

        obs, rewards, terminated, truncated, infos = self.vec_env.step(action_input)
        dones = np.logical_or(terminated, truncated)
        info_list = infos if isinstance(infos, list) else [infos]
        return (
            self._to_device_tensor(obs, torch.float32),
            self._to_device_tensor(rewards, torch.float32),
            self._to_device_tensor(dones, torch.bool),
            info_list,
        )

    def close(self) -> None:
        self.vec_env.close()

    def render(self, **kwargs) -> None:
        # Delegate rendering to first env if supported
        return self.vec_env.render(**kwargs)


def make_env():
    return gym.make("CartPole-v1")  # simple test environment


def test_env_manager() -> None:
    manager = EnvManager(
        env_id="CartPole-v1",
        n_envs=3,
        use_subproc=True,
        norm_obs=True,
        as_tensor=True,
    )
    try:
        obs = manager.reset()
        print("Reset tensor shape & device:", obs.shape, obs.device)

        actions = torch.randint(0, 2, (3,))
        next_obs, rewards, dones, _infos = manager.step(actions)
        print("Step obs shape:", next_obs.shape, "rewards:", rewards, "dones:", dones)
    finally:
        manager.close()

if __name__ == "__main__":
    test_env_manager()
