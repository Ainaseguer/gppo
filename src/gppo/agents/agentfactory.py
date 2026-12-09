from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple, Type, Union

import gymnasium as gym
import torch
from hydra._internal.utils import _locate
from stable_baselines3 import DQN, PPO

from gppo.agents.agent import Agent
from gppo.agents.clearagent import CLEARAgent
from gppo.agents.ddqnagent import DDQNAgent
from gppo.agents.dqnagent import DQNAgent
from gppo.agents.dqvagent import DQVAgent
from gppo.agents.dqvmax import DQVMaxAgent
from gppo.agents.gppoagent import GPPOAgent
from gppo.agents.ppoagent import PPOAgent
from gppo.agents.randomagent import RandomAgent
from gppo.agents.sbadapter import StableBaselinesAdapter
from gppo.util.resolve import resolve_optimizer_cls


class AgentFactory:
    """Factory for instantiating RL agents from configuration dictionaries."""

    Q_AGENT_TYPES: Dict[str, Tuple[Type[Agent], str]] = {
        "DQN": (DQNAgent, "DuelingDQNAgent"),
        "DDQN": (DDQNAgent, "DuelingDDQNAgent"),
        "DQV": (DQVAgent, "DuelingDQVAgent"),
        "DQV-Max": (DQVMaxAgent, "DQVMaxAgent"),
    }

    DGP_ARCHITECTURES: Dict[int, Dict[str, Any]] = {
        0: {
            "hidden_layers_config": [{"output_dims": 1, "mean_type": "linear"}],
            "policy_hidden_config": [{"output_dims": None, "mean_type": "constant"}],
            "value_hidden_config": [{"output_dims": None, "mean_type": "constant"}],
        },
        1: {
            "hidden_layers_config": [
                {"output_dims": 1, "mean_type": "linear"},
                {"output_dims": 1, "mean_type": "linear"},
            ],
            "policy_hidden_config": [{"output_dims": None, "mean_type": "constant"}],
            "value_hidden_config": [{"output_dims": None, "mean_type": "constant"}],
        },
        2: {
            "hidden_layers_config": [
                {"output_dims": 1, "mean_type": "linear"},
                {"output_dims": 1, "mean_type": "linear"},
            ],
            "policy_hidden_config": [
                {"output_dims": 1, "mean_type": "linear"},
                {"output_dims": None, "mean_type": "constant"},
            ],
            "value_hidden_config": [
                {"output_dims": 1, "mean_type": "linear"},
                {"output_dims": None, "mean_type": "constant"},
            ],
        },
        3: {
            "hidden_layers_config": [{"output_dims": "obs_dim", "mean_type": "linear"}],
            "policy_hidden_config": [{"output_dims": "obs_dim", "mean_type": "constant"}],
            "value_hidden_config": [{"output_dims": None, "mean_type": "constant"}],
        },
        4: {
            "hidden_layers_config": [{"output_dims": 1, "mean_type": "linear"}],
            "policy_hidden_config": [{"output_dims": "obs_dim", "mean_type": "constant"}],
            "value_hidden_config": [{"output_dims": None, "mean_type": "constant"}],
        },
        5: {
            "hidden_layers_config": [
                {"output_dims": "obs_dim", "mean_type": "linear"},
                {"output_dims": "obs_dim", "mean_type": "linear"},
            ],
            "policy_hidden_config": [
                {"output_dims": "obs_dim", "mean_type": "linear"},
                {"output_dims": "obs_dim", "mean_type": "constant"},
            ],
            "value_hidden_config": [
                {"output_dims": 1, "mean_type": "linear"},
                {"output_dims": None, "mean_type": "constant"},
            ],
        },
    }

    @staticmethod
    def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
        if isinstance(device, torch.device):
            return device
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _extract_spaces(env: Union[gym.Env, str]) -> Tuple[gym.Env, gym.Space, gym.Space]:
        resolved_env = gym.make(env) if isinstance(env, str) else env
        obs_space = (
            resolved_env.observation_space["state"]
            if isinstance(resolved_env.observation_space, gym.spaces.Dict)
            else resolved_env.observation_space
        )
        return resolved_env, obs_space, resolved_env.action_space

    @staticmethod
    def _action_dims(action_space: gym.Space) -> Tuple[int, ...]:
        if hasattr(action_space, "n"):
            return (int(action_space.n),)
        return tuple(action_space.shape)

    @staticmethod
    def _resolve_custom_feature_extractor(params: Dict[str, Any]) -> None:
        policy_kwargs = params.pop("policy_kwargs", {}) or {}
        if "features_extractor_class" in policy_kwargs:
            extractor_cls = policy_kwargs["features_extractor_class"]
            if isinstance(extractor_cls, dict):
                extractor_cls = _locate(extractor_cls["_target_"])
            params["features_extractor_class"] = extractor_cls
            params["features_extractor_kwargs"] = copy.deepcopy(
                policy_kwargs.get("features_extractor_kwargs", {})
            )

    @staticmethod
    def _resolve_sb3_feature_extractor(params: Dict[str, Any]) -> None:
        policy_kwargs = params.get("policy_kwargs")
        if isinstance(policy_kwargs, dict) and "features_extractor_class" in policy_kwargs:
            extractor_cls = policy_kwargs["features_extractor_class"]
            if isinstance(extractor_cls, dict):
                policy_kwargs["features_extractor_class"] = _locate(extractor_cls["_target_"])

    @staticmethod
    def _apply_optimizer_cfg(
        params: Dict[str, Any],
        optimizer_cfg: Optional[Dict[str, Any]],
        *,
        for_sb3: bool = False,
    ) -> None:
        if not optimizer_cfg:
            return
        if not for_sb3:
            params["optimizer_cfg"] = copy.deepcopy(optimizer_cfg)
            return

        opt_cls, kwargs = resolve_optimizer_cls(optimizer_cfg)
        kwargs.pop("lr", None)
        policy_kwargs = dict(params.get("policy_kwargs") or {})
        policy_kwargs.update({
            "optimizer_class": opt_cls,
            "optimizer_kwargs": kwargs,
        })
        params["policy_kwargs"] = policy_kwargs

    @classmethod
    def _resolve_dgp_architecture(cls, arch_choice: int, obs_dim: int) -> Dict[str, Any]:
        arch_template = cls.DGP_ARCHITECTURES.get(arch_choice)
        if arch_template is None:
            raise ValueError(f"Invalid architecture_choice {arch_choice} for GPPOAgent.")

        resolved = copy.deepcopy(arch_template)
        for section in (
            "hidden_layers_config",
            "policy_hidden_config",
            "value_hidden_config",
        ):
            for layer_cfg in resolved.get(section, []):
                if layer_cfg.get("output_dims") == "obs_dim":
                    layer_cfg["output_dims"] = obs_dim
        return resolved

    @classmethod
    def create_agent(
        cls,
        agent_type: str,
        env: Union[gym.Env, str],
        n_envs: int,
        agent_params: Dict[str, Any],
        optimizer_cfg: Optional[Dict[str, Any]] = None,
        load_model: bool = False,
        model_path: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Agent:
        """Create and optionally load an RL agent of the requested type."""
        resolved_env, obs_space, action_space = cls._extract_spaces(env)
        target_device = cls.resolve_device(device if device is not None else agent_params.get("device"))

        params = copy.deepcopy(agent_params)
        params["device"] = target_device

        if agent_type in cls.Q_AGENT_TYPES:
            base_cls, dueling_name = cls.Q_AGENT_TYPES[agent_type]
            use_dueling = bool(params.get("dueling_architecture", False))
            agent_cls = type(dueling_name, (base_cls,), {}) if use_dueling else base_cls
            agent: Agent = agent_cls(**params)

        elif agent_type == "CLEAR":
            params.update({
                "state_dimensions": tuple(obs_space.shape),
                "action_dimensions": cls._action_dims(action_space),
                "discrete": params.pop("discrete", hasattr(action_space, "n")),
                "n_envs": n_envs,
            })
            cls._resolve_custom_feature_extractor(params)
            cls._apply_optimizer_cfg(params, optimizer_cfg, for_sb3=False)
            agent = CLEARAgent(**params)

        elif agent_type == "PPO":
            params.update({
                "state_dimensions": tuple(obs_space.shape),
                "action_dimensions": cls._action_dims(action_space),
                "discrete": params.pop("discrete", hasattr(action_space, "n")),
                "n_envs": n_envs,
            })
            cls._resolve_custom_feature_extractor(params)
            cls._apply_optimizer_cfg(params, optimizer_cfg, for_sb3=False)
            agent = PPOAgent(**params)

        elif agent_type == "GPPO":
            obs_dim = int(obs_space.shape[0]) if len(obs_space.shape) > 0 else 1
            params.update({
                "state_dimensions": tuple(obs_space.shape),
                "action_dimensions": tuple(action_space.shape),
                "n_envs": n_envs,
            })
            arch_choice = params.pop("architecture_choice", None)
            if arch_choice is not None:
                params.update(cls._resolve_dgp_architecture(int(arch_choice), obs_dim))
            cls._apply_optimizer_cfg(params, optimizer_cfg, for_sb3=False)
            agent = GPPOAgent(**params)

        elif agent_type == "SB_PPO":
            params["env"] = resolved_env
            cls._resolve_sb3_feature_extractor(params)
            cls._apply_optimizer_cfg(params, optimizer_cfg, for_sb3=True)
            agent = StableBaselinesAdapter(PPO(**params))

        elif agent_type == "SB_DQN":
            params["env"] = resolved_env
            cls._resolve_sb3_feature_extractor(params)
            cls._apply_optimizer_cfg(params, optimizer_cfg, for_sb3=True)
            agent = StableBaselinesAdapter(DQN(**params))

        elif agent_type == "RANDOM":
            agent = RandomAgent(action_space)

        else:
            raise ValueError(f"Invalid agent type: {agent_type!r}")

        if hasattr(agent, "to") and callable(agent.to):
            agent.to(target_device)

        if load_model:
            if not model_path:
                raise ValueError("model_path must be provided when load_model=True.")
            if not hasattr(agent, "load") or not callable(agent.load):
                raise AttributeError(f"Agent of type {agent_type!r} does not support .load().")
            agent.load(model_path)

        return agent