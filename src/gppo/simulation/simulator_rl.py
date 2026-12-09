import logging
import traceback
from typing import Any, Dict, List, Optional

import gymnasium as gym
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes

from gppo.agents.agent import Agent
from gppo.agents.agentfactory import AgentFactory
from gppo.agents.sbadapter import StableBaselinesAdapter
from gppo.simulation.callbacks.abstractcallback import AbstractCallback
from gppo.simulation.callbacks.sbcallbackadapter import SB3CallbackAdapter
from gppo.simulation.envmanager import EnvManager
from gppo.simulation.simulatorldata import SimulatorRLData
from gppo.util.wandblogger import WandbLogger


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def resolve_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

class SimulatorRL:
    """High-level trainer supporting SB3 agents or custom agents."""

    def __init__(
        self,
        experiment_id: str,
        agent_id: str,
        env_manager: EnvManager,
        agent: Agent,
        num_episodes: Optional[int] = None,
        num_timesteps: Optional[int] = None,
        callbacks: Optional[List[AbstractCallback]] = None,
        save_model: bool = False,
        load_model: bool = False,
        device: Optional[str] = None,
        use_amp: bool = False,
    ):
        if (num_episodes is None) == (num_timesteps is None):
            raise ValueError(
                "Specify either num_episodes or num_timesteps, not both or neither."
            )
        
        self.experiment_id = experiment_id
        self.agent_id = agent_id
        self.env_manager = env_manager
        self.n_env = self.env_manager.n_envs
        self.env_id = env_manager.env_id
        self.agent = agent
        self.num_episodes = num_episodes
        self.num_timesteps = num_timesteps
        self.callbacks = callbacks or []
        self.save_model = save_model
        self.load_model = load_model
        self.device = resolve_device(device)
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self._already_trained = False

        if hasattr(self.agent, "to") and callable(self.agent.to):
            self.agent.to(self.device)

    def _call_callbacks(self, fn_name: str, *args, **kwargs) -> bool:
        return_value = True
        for cb in self.callbacks:
            ret = getattr(cb, fn_name)(*args, **kwargs)
            if ret is not None:
                return_value = return_value and bool(ret)
        return return_value

    def train(self, finalize: bool = True) -> Optional[Dict[str, float]]:
        self._call_callbacks("init_callback", data=SimulatorRLData(self))
        if isinstance(self.agent, StableBaselinesAdapter):
            self._train_sb3(finalize=finalize)
            return None
        return self._env_interaction(finalize=finalize)

    def evaluate(self, num_eval_episodes: int) -> Dict[str, float]:
        self._call_callbacks("init_callback", data=SimulatorRLData(self))
        self.agent.disable_training()
        try:
            return self._env_interaction(num_episodes=num_eval_episodes, finalize=False)
        finally:
            self.agent.enable_training()

    def _train_sb3(self, finalize: bool = True):
        sb_callbacks = []

        if self.num_episodes is not None:
            max_episodes = max(1, self.num_episodes // max(1, self.n_env))
            sb_callbacks.append(StopTrainingOnMaxEpisodes(
                max_episodes=max_episodes, verbose=0
            ))
            total_timesteps = int(1e12)
        else:
            assert self.num_timesteps is not None
            total_timesteps = self.num_timesteps

        for callback in self.callbacks:
            adapted = SB3CallbackAdapter(callback)
            adapted.finalize = finalize
            sb_callbacks.append(adapted)

        model = self.agent.stable_baselines_unwrapped()
        model.learn(
            total_timesteps=total_timesteps,
            callback=sb_callbacks,
            reset_num_timesteps=not self._already_trained,
        )
        self._already_trained = True

    def _to_tensor(self, arr: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            return arr.to(device=self.device, dtype=dtype)
        return torch.as_tensor(arr, device=self.device, dtype=dtype)

    def _prepare_obs_for_agent(self, obs: Any) -> torch.Tensor:
        if isinstance(obs, torch.Tensor):
            tensor = obs.detach().to(device=self.device, dtype=torch.float32)
        else:
            tensor = torch.as_tensor(np.asarray(obs), device=self.device, dtype=torch.float32)

        policy = getattr(self.agent, "policy", None)
        if policy is not None and hasattr(policy, "shared") and len(policy.shared) > 0:
            first_layer = policy.shared[0]
            if hasattr(first_layer, "in_features") and tensor.ndim >= 1:
                expected_in = int(first_layer.in_features)
                if tensor.shape[-1] < expected_in:
                    tensor = torch.nn.functional.pad(
                        tensor,
                        (0, expected_in - tensor.shape[-1]),
                        mode="constant",
                        value=0.0,
                    )
                elif tensor.shape[-1] > expected_in:
                    tensor = tensor[..., :expected_in]

        return tensor
    
    def _env_interaction(
        self,
        num_episodes: Optional[int] = None,
        num_timesteps: Optional[int] = None,
        finalize: bool = True
    ) -> Dict[str, float]:
        """
        Returns the mean and variance of episode returns.

        Stops when either num_episodes or num_timesteps limit is reached.
        """
        # Use instance variables if not provided
        if num_episodes is None and num_timesteps is None:
            num_episodes = self.num_episodes
            num_timesteps = self.num_timesteps

        stop_on_episodes = num_episodes is not None
        stop_on_timesteps = num_timesteps is not None

        logger.info(
            "[%s] Running loop: episodes=%s, timesteps=%s, device=%s",
            self.experiment_id,
            num_episodes,
            num_timesteps,
            self.device,
        )

        self._call_callbacks("on_training_start")
        n_env = self.n_env
        episodes_finished = 0
        timesteps_finished = 0
        episode_returns = []
        entropy_values = []

        try:
            obs = self.env_manager.reset()
            ep_return = torch.zeros(n_env, dtype=torch.float32, device=self.device)

            while True:
                if stop_on_episodes and episodes_finished >= num_episodes:
                    break
                if stop_on_timesteps and timesteps_finished >= num_timesteps:
                    break

                self._call_callbacks("on_rollout_start")
                with torch.inference_mode():
                    obs_tensor = self._prepare_obs_for_agent(obs)
                    actions = self.agent.choose_action(obs_tensor)

                action_np = (
                    actions.detach().cpu().numpy()
                    if isinstance(actions, torch.Tensor)
                    else np.asarray(actions)
                )
                action_space = getattr(getattr(self.env_manager, "vec_env", None), "single_action_space", None)
                if action_space is not None and hasattr(action_space, "shape") and len(action_space.shape) == 1:
                    expected_act_dim = int(action_space.shape[0])
                    if action_np.ndim >= 2 and action_np.shape[-1] != expected_act_dim:
                        if action_np.shape[-1] % expected_act_dim == 0:
                            action_np = action_np.reshape(action_np.shape[0], -1, expected_act_dim)[:, 0, :]
                        else:
                            action_np = action_np[..., :expected_act_dim]

                next_obs, rewards, dones, _ = self.env_manager.step(action_np)
                reward_tensor = self._to_tensor(rewards)
                ep_return += reward_tensor
                timesteps_finished += n_env

                for i in range(n_env):
                    if dones[i]:
                        episodes_finished += 1
                        episode_returns.append(float(ep_return[i].item()))
                        ep_return[i] = 0.0

                if not self._call_callbacks(
                    "on_step",
                    action=action_np,
                    reward=rewards,
                    next_obs=next_obs,
                    done=dones
                ):
                    break

                self.agent.store_transition(
                    obs, action_np, rewards, next_obs, dones)
                self.agent.update()

                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    learning_info = self.agent.learn() or {}

                if self.agent.full_buffer():
                    self._call_callbacks("on_rollout_end")

                if "entropy" in learning_info:
                    entropy_values.append(float(learning_info["entropy"]))

                self._call_callbacks("on_learn", learning_info=learning_info)
                obs = next_obs

        except (StopIteration, KeyboardInterrupt, SystemExit) as e:
            logger.info("[%s] Loop stopped: %s", self.experiment_id, type(e).__name__)
        except Exception as e:
            logger.error(
                "[%s] Training error: %s\n%s",
                self.experiment_id,
                e,
                traceback.format_exc(),
            )
            raise
        finally:
            if finalize:
                self._call_callbacks("on_training_end")
                self.env_manager.close()

        if not episode_returns:
            return {"mean_return": 0.0, "std_return": 0.0}

        return_tensor = torch.tensor(episode_returns, dtype=torch.float32)
        metrics: Dict[str, float] = {
            "mean_return": float(return_tensor.mean().item()),
            "std_return": float(return_tensor.std(unbiased=False).item()),
        }
        if entropy_values:
            ent_tensor = torch.tensor(entropy_values, dtype=torch.float32)
            metrics["mean_entropy"] = float(ent_tensor.mean().item())
            metrics["std_entropy"] = float(ent_tensor.std(unbiased=False).item())
        return metrics

@hydra.main(config_path="../../conf", config_name="config.yaml", version_base=None)
def main(cfg: DictConfig):
    """
    Entrypoint of program. See hydra configs.
    """
    logger.info(OmegaConf.to_yaml(cfg))
    wandb_logger = WandbLogger(enable=False)
    wandb_logger.start()

    info_env = gym.make(cfg.environment)
    try:
        env_manager = EnvManager(
            env_fn=lambda: gym.make(cfg.environment),
            n_envs=1,
            use_subproc=True,
            norm_obs=True,
        )
        agent_params = OmegaConf.to_container(cfg.agent.agent_params, resolve=True)
        agent = AgentFactory.create_agent(
            cfg.agent.agent_type,
            info_env,
            1,
            agent_params
        )
        sim = SimulatorRL(
            experiment_id=cfg.get("experiment_id","exp_0"),
            agent_id=cfg.agent.agent_type,
            env_manager=env_manager,
            agent=agent,
            num_episodes=cfg.num_episodes,
            device=cfg.get("device", None)
        )
        sim.train()
    finally:
        info_env.close()

if __name__ == '__main__':
    main()
