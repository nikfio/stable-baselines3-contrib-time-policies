from typing import Any, Optional
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.preprocessing import get_obs_shape

AUTO_GPU_VRAM_SAFETY_MARGIN_BYTES = 8 * (1024 ** 3)


class RecurrentReplayBuffer(ReplayBuffer):
    """
    Replay buffer for recurrent off-policy algorithms (DRQN/DDRQN).
    It samples sequence segments of length `sequence_length`.
    Supports both `spaces.Box` and `spaces.Dict` observations, optional
    `float16` storage compression for 3D market tensors, and `action_masks`
    storage for masked Double-DQN target calculation.
    """
    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        device: th.device | str = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        sequence_length: int = 16,
        storage_dtype: str = "float32",
        buffer_device: th.device | str = "cpu",
        use_tensor_storage: Optional[bool] = None,
        vram_headroom_bytes: Optional[int] = None,
    ):
        self.is_dict_obs = isinstance(observation_space, spaces.Dict)
        self.storage_dtype_str = str(storage_dtype).lower()
        self.market_np_dtype = (
            np.float16
            if self.storage_dtype_str in ("float16", "fp16")
            else np.float32
        )
        self.market_th_dtype = (
            th.float16
            if self.storage_dtype_str in ("float16", "fp16")
            else th.float32
        )

        # Pass a tiny 1-byte dummy Box to super().__init__ when using Dict, float16,
        # or non-CPU tensor storage to avoid redundant multi-GB float32 CPU allocations.
        req_dev_str = str(buffer_device).strip().lower()
        use_dummy_space = (
            self.is_dict_obs
            or self.market_np_dtype == np.float16
            or req_dev_str != "cpu"
            or bool(use_tensor_storage)
        )
        dummy_space = (
            spaces.Box(low=0, high=1, shape=(1,), dtype=np.uint8)
            if use_dummy_space
            else observation_space
        )
        effective_handle_timeout = False if optimize_memory_usage else handle_timeout_termination
        super().__init__(
            buffer_size,
            dummy_space,
            action_space,
            device,
            n_envs,
            optimize_memory_usage,
            effective_handle_timeout,
        )
        self.observation_space = observation_space
        self.obs_shape = get_obs_shape(observation_space)
        self.sequence_length = sequence_length
        self.n_actions = int(action_space.n) if isinstance(action_space, spaces.Discrete) else 1
        self.requested_buffer_device = req_dev_str
        self.vram_headroom_bytes = (
            max(AUTO_GPU_VRAM_SAFETY_MARGIN_BYTES, int(vram_headroom_bytes))
            if vram_headroom_bytes is not None
            else AUTO_GPU_VRAM_SAFETY_MARGIN_BYTES
        )
        self.buffer_device = self._resolve_buffer_device(buffer_device)
        self.use_tensor_storage = (
            bool(use_tensor_storage)
            if use_tensor_storage is not None
            else (self.buffer_device.type != "cpu")
        )
        self._allocate_storage()
        self._prev_dones = np.ones((self.n_envs,), dtype=np.float32)

    def _estimate_buffer_bytes(self) -> int:
        market_bytes = 2 if self.market_np_dtype == np.float16 else 4
        if self.is_dict_obs:
            assert isinstance(self.obs_shape, dict)
            obs_elem_bytes = sum(
                int(np.prod(shape)) * (market_bytes if len(shape) >= 3 else 4)
                for shape in self.obs_shape.values()
            )
        else:
            assert isinstance(self.obs_shape, tuple)
            obs_elem_bytes = int(np.prod(self.obs_shape)) * market_bytes
        obs_copies = 1 if self.optimize_memory_usage else 2
        total_slots = self.buffer_size * self.n_envs
        meta_bytes = total_slots * (4 * (self.action_dim + 4) + self.n_actions)
        return total_slots * obs_elem_bytes * obs_copies + meta_bytes

    def _resolve_buffer_device(self, buffer_device: th.device | str) -> th.device:
        if isinstance(buffer_device, th.device):
            if buffer_device.type == "cuda" and not th.cuda.is_available():
                raise RuntimeError("buffer_device='cuda' requested but CUDA is not available.")
            return buffer_device

        req = str(buffer_device).strip().lower()
        if req in ("", "cpu"):
            return th.device("cpu")
        if req == "auto":
            if self.device.type == "cuda" and th.cuda.is_available():
                try:
                    free_vram, _ = th.cuda.mem_get_info(self.device)
                except Exception:
                    free_vram = 0
                required = self._estimate_buffer_bytes() + self.vram_headroom_bytes
                if free_vram >= required:
                    return self.device
            return th.device("cpu")
        resolved = th.device(req)
        if resolved.type == "cuda" and not th.cuda.is_available():
            raise RuntimeError(f"buffer_device={buffer_device!r} requested but CUDA is not available.")
        return resolved

    def _allocate_storage(self) -> None:
        if self.use_tensor_storage:
            dev = self.buffer_device
            if self.is_dict_obs:
                assert isinstance(self.obs_shape, dict)
                self.observations: Any = {
                    key: th.zeros(
                        (self.buffer_size, self.n_envs, *shape),
                        dtype=(self.market_th_dtype if len(shape) >= 3 else th.float32),
                        device=dev,
                    )
                    for key, shape in self.obs_shape.items()
                }
                if self.optimize_memory_usage:
                    self.next_observations: Any = None
                else:
                    self.next_observations = {
                        key: th.zeros(
                            (self.buffer_size, self.n_envs, *shape),
                            dtype=(self.market_th_dtype if len(shape) >= 3 else th.float32),
                            device=dev,
                        )
                        for key, shape in self.obs_shape.items()
                    }
            else:
                assert isinstance(self.obs_shape, tuple)
                self.observations = th.zeros(
                    (self.buffer_size, self.n_envs, *self.obs_shape),
                    dtype=self.market_th_dtype,
                    device=dev,
                )
                if self.optimize_memory_usage:
                    self.next_observations = None
                else:
                    self.next_observations = th.zeros(
                        (self.buffer_size, self.n_envs, *self.obs_shape),
                        dtype=self.market_th_dtype,
                        device=dev,
                    )

            action_th_dtype = th.as_tensor(np.zeros((1,), dtype=self.action_space.dtype)).dtype
            self.actions = th.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=action_th_dtype, device=dev)
            self.rewards = th.zeros((self.buffer_size, self.n_envs), dtype=th.float32, device=dev)
            self.dones = th.zeros((self.buffer_size, self.n_envs), dtype=th.float32, device=dev)
            self.timeouts = th.zeros((self.buffer_size, self.n_envs), dtype=th.float32, device=dev)
            self.episode_starts = th.zeros((self.buffer_size, self.n_envs), dtype=th.float32, device=dev)
            self.next_action_masks = th.ones(
                (self.buffer_size, self.n_envs, self.n_actions), dtype=th.bool, device=dev
            )
            return

        if self.is_dict_obs:
            assert isinstance(self.obs_shape, dict)
            self.observations = {
                key: np.zeros(
                    (self.buffer_size, self.n_envs, *shape),
                    dtype=(self.market_np_dtype if len(shape) >= 3 else np.float32),
                )
                for key, shape in self.obs_shape.items()
            }
            if self.optimize_memory_usage:
                self.next_observations = None
            else:
                self.next_observations = {
                    key: np.zeros(
                        (self.buffer_size, self.n_envs, *shape),
                        dtype=(self.market_np_dtype if len(shape) >= 3 else np.float32),
                    )
                    for key, shape in self.obs_shape.items()
                }
        elif self.market_np_dtype == np.float16 or self.observations.shape[2:] != self.obs_shape:
            assert isinstance(self.obs_shape, tuple)
            self.observations = np.zeros(
                (self.buffer_size, self.n_envs, *self.obs_shape),
                dtype=self.market_np_dtype,
            )
            if self.optimize_memory_usage:
                self.next_observations = None
            else:
                self.next_observations = np.zeros(
                    (self.buffer_size, self.n_envs, *self.obs_shape),
                    dtype=self.market_np_dtype,
                )

        # Array to store whether the transition is the start of an episode
        self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        # Action masks for next_observations (used in Double-DQN argmax target)
        self.next_action_masks = np.ones(
            (self.buffer_size, self.n_envs, self.n_actions), dtype=bool
        )

    def to(self, target_device: th.device | str) -> "RecurrentReplayBuffer":
        """Move replay buffer storage onto target_device ('auto', 'cpu', or 'cuda')."""
        resolved = self._resolve_buffer_device(target_device)
        if resolved.type == "cpu":
            if self.use_tensor_storage:
                if self.is_dict_obs:
                    self.observations = {k: v.detach().cpu().numpy() for k, v in self.observations.items()}
                    if self.next_observations is not None:
                        self.next_observations = {
                            k: v.detach().cpu().numpy() for k, v in self.next_observations.items()
                        }
                else:
                    self.observations = self.observations.detach().cpu().numpy()
                    if self.next_observations is not None:
                        self.next_observations = self.next_observations.detach().cpu().numpy()
                self.actions = self.actions.detach().cpu().numpy()
                self.rewards = self.rewards.detach().cpu().numpy()
                self.dones = self.dones.detach().cpu().numpy()
                self.timeouts = self.timeouts.detach().cpu().numpy()
                self.episode_starts = self.episode_starts.detach().cpu().numpy()
                self.next_action_masks = self.next_action_masks.detach().cpu().numpy()
            self.buffer_device = resolved
            self.use_tensor_storage = False
            return self

        if self.is_dict_obs:
            self.observations = {
                k: th.as_tensor(v).to(resolved) for k, v in self.observations.items()
            }
            if self.next_observations is not None:
                self.next_observations = {
                    k: th.as_tensor(v).to(resolved) for k, v in self.next_observations.items()
                }
        else:
            self.observations = th.as_tensor(self.observations).to(resolved)
            if self.next_observations is not None:
                self.next_observations = th.as_tensor(self.next_observations).to(resolved)
        self.actions = th.as_tensor(self.actions).to(resolved)
        self.rewards = th.as_tensor(self.rewards).to(resolved)
        self.dones = th.as_tensor(self.dones).to(resolved)
        self.timeouts = th.as_tensor(self.timeouts).to(resolved)
        self.episode_starts = th.as_tensor(self.episode_starts).to(resolved)
        self.next_action_masks = th.as_tensor(self.next_action_masks, dtype=th.bool).to(resolved)
        self.buffer_device = resolved
        self.use_tensor_storage = True
        return self

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if state.get("use_tensor_storage"):
            if state.get("is_dict_obs"):
                state["observations"] = {k: v.detach().cpu() for k, v in state["observations"].items()}
                if state.get("next_observations") is not None:
                    state["next_observations"] = {
                        k: v.detach().cpu() for k, v in state["next_observations"].items()
                    }
            else:
                state["observations"] = state["observations"].detach().cpu()
                if state.get("next_observations") is not None:
                    state["next_observations"] = state["next_observations"].detach().cpu()
            for field in ("actions", "rewards", "dones", "timeouts", "episode_starts", "next_action_masks"):
                if isinstance(state.get(field), th.Tensor):
                    state[field] = state[field].detach().cpu()
            state["buffer_device"] = th.device("cpu")
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def reset(self) -> None:
        super().reset()
        self._allocate_storage()
        self._prev_dones = np.ones((self.n_envs,), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray | dict[str, np.ndarray],
        next_obs: np.ndarray | dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        pos = self.pos
        if self.use_tensor_storage:
            dev = self.buffer_device
            if self.is_dict_obs:
                assert isinstance(obs, dict) and isinstance(next_obs, dict)
                for key in self.observations:
                    target_dtype = self.observations[key].dtype
                    self.observations[key][pos] = th.as_tensor(
                        np.asarray(obs[key]), dtype=target_dtype
                    ).to(dev, non_blocking=True)
                    next_tensor = th.as_tensor(
                        np.asarray(next_obs[key]), dtype=target_dtype
                    ).to(dev, non_blocking=True)
                    if self.optimize_memory_usage:
                        self.observations[key][(pos + 1) % self.buffer_size] = next_tensor
                    else:
                        self.next_observations[key][pos] = next_tensor
            else:
                target_dtype = self.observations.dtype
                self.observations[pos] = th.as_tensor(
                    np.asarray(obs), dtype=target_dtype
                ).to(dev, non_blocking=True)
                next_tensor = th.as_tensor(
                    np.asarray(next_obs), dtype=target_dtype
                ).to(dev, non_blocking=True)
                if self.optimize_memory_usage:
                    self.observations[(pos + 1) % self.buffer_size] = next_tensor
                else:
                    self.next_observations[pos] = next_tensor

            action_arr = np.asarray(action).reshape((self.n_envs, self.action_dim))
            self.actions[pos] = th.as_tensor(action_arr, dtype=self.actions.dtype).to(dev, non_blocking=True)
            self.rewards[pos] = th.as_tensor(np.asarray(reward), dtype=th.float32).to(dev, non_blocking=True)
            self.dones[pos] = th.as_tensor(np.asarray(done), dtype=th.float32).to(dev, non_blocking=True)
            if self.handle_timeout_termination:
                timeouts_arr = np.array(
                    [info.get("TimeLimit.truncated", False) for info in infos], dtype=np.float32
                )
                self.timeouts[pos] = th.as_tensor(timeouts_arr, dtype=th.float32).to(dev, non_blocking=True)
            self.pos += 1
            if self.pos == self.buffer_size:
                self.full = True
                self.pos = 0

            self.episode_starts[pos] = th.as_tensor(self._prev_dones, dtype=th.float32).to(dev, non_blocking=True)
            self._prev_dones = np.array(done, dtype=np.float32)

            masks_row = np.ones((self.n_envs, self.n_actions), dtype=bool)
            if infos:
                for env_idx, info in enumerate(infos):
                    if isinstance(info, dict) and "action_mask" in info:
                        mask = np.asarray(info["action_mask"], dtype=bool).reshape(-1)
                        if mask.shape[0] == self.n_actions:
                            masks_row[env_idx] = mask
            self.next_action_masks[pos] = th.as_tensor(masks_row, dtype=th.bool).to(dev, non_blocking=True)
            return

        if self.is_dict_obs:
            assert isinstance(obs, dict) and isinstance(next_obs, dict)
            for key in self.observations:
                target_dtype = self.observations[key].dtype
                self.observations[key][pos] = np.asarray(obs[key], dtype=target_dtype)
                if self.optimize_memory_usage:
                    self.observations[key][(pos + 1) % self.buffer_size] = np.asarray(
                        next_obs[key], dtype=target_dtype
                    )
                else:
                    self.next_observations[key][pos] = np.asarray(
                        next_obs[key], dtype=target_dtype
                    )
            action = action.reshape((self.n_envs, self.action_dim))
            self.actions[pos] = np.array(action)
            self.rewards[pos] = np.array(reward)
            self.dones[pos] = np.array(done)
            if self.handle_timeout_termination:
                self.timeouts[pos] = np.array(
                    [info.get("TimeLimit.truncated", False) for info in infos]
                )
            self.pos += 1
            if self.pos == self.buffer_size:
                self.full = True
                self.pos = 0
        else:
            super().add(obs, next_obs, action, reward, done, infos)

        self.episode_starts[pos] = self._prev_dones
        self._prev_dones = np.array(done, dtype=np.float32)

        if infos:
            for env_idx, info in enumerate(infos):
                if isinstance(info, dict) and "action_mask" in info:
                    mask = np.asarray(info["action_mask"], dtype=bool).reshape(-1)
                    if mask.shape[0] == self.n_actions:
                        self.next_action_masks[pos, env_idx] = mask
                    else:
                        self.next_action_masks[pos, env_idx] = True
                else:
                    self.next_action_masks[pos, env_idx] = True

    def sample(self, batch_size: int, env: Any = None) -> dict[str, Any]:
        """
        Sample a batch of sequence segments of length `self.sequence_length`.
        """
        max_idx = self.buffer_size if self.full else self.pos
        if max_idx <= self.sequence_length:
            raise ValueError(
                f"Not enough transitions in replay buffer to sample sequences of length {self.sequence_length}."
            )

        start_indices: list[int] = []
        env_indices: list[int] = []
        while len(start_indices) < batch_size:
            idx = int(np.random.randint(0, max_idx - self.sequence_length))
            if self.full:
                seq_indices = (idx + np.arange(self.sequence_length)) % self.buffer_size
                if self.pos in seq_indices:
                    continue
            start_indices.append(idx)
            env_indices.append(int(np.random.randint(0, self.n_envs)))

        return self._get_samples(np.array(start_indices, dtype=np.int64), np.array(env_indices, dtype=np.int64))

    def _get_samples(self, start_indices: np.ndarray, env_indices: np.ndarray) -> dict[str, Any]:
        seq_len = self.sequence_length

        # Time indices of shape (batch_size, seq_len)
        time_indices = (start_indices[:, None] + np.arange(seq_len)) % self.buffer_size
        # Env indices of shape (batch_size, 1) to broadcast across time
        env_inds = env_indices[:, None]

        if self.use_tensor_storage:
            dev = self.buffer_device
            time_idx_t = th.as_tensor(time_indices, dtype=th.long, device=dev)
            env_idx_t = th.as_tensor(env_inds, dtype=th.long, device=dev)

            actions_seq = self.actions[time_idx_t, env_idx_t].to(self.device)
            rewards_seq = self.rewards[time_idx_t, env_idx_t].to(self.device)
            dones_seq = self.dones[time_idx_t, env_idx_t].to(self.device)
            episode_starts_seq = self.episode_starts[time_idx_t, env_idx_t].to(self.device)
            next_masks_seq = self.next_action_masks[time_idx_t, env_idx_t].to(self.device)

            if self.is_dict_obs:
                assert isinstance(self.obs_shape, dict)
                obs_torch: dict[str, th.Tensor] = {}
                next_obs_torch: dict[str, th.Tensor] = {}
                for key in self.obs_shape:
                    obs_torch[key] = self.observations[key][time_idx_t, env_idx_t].to(self.device).float()
                    if self.optimize_memory_usage:
                        next_time_idx_t = (time_idx_t + 1) % self.buffer_size
                        next_obs_torch[key] = (
                            self.observations[key][next_time_idx_t, env_idx_t].to(self.device).float()
                        )
                    else:
                        next_obs_torch[key] = (
                            self.next_observations[key][time_idx_t, env_idx_t].to(self.device).float()
                        )
            else:
                assert isinstance(self.obs_shape, tuple)
                obs_torch = self.observations[time_idx_t, env_idx_t].to(self.device).float()
                if self.optimize_memory_usage:
                    next_time_idx_t = (time_idx_t + 1) % self.buffer_size
                    next_obs_torch = self.observations[next_time_idx_t, env_idx_t].to(self.device).float()
                else:
                    next_obs_torch = self.next_observations[time_idx_t, env_idx_t].to(self.device).float()

            return dict(
                observations=obs_torch,
                next_observations=next_obs_torch,
                actions=actions_seq,
                rewards=rewards_seq.unsqueeze(-1),
                dones=dones_seq.unsqueeze(-1),
                episode_starts=episode_starts_seq.unsqueeze(-1),
                next_action_masks=next_masks_seq.bool(),
            )

        actions_seq = self.actions[time_indices, env_inds]
        rewards_seq = self.rewards[time_indices, env_inds]
        dones_seq = self.dones[time_indices, env_inds]
        episode_starts_seq = self.episode_starts[time_indices, env_inds]
        next_masks_seq = self.next_action_masks[time_indices, env_inds]

        if self.is_dict_obs:
            assert isinstance(self.obs_shape, dict)
            obs_torch: dict[str, th.Tensor] = {}
            next_obs_torch: dict[str, th.Tensor] = {}
            for key in self.obs_shape:
                obs_torch[key] = self.to_torch(self.observations[key][time_indices, env_inds]).float()
                if self.optimize_memory_usage:
                    next_time_indices = (time_indices + 1) % self.buffer_size
                    next_obs_torch[key] = self.to_torch(
                        self.observations[key][next_time_indices, env_inds]
                    ).float()
                else:
                    next_obs_torch[key] = self.to_torch(
                        self.next_observations[key][time_indices, env_inds]
                    ).float()
        else:
            assert isinstance(self.obs_shape, tuple)
            obs_torch = self.to_torch(self.observations[time_indices, env_inds]).float()
            if self.optimize_memory_usage:
                next_time_indices = (time_indices + 1) % self.buffer_size
                next_obs_torch = self.to_torch(
                    self.observations[next_time_indices, env_inds]
                ).float()
            else:
                next_obs_torch = self.to_torch(
                    self.next_observations[time_indices, env_inds]
                ).float()

        return dict(
            observations=obs_torch,
            next_observations=next_obs_torch,
            actions=self.to_torch(actions_seq),
            rewards=self.to_torch(rewards_seq).unsqueeze(-1),
            dones=self.to_torch(dones_seq).unsqueeze(-1),
            episode_starts=self.to_torch(episode_starts_seq).unsqueeze(-1),
            next_action_masks=self.to_torch(next_masks_seq).bool(),
        )
