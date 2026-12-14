import os
import pickle
import tempfile
import unittest
from unittest.mock import patch
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pytest
import torch as th
from sb3_contrib import DDRQN
from sb3_contrib.ddrqn.buffers import RecurrentReplayBuffer
from sb3_contrib.ddrqn.policies import (
    CausalCnnLstmDdrqnPolicy,
    MultiScaleTimeframeExtractor,
    TimeCnnLstmDdrqnPolicy,
)


class Dummy3DEnv(gym.Env):
    """
    Dummy environment with a 3D observation space (horizon, candles, features)
    and discrete actions.
    """
    def __init__(self):
        super().__init__()
        # 3D observation shape: e.g., (4, 5, 3)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4, 5, 3), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self._step = 0
        self.max_steps = 10

    def reset(self, *, seed=None, options=None):
        self._step = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self._step += 1
        obs = self.observation_space.sample()
        reward = 1.0 if action == 1 else 0.0
        terminated = self._step >= self.max_steps
        truncated = False
        return obs, reward, terminated, truncated, {}


def test_ddrqn_training_and_save_load():
    env = Dummy3DEnv()

    # 1. Initialize DDRQN model
    model = DDRQN(
        policy="TimeCnnLstmDdrqnPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=1000,
        learning_starts=20,
        batch_size=4,
        tau=0.05,
        gamma=0.99,
        train_freq=2,
        gradient_steps=1,
        target_update_interval=50,
        sequence_length=4,
        burn_in_steps=2,
        seed=42,
    )

    # Verify the layers and initial exploration schedules
    assert hasattr(model.policy, "q_net")
    assert hasattr(model.policy, "q_net_target")
    assert model.exploration_temp > 0.0
    assert model.exploration_rate > 0.0

    # 2. Train the model for a few steps
    model.learn(total_timesteps=40)

    # 3. Test saving the model
    model.save("test_ddrqn_model")

    # 4. Test loading the model
    loaded_model = DDRQN.load("test_ddrqn_model", env=env)
    assert loaded_model.sequence_length == 4
    assert loaded_model.burn_in_steps == 2

    # 5. Run prediction
    obs, _ = env.reset()
    action, state = loaded_model.predict(obs, deterministic=True)
    assert action is not None
    assert state is not None
    assert len(state) == 2  # LSTM (h, c)
    assert state[0].shape == (1, 1, model.policy.lstm_hidden_size)

    # Clean up file
    if os.path.exists("test_ddrqn_model.zip"):
        os.remove("test_ddrqn_model.zip")


def test_ddrqn_boltzmann_nan_and_zero_temp_resilience():
    """
    Verify that TimeCnnLstmDdrqnPolicy.predict and DDRQN.train gracefully
    handle zero/negative temperatures, NaN/Inf Q-values, and non-finite
    gradients without raising RuntimeError or corrupting weights.
    """
    env = Dummy3DEnv()
    model = DDRQN(
        policy=TimeCnnLstmDdrqnPolicy,
        env=env,
        learning_rate=1e-3,
        buffer_size=200,
        learning_starts=10,
        batch_size=4,
        train_freq=4,
        gradient_steps=2,
        exploration_strategy="boltzmann",
        exploration_initial_temp=1.0,
        exploration_final_temp=0.05,
        sequence_length=4,
        burn_in_steps=2,
        seed=123,
    )

    obs, _ = env.reset()

    # 1. Predict with temperature=0.0 (previously caused div by zero -> NaN)
    action, state = model.policy.predict(
        obs, deterministic=False, temperature=0.0
    )
    assert action in [0, 1, 2]
    assert np.isfinite(state[0]).all()
    assert np.isfinite(state[1]).all()

    # 2. Inject NaN into value_head bias and verify stochastic predict works
    orig_bias = model.policy.q_net.value_head[-1].bias.data.clone()
    with th.no_grad():
        model.policy.q_net.value_head[-1].bias.fill_(float("nan"))

    action_nan, state_nan = model.policy.predict(
        obs, deterministic=False, temperature=0.1
    )
    assert action_nan in [0, 1, 2]
    assert np.isfinite(state_nan[0]).all()

    # Restore valid weights
    with th.no_grad():
        model.policy.q_net.value_head[-1].bias.copy_(orig_bias)

    # 3. Collect steps and verify non-finite loss/grad guard skips update
    model.learn(total_timesteps=20)
    weights_before = {
        k: v.clone() for k, v in model.policy.q_net.state_dict().items()
    }

    # Corrupt replay buffer rewards with NaN and run train()
    model.replay_buffer.rewards[:, :] = np.nan
    with pytest.warns(UserWarning, match="Non-finite"):
        model.train(gradient_steps=1, batch_size=4)

    # Verify network weights remain completely finite and uncorrupted
    for k, v in model.policy.q_net.state_dict().items():
        assert th.isfinite(v).all(), f"Parameter {k} became non-finite!"
        assert th.allclose(v, weights_before[k])


class DummyDict4ActionEnv(gym.Env):
    """
    Dummy environment with Pattern A Dict({"market": (4, 5, 3), "portfolio": (5,)})
    observations and 4 discrete actions [SELL, BUY, HOLD, CLOSE] with
    state-dependent action masking.
    """
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Dict(
            {
                "market": spaces.Box(
                    low=-1.0, high=1.0, shape=(4, 5, 3), dtype=np.float32
                ),
                "portfolio": spaces.Box(
                    low=-5.0, high=5.0, shape=(5,), dtype=np.float32
                ),
            }
        )
        self.action_space = spaces.Discrete(4)
        self._step = 0
        self._in_pos = False
        self.max_steps = 12

    def action_masks(self) -> np.ndarray:
        if self._in_pos:
            return np.array([False, False, True, True], dtype=np.bool_)
        return np.array([True, True, True, False], dtype=np.bool_)

    def _get_obs(self):
        pos_dir = 1.0 if self._in_pos else 0.0
        is_anchor = 0.0 if self._in_pos else 1.0
        return {
            "market": self.observation_space.spaces["market"].sample(),
            "portfolio": np.array(
                [pos_dir, 0.25, -0.1, 0.3, is_anchor], dtype=np.float32
            ),
        }

    def reset(self, *, seed=None, options=None):
        self._step = 0
        self._in_pos = False
        return self._get_obs(), {"action_mask": self.action_masks()}

    def step(self, action):
        self._step += 1
        act = int(action)
        if not self._in_pos and act in (0, 1):
            self._in_pos = True
        elif self._in_pos and act == 3:
            self._in_pos = False
        obs = self._get_obs()
        reward = 0.5 if act in (1, 3) else -0.1
        terminated = self._step >= self.max_steps
        truncated = False
        return (
            obs,
            reward,
            terminated,
            truncated,
            {"action_mask": self.action_masks()},
        )


def test_ddrqn_lily_5_6_dict_obs_masking_nstep_and_layernorm_silu():
    """
    Test Lily-5.6 features in DDRQN:
      - Dict({"market", "portfolio"}) observation space with skip-connection
      - float16 storage for 3D market observations in RecurrentReplayBuffer
      - 4-action masking in predict(), collect_rollouts(), and Double-DQN train()
      - Multi-step TD targets (n_steps=3)
      - LayerNorm + SiLU activation in TimeCNN and DdrqnQNetwork
      - forward_actor_and_value() hook for model decomposition
    """
    env = DummyDict4ActionEnv()
    model = DDRQN(
        policy=TimeCnnLstmDdrqnPolicy,
        env=env,
        learning_rate=1e-3,
        buffer_size=300,
        replay_buffer_storage_dtype="float16",
        learning_starts=16,
        batch_size=4,
        train_freq=4,
        gradient_steps=2,
        exploration_strategy="boltzmann",
        exploration_initial_temp=1.0,
        exploration_final_temp=0.1,
        sequence_length=4,
        burn_in_steps=2,
        n_steps=3,
        policy_kwargs={
            "use_layer_norm": True,
            "activation_fn": "silu",
            "features_extractor_kwargs": {
                "features_dim": 32,
                "cnn_layers": [32, 32],
                "enable_fc": True,
                "fc_layers": [16],
            },
            "lstm_hidden_size": 32,
            "n_lstm_layers": 2,
            "val_head_arch": [32, 16],
            "adv_head_arch": [32, 16],
        },
        seed=99,
    )

    # Check FP16 storage for market and FP32 for portfolio
    assert model.replay_buffer.observations["market"].dtype == np.float16
    assert model.replay_buffer.observations["portfolio"].dtype == np.float32
    assert model.policy.q_net.portfolio_dim == 5
    assert model.policy.q_net.lstm.input_size == 32 + 5

    # Check action masking on FLAT mask [True, True, True, False]
    obs, _ = env.reset()
    flat_mask = np.array([[True, True, True, False]], dtype=np.bool_)
    for _ in range(20):
        act_det, _ = model.predict(
            obs, deterministic=True, action_masks=flat_mask
        )
        assert int(act_det) in (0, 1, 2)
        act_stoch, _ = model.predict(
            obs, deterministic=False, action_masks=flat_mask
        )
        assert int(act_stoch) in (0, 1, 2)

    # Check action masking on IN-POSITION mask [False, False, True, True]
    pos_mask = np.array([[False, False, True, True]], dtype=np.bool_)
    for _ in range(20):
        act_det, _ = model.predict(
            obs, deterministic=True, action_masks=pos_mask
        )
        assert int(act_det) in (2, 3)
        act_stoch, _ = model.predict(
            obs, deterministic=False, action_masks=pos_mask
        )
        assert int(act_stoch) in (2, 3)

    # Run learning with n_steps=3 and verify sampled batch casts market to float32
    model.learn(total_timesteps=48)
    sample = model.replay_buffer.sample(batch_size=2)
    assert sample["observations"]["market"].dtype == th.float32
    assert sample["next_action_masks"].dtype == th.bool

    # Verify stateless forward_actor_and_value hook works with raw 4D market tensor
    raw_market_tensor = th.randn(4, 4, 5, 3, device=model.device)
    q_vals, val = model.policy.q_net.forward_actor_and_value(raw_market_tensor)
    assert q_vals.shape == (4, 4)
    assert val.shape == (4, 1)


def test_recurrent_replay_buffer_multi_env_batch_size():
    """
    Ensure RecurrentReplayBuffer samples exactly batch_size sequences across
    multi-env setups, avoiding multiplying batch_size by n_envs.
    """
    dict_obs_space = spaces.Dict({
        "market": spaces.Box(low=-1.0, high=1.0, shape=(4, 5, 3), dtype=np.float32),
        "portfolio": spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32),
    })
    act_space = spaces.Discrete(4)
    n_envs = 8
    seq_len = 5
    batch_size = 16

    buf = RecurrentReplayBuffer(
        buffer_size=200,
        observation_space=dict_obs_space,
        action_space=act_space,
        sequence_length=seq_len,
        n_envs=n_envs,
        optimize_memory_usage=False,
    )

    for _ in range(30):
        obs = {
            "market": np.random.randn(n_envs, 4, 5, 3).astype(np.float32),
            "portfolio": np.random.randn(n_envs, 6).astype(np.float32),
        }
        next_obs = {
            "market": np.random.randn(n_envs, 4, 5, 3).astype(np.float32),
            "portfolio": np.random.randn(n_envs, 6).astype(np.float32),
        }
        actions = np.random.randint(0, 4, size=(n_envs, 1))
        rewards = np.random.randn(n_envs).astype(np.float32)
        dones = np.zeros(n_envs, dtype=bool)
        infos = [{"action_mask": [True, True, True, True]} for _ in range(n_envs)]
        buf.add(obs, next_obs, actions, rewards, dones, infos)

    sample = buf.sample(batch_size=batch_size)
    assert sample["observations"]["market"].shape == (batch_size, seq_len, 4, 5, 3)
    assert sample["observations"]["portfolio"].shape == (batch_size, seq_len, 6)
    assert sample["actions"].shape == (batch_size, seq_len, 1)
    assert sample["rewards"].shape == (batch_size, seq_len, 1)
    assert sample["dones"].shape == (batch_size, seq_len, 1)
    assert sample["episode_starts"].shape == (batch_size, seq_len, 1)
    assert sample["next_action_masks"].shape == (batch_size, seq_len, 4)


class TestRecurrentReplayBufferDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dict_obs_space = spaces.Dict({
            "market": spaces.Box(low=-1.0, high=1.0, shape=(4, 5, 3), dtype=np.float32),
            "portfolio": spaces.Box(low=0.0, high=1.0, shape=(5,), dtype=np.float32),
        })
        cls.box_obs_space = spaces.Box(low=-1.0, high=1.0, shape=(4, 5, 3), dtype=np.float32)
        cls.act_space = spaces.Discrete(4)

    @classmethod
    def tearDownClass(cls):
        pass

    def test_tensor_storage_dict_and_box_with_pickle_roundtrip(self):
        for opt_mem in (False, True):
            buf = RecurrentReplayBuffer(
                buffer_size=80,
                observation_space=self.dict_obs_space,
                action_space=self.act_space,
                sequence_length=4,
                n_envs=2,
                optimize_memory_usage=opt_mem,
                storage_dtype="float16",
                buffer_device="cpu",
                use_tensor_storage=True,
            )
            self.assertTrue(buf.use_tensor_storage)
            self.assertIsInstance(buf.observations["market"], th.Tensor)
            self.assertEqual(buf.observations["market"].dtype, th.float16)
            self.assertEqual(buf.observations["portfolio"].dtype, th.float32)
            if opt_mem:
                self.assertIsNone(buf.next_observations)
            else:
                self.assertIsInstance(buf.next_observations["market"], th.Tensor)

            for _ in range(15):
                obs = {
                    "market": np.random.randn(2, 4, 5, 3).astype(np.float32),
                    "portfolio": np.random.randn(2, 5).astype(np.float32),
                }
                next_obs = {
                    "market": np.random.randn(2, 4, 5, 3).astype(np.float32),
                    "portfolio": np.random.randn(2, 5).astype(np.float32),
                }
                actions = np.random.randint(0, 4, size=(2, 1))
                rewards = np.random.randn(2).astype(np.float32)
                dones = np.zeros(2, dtype=bool)
                infos = [{"action_mask": [True, True, True, False]}, {"action_mask": [False, False, True, True]}]
                buf.add(obs, next_obs, actions, rewards, dones, infos)

            sample = buf.sample(batch_size=4)
            self.assertEqual(sample["observations"]["market"].shape, (4, 4, 4, 5, 3))
            self.assertEqual(sample["observations"]["market"].dtype, th.float32)
            self.assertEqual(sample["next_observations"]["market"].dtype, th.float32)
            self.assertEqual(sample["next_action_masks"].dtype, th.bool)

            # Pickle round-trip preserves tensors portably on CPU
            restored = pickle.loads(pickle.dumps(buf))
            self.assertEqual(restored.buffer_device, th.device("cpu"))
            restored_sample = restored.sample(batch_size=2)
            self.assertEqual(restored_sample["observations"]["market"].shape, (2, 4, 4, 5, 3))

            # .to("cpu") converts tensor storage back to standard NumPy arrays
            restored.to("cpu")
            self.assertFalse(restored.use_tensor_storage)
            self.assertIsInstance(restored.observations["market"], np.ndarray)

    def test_auto_buffer_device_vram_gating(self):
        buf = RecurrentReplayBuffer(
            buffer_size=80,
            observation_space=self.box_obs_space,
            action_space=self.act_space,
            sequence_length=4,
            n_envs=2,
            storage_dtype="float16",
            buffer_device="cpu",
        )
        buf.device = th.device("cuda:0")

        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.mem_get_info", return_value=(40 * 1024**3, 48 * 1024**3)):
            self.assertEqual(buf._resolve_buffer_device("auto"), th.device("cuda:0"))

        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.mem_get_info", return_value=(1 * 1024**3, 8 * 1024**3)):
            self.assertEqual(buf._resolve_buffer_device("auto"), th.device("cpu"))

        # Higher learner headroom (e.g. DdrqnFiLM ~41 GiB + ~7 GiB buffer) forces CPU fallback on 47 GiB GPUs
        buf.vram_headroom_bytes = 41 * (1024 ** 3)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.mem_get_info", return_value=(47 * 1024**3, 48 * 1024**3)), \
             patch.object(buf, "_estimate_buffer_bytes", return_value=7 * 1024**3):
            self.assertEqual(buf._resolve_buffer_device("auto"), th.device("cpu"))

    def test_ddrqn_accepts_replay_buffer_device_and_optimize_memory_usage(self):
        env = DummyDict4ActionEnv()
        model = DDRQN(
            policy=TimeCnnLstmDdrqnPolicy,
            env=env,
            buffer_size=120,
            learning_starts=12,
            batch_size=4,
            train_freq=4,
            gradient_steps=1,
            sequence_length=4,
            burn_in_steps=2,
            replay_buffer_storage_dtype="float16",
            replay_buffer_device="auto",
            optimize_memory_usage=True,
            device="cpu",
            seed=7,
        )
        self.assertEqual(model.replay_buffer.buffer_device, th.device("cpu"))
        self.assertTrue(model.replay_buffer.optimize_memory_usage)
        model.learn(total_timesteps=24)


class TestCausalCnnLstmAndStackedExtractor(unittest.TestCase):
    """
    Unit tests for stacked conv_channels/dilations in
    MultiScaleTimeframeExtractor and CausalCnnLstmDdrqnPolicy end-to-end
    training, save/load, and causality.
    """

    @classmethod
    def setUpClass(cls):
        cls.market_space = spaces.Box(
            low=-10.0, high=10.0, shape=(5, 21, 16), dtype=np.float32
        )
        cls.dict_space = spaces.Dict({
            "market": cls.market_space,
            "regime": spaces.Box(
                low=-5.0, high=5.0, shape=(6,), dtype=np.float32
            ),
            "portfolio": spaces.Box(
                low=-5.0, high=5.0, shape=(5,), dtype=np.float32
            ),
        })

    @classmethod
    def tearDownClass(cls):
        pass

    def test_multiscale_extractor_stacked_channels_and_dilations(self):
        ext = MultiScaleTimeframeExtractor(
            observation_space=self.dict_space,
            features_dim=64,
            token_dim=48,
            conv_channels=[16, 32, 48],
            dilations=[1, 2, 4],
            kernel_size=3,
            timeframe_candle_counts=(1, 4, 16),
        )
        self.assertEqual(ext.conv_channels, (16, 32, 48))
        self.assertEqual(ext.dilations, (1, 2, 4))
        self.assertEqual(ext.num_scales, 3)

        for stream in ext.streams:
            self.assertEqual(stream.out_channels, 48)
            self.assertEqual(stream.dilations, (1, 2, 4))

        # Strict causality inside stream.net: perturbing future step t > k
        # must not alter hidden states at steps <= k
        x_a = th.randn(2, 5, 32)
        x_b = x_a.clone()
        x_b[:, :, 20:] += 50.0
        h_a = ext.streams[0].net(x_a)
        h_b = ext.streams[0].net(x_b)
        self.assertTrue(th.allclose(h_a[:, :, :20], h_b[:, :, :20], atol=1e-5))

        obs = {
            "market": th.randn(3, 5, 21, 16),
            "regime": th.randn(3, 6),
            "portfolio": th.randn(3, 5),
        }
        tokens = ext.extract_scale_tokens(obs)
        self.assertEqual(tuple(tokens.shape), (3, 3, 48))
        out = ext(obs)
        self.assertEqual(tuple(out.shape), (3, 64))

        with self.assertRaises(ValueError):
            MultiScaleTimeframeExtractor(
                observation_space=self.market_space,
                conv_channels=[16, 32, 48],
                dilations=[1, 2],
            )

    def test_causal_cnn_lstm_policy_train_and_save_load(self):
        env = DummyDict4ActionEnv()
        model = DDRQN(
            policy="CausalCnnLstmDdrqnPolicy",
            env=env,
            learning_rate=1e-3,
            buffer_size=120,
            learning_starts=12,
            batch_size=4,
            train_freq=4,
            gradient_steps=1,
            sequence_length=4,
            burn_in_steps=2,
            policy_kwargs={
                "features_extractor_kwargs": {
                    "conv_channels": [16, 32, 32],
                    "dilations": [1, 2, 4],
                    "token_dim": 32,
                    "features_dim": 32,
                    "timeframe_candle_counts": (2, 3),
                },
                "lstm_hidden_size": 32,
                "n_lstm_layers": 1,
                "val_head_arch": [32],
                "adv_head_arch": [32],
            },
            device="cpu",
            seed=19,
        )
        self.assertIsInstance(model.policy, CausalCnnLstmDdrqnPolicy)
        self.assertIsInstance(
            model.policy.q_net.features_extractor, MultiScaleTimeframeExtractor
        )
        model.learn(total_timesteps=28)

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = os.path.join(tmp_dir, "causal_cnn_lstm_ckpt")
            model.save(save_path)
            loaded = DDRQN.load(save_path, env=env, device="cpu")
            self.assertIsInstance(loaded.policy, CausalCnnLstmDdrqnPolicy)
            self.assertEqual(
                loaded.policy.q_net.features_extractor.conv_channels,
                (16, 32, 32),
            )
            obs, _ = env.reset()
            action, state = loaded.predict(obs, deterministic=True)
            self.assertIsNotNone(action)
            self.assertEqual(len(state), 2)
            self.assertEqual(tuple(state[0].shape), (1, 1, 32))
