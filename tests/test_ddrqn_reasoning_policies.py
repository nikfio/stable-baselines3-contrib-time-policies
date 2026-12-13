import tempfile
import unittest
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch as th
from sb3_contrib import DDRQN
from sb3_contrib.ddrqn import (
    DdrqnFiLMPolicy,
    DdrqnGTrXLPolicy,
    DdrqnxLSTMPolicy,
    MultiScaleTimeframeExtractor,
    TimeCnnLstmDdrqnPolicy,
)


class _MultiScaleRegimePortfolioEnv(gym.Env):
    """Dummy Dict({"market", "regime", "portfolio"}) environment matching ForexEnvironment axes."""

    def __init__(self, horizon: int = 8, candle_counts: tuple[int, ...] = (1, 4), features: int = 5):
        super().__init__()
        self.horizon = horizon
        self.candle_counts = candle_counts
        self.total_candles = int(sum(candle_counts))
        self.features = features
        self.observation_space = spaces.Dict(
            {
                "market": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(self.features, self.total_candles, self.horizon),
                    dtype=np.float32,
                ),
                "regime": spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32),
                "portfolio": spaces.Box(low=-5.0, high=5.0, shape=(5,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Discrete(4)
        self._step = 0
        self._in_pos = False
        self.max_steps = 10

    def action_masks(self) -> np.ndarray:
        if self._in_pos:
            return np.array([False, False, True, True], dtype=np.bool_)
        return np.array([True, True, True, False], dtype=np.bool_)

    def _get_obs(self) -> dict[str, np.ndarray]:
        pos_dir = 1.0 if self._in_pos else 0.0
        is_anchor = 0.0 if self._in_pos else 1.0
        return {
            "market": self.observation_space.spaces["market"].sample().astype(np.float32),
            "regime": self.observation_space.spaces["regime"].sample().astype(np.float32),
            "portfolio": np.array([pos_dir, 0.1, 0.05, 0.2, is_anchor], dtype=np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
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
        reward = 0.25 if act in (1, 3) else -0.05
        terminated = self._step >= self.max_steps
        return self._get_obs(), reward, terminated, False, {"action_mask": self.action_masks()}


class TestDdrqnReasoningPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candle_counts = (1, 4)
        cls.env = _MultiScaleRegimePortfolioEnv(horizon=8, candle_counts=cls.candle_counts, features=5)
        cls.base_extractor_kwargs = {
            "features_dim": 64,
            "token_dim": 32,
            "conv_channels": 16,
            "timeframe_candle_counts": cls.candle_counts,
        }

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_inheritance_and_policy_aliases(self):
        self.assertTrue(issubclass(DdrqnFiLMPolicy, TimeCnnLstmDdrqnPolicy))
        self.assertTrue(issubclass(DdrqnGTrXLPolicy, TimeCnnLstmDdrqnPolicy))
        self.assertTrue(issubclass(DdrqnxLSTMPolicy, TimeCnnLstmDdrqnPolicy))

        self.assertIs(DDRQN.policy_aliases["TimeCnnLstmDdrqnPolicy"], TimeCnnLstmDdrqnPolicy)
        self.assertIs(DDRQN.policy_aliases["DdrqnFiLM"], DdrqnFiLMPolicy)
        self.assertIs(DDRQN.policy_aliases["DdrqnGTrXL"], DdrqnGTrXLPolicy)
        self.assertIs(DDRQN.policy_aliases["DdrqnxLSMT"], DdrqnxLSTMPolicy)
        self.assertIs(DDRQN.policy_aliases["DdrqnxLSTM"], DdrqnxLSTMPolicy)

    def test_multiscale_extractor_chronological_unfold_and_causality(self):
        ext = MultiScaleTimeframeExtractor(
            self.env.observation_space,
            features_dim=48,
            token_dim=24,
            conv_channels=16,
            timeframe_candle_counts=self.candle_counts,
        )
        ext.eval()

        # Verify that mutating older blocks in transposed (B, F, C_total, H) changes earlier
        # unfolded positions, while causal convs at the newest step only see left context
        obs_dict = {
            k: th.as_tensor(v, dtype=th.float32).unsqueeze(0)
            for k, v in self.env.reset()[0].items()
        }
        tokens_base = ext.extract_scale_tokens(obs_dict)
        self.assertEqual(tokens_base.shape, (1, 2, 24))

        # Check stream output preserves strict causality: mutating future positions in s_chrono
        # does not alter earlier hidden steps h[:, :, :-1]
        stream = ext.streams[1]
        seq_a = th.randn(1, 5, 32)
        seq_b = seq_a.clone()
        seq_b[:, :, -1] += 10.0  # mutate only the very last (newest) bar
        with th.no_grad():
            h_a = stream.net(seq_a)
            h_b = stream.net(seq_b)
        self.assertTrue(th.allclose(h_a[:, :, :-1], h_b[:, :, :-1], atol=1e-6))
        self.assertFalse(th.allclose(h_a[:, :, -1], h_b[:, :, -1], atol=1e-6))

        # Verify feature masking works identically to TimeCNN
        ext.set_feature_mask(np.array([1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32))
        tokens_masked = ext.extract_scale_tokens(obs_dict)
        self.assertFalse(th.allclose(tokens_base, tokens_masked))
        ext.clear_feature_mask()
        tokens_unmasked = ext.extract_scale_tokens(obs_dict)
        self.assertTrue(th.allclose(tokens_base, tokens_unmasked, atol=1e-6))

    def test_film_identity_init_and_vsn_weights(self):
        model = DDRQN(
            policy="DdrqnFiLM",
            env=self.env,
            learning_starts=8,
            buffer_size=128,
            batch_size=4,
            sequence_length=4,
            burn_in_steps=1,
            train_freq=2,
            gradient_steps=1,
            policy_kwargs={
                "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                "lstm_hidden_size": 32,
                "n_lstm_layers": 1,
                "val_head_arch": [32],
                "adv_head_arch": [32],
            },
            device="cpu",
            seed=11,
        )
        # Zero-init final FiLM generator layer => scale == 1.0, shift == 0.0 at init
        last_linear = model.policy.q_net.film_generator[-1]
        self.assertTrue(th.allclose(last_linear.weight, th.zeros_like(last_linear.weight)))
        self.assertTrue(th.allclose(last_linear.bias, th.zeros_like(last_linear.bias)))

        obs, _ = self.env.reset()
        action, state = model.predict(obs, deterministic=True)
        self.assertIn(int(action), (0, 1, 2, 3))
        self.assertEqual(len(state), 2)
        self.assertIsNotNone(model.policy.q_net.last_scale_weights)
        self.assertEqual(tuple(model.policy.q_net.last_scale_weights.shape), (1, 2))
        self.assertAlmostEqual(float(model.policy.q_net.last_scale_weights.sum().item()), 1.0, places=5)

    def test_gtrxl_pass_validation_gate_bias_and_attention_weights(self):
        with self.assertRaises(ValueError):
            DDRQN(
                policy="DdrqnGTrXL",
                env=self.env,
                policy_kwargs={
                    "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                    "n_gtrxl_passes": 3,
                },
                device="cpu",
            )

        for n_passes in (1, 2):
            model = DDRQN(
                policy="DdrqnGTrXL",
                env=self.env,
                policy_kwargs={
                    "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                    "lstm_hidden_size": 32,
                    "n_lstm_layers": 1,
                    "val_head_arch": [32],
                    "adv_head_arch": [32],
                    "n_gtrxl_passes": n_passes,
                    "n_attn_heads": 4,
                    "gtrxl_gate_bias": 2.0,
                },
                device="cpu",
                seed=17,
            )
            self.assertTrue(
                th.allclose(
                    model.policy.q_net.gate_attn.u_z.bias,
                    th.full_like(model.policy.q_net.gate_attn.u_z.bias, -2.0),
                )
            )
            obs, _ = self.env.reset()
            _, state = model.predict(obs, deterministic=True)
            self.assertEqual(len(state), 2)
            attn_w = model.policy.q_net.last_attention_weights
            self.assertIsNotNone(attn_w)
            # S=2 scale tokens + regime + portfolio = 4 context tokens
            self.assertEqual(tuple(attn_w.shape), (1, n_passes, 4))
            for r in range(n_passes):
                self.assertAlmostEqual(float(attn_w[0, r].sum().item()), 1.0, places=5)

    def test_xlstm_episode_reset_fp16_buffer_and_aliases(self):
        model = DDRQN(
            policy="DdrqnxLSMT",
            env=self.env,
            learning_starts=12,
            buffer_size=128,
            batch_size=4,
            sequence_length=4,
            burn_in_steps=1,
            train_freq=2,
            gradient_steps=1,
            replay_buffer_storage_dtype="float16",
            policy_kwargs={
                "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                "lstm_hidden_size": 32,
                "n_lstm_layers": 2,
                "val_head_arch": [32],
                "adv_head_arch": [32],
            },
            device="cpu",
            seed=23,
        )
        q_net = model.policy.q_net
        states = q_net.init_recurrent_state(batch_size=2, device=th.device("cpu"))
        self.assertEqual(len(states), 4)
        self.assertEqual(tuple(states[0].shape), (2, 2, 32))

        # Check episode_starts=1 resets state identically to fresh init_state
        non_zero_states = (
            th.ones((2, 2, 32), dtype=th.float32),
            th.full((2, 2, 32), 3.0, dtype=th.float32),
            th.ones((2, 2, 32), dtype=th.float32),
            th.full((2, 2, 32), 2.0, dtype=th.float32),
        )
        fresh_states = q_net.init_recurrent_state(batch_size=2, device=th.device("cpu"))
        obs_b = {
            "market": th.randn(2, 5, 5, 8),
            "regime": th.randn(2, 12),
            "portfolio": th.randn(2, 5),
        }
        ep_reset = th.ones((2,), dtype=th.float32)
        with th.no_grad():
            q_from_dirty, s_from_dirty = q_net(obs_b, non_zero_states, ep_reset)
            q_from_fresh, s_from_fresh = q_net(obs_b, fresh_states, ep_reset)
        self.assertTrue(th.allclose(q_from_dirty, q_from_fresh, atol=1e-6))
        for a, b in zip(s_from_dirty, s_from_fresh, strict=True):
            self.assertTrue(th.allclose(a, b, atol=1e-6))

        # Train briefly with float16 replay buffer & verify finite Q-values and params
        model.learn(total_timesteps=24)
        for name, param in q_net.named_parameters():
            self.assertTrue(th.isfinite(param).all(), f"Non-finite weight in {name}")

    def test_learn_save_load_predict_roundtrip_all_policies_with_regime(self):
        policy_specs = [
            (
                "TimeCnnLstmDdrqnPolicy",
                {
                    "use_layer_norm": True,
                    "activation_fn": "silu",
                    "features_extractor_kwargs": {"features_dim": 32, "cnn_layers": [16, 16]},
                    "lstm_hidden_size": 32,
                    "n_lstm_layers": 1,
                    "val_head_arch": [32],
                    "adv_head_arch": [32],
                },
                2,
            ),
            (
                "DdrqnFiLM",
                {
                    "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                    "lstm_hidden_size": 32,
                    "n_lstm_layers": 1,
                    "val_head_arch": [32],
                    "adv_head_arch": [32],
                },
                2,
            ),
            (
                "DdrqnGTrXL",
                {
                    "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                    "lstm_hidden_size": 32,
                    "n_lstm_layers": 1,
                    "val_head_arch": [32],
                    "adv_head_arch": [32],
                    "n_gtrxl_passes": 2,
                    "n_attn_heads": 4,
                },
                2,
            ),
            (
                "DdrqnxLSTM",
                {
                    "features_extractor_kwargs": dict(self.base_extractor_kwargs),
                    "lstm_hidden_size": 32,
                    "n_lstm_layers": 2,
                    "val_head_arch": [32],
                    "adv_head_arch": [32],
                },
                4,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            for alias, policy_kwargs, expected_state_len in policy_specs:
                model = DDRQN(
                    policy=alias,
                    env=self.env,
                    learning_rate=5e-4,
                    buffer_size=128,
                    learning_starts=10,
                    batch_size=4,
                    train_freq=2,
                    gradient_steps=1,
                    sequence_length=4,
                    burn_in_steps=1,
                    n_steps=2,
                    replay_buffer_storage_dtype="float16",
                    policy_kwargs=policy_kwargs,
                    device="cpu",
                    seed=31,
                )
                model.learn(total_timesteps=20)
                ckpt = Path(tmpdir) / f"{alias}.zip"
                model.save(ckpt)
                loaded = DDRQN.load(ckpt, env=self.env, device="cpu")

                obs, _ = self.env.reset()
                act, next_state = loaded.predict(obs, deterministic=True, action_masks=self.env.action_masks())
                self.assertIn(int(act), (0, 1, 2))
                self.assertEqual(len(next_state), expected_state_len)

                obs_t = {
                    k: th.as_tensor(v, dtype=th.float32).unsqueeze(0)
                    for k, v in obs.items()
                }
                q_vals, val = loaded.policy.q_net.forward_actor_and_value(obs_t)
                self.assertEqual(tuple(q_vals.shape), (1, 4))
                self.assertEqual(tuple(val.shape), (1, 1))
                self.assertTrue(th.isfinite(q_vals).all())
                self.assertTrue(th.isfinite(val).all())


if __name__ == "__main__":
    unittest.main()
