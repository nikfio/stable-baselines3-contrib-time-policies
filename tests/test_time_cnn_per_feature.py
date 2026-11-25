"""Unit tests for TimeCNN PerFeatureFC, feature_dropout_p, and runtime feature masking."""

from pathlib import Path
import shutil
import tempfile
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch as th
import torch.nn as nn

from sb3_contrib.common.recurrent.policies import PerFeatureFC, TimeCNN
from sb3_contrib.ddrqn import DDRQN, TimeCnnLstmDdrqnPolicy


class _TinyTransposedMarketEnv(gym.Env):
    """Minimal deterministic Dict environment for DDRQN TimeCNN testing."""

    def __init__(self, num_features: int = 4, num_candles: int = 6, horizon: int = 16) -> None:
        super().__init__()
        self.observation_space = spaces.Dict(
            {
                "market": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(num_features, num_candles, horizon),
                    dtype=np.float32,
                ),
                "portfolio": spaces.Box(low=-5.0, high=5.0, shape=(3,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Discrete(4)
        self._step_count = 0
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._step_count = 0
        self._rng = np.random.default_rng(0 if seed is None else int(seed))
        return self._make_obs(), {}

    def _make_obs(self) -> dict[str, np.ndarray]:
        mkt = self._rng.normal(0.0, 1.0, size=self.observation_space["market"].shape).astype(np.float32)
        prt = np.zeros(self.observation_space["portfolio"].shape, dtype=np.float32)
        return {"market": mkt, "portfolio": prt}

    def step(self, action: int):
        self._step_count += 1
        terminated = self._step_count >= 12
        return self._make_obs(), float(action == 1) * 0.1, terminated, False, {}


class TestTimeCNNPerFeatureAndMask(unittest.TestCase):
    """Verify TimeCNN backward compatibility, PerFeatureFC isolation, masking, and dropout."""

    @classmethod
    def setUpClass(cls) -> None:
        """Create shared spaces and temp directory for save/load tests."""
        cls.temp_dir = tempfile.mkdtemp(prefix="test_time_cnn_per_feature_")
        cls.transposed_space = spaces.Dict(
            {
                "market": spaces.Box(low=-10.0, high=10.0, shape=(4, 6, 16), dtype=np.float32),
                "portfolio": spaces.Box(low=-5.0, high=5.0, shape=(3,), dtype=np.float32),
            }
        )
        cls.non_transposed_space = spaces.Box(low=-10.0, high=10.0, shape=(16, 6, 4), dtype=np.float32)

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove temporary test artifacts."""
        if Path(cls.temp_dir).exists():
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_default_flags_bit_for_bit_legacy_compatibility(self) -> None:
        """Default flags instantiate exact legacy Sequential fc_stage with unchanged state_dict keys."""
        th.manual_seed(123)
        fe_default = TimeCNN(
            self.transposed_space,
            features_dim=32,
            cnn_layers=[16, 16],
            fc_layers=[12],
            enable_fc=True,
            use_layer_norm=True,
            activation_fn=nn.SiLU,
        )
        th.manual_seed(123)
        fe_explicit = TimeCNN(
            self.transposed_space,
            features_dim=32,
            cnn_layers=[16, 16],
            fc_layers=[12],
            enable_fc=True,
            use_layer_norm=True,
            activation_fn=nn.SiLU,
            per_feature_fc=False,
            feature_dropout_p=0.0,
        )

        self.assertIsInstance(fe_default.fc_stage, nn.Sequential)
        self.assertNotIsInstance(fe_default.fc_stage, PerFeatureFC)
        self.assertNotIn("_feature_mask", fe_default.state_dict())
        self.assertEqual(list(fe_default.state_dict().keys()), list(fe_explicit.state_dict().keys()))

        fe_default.eval()
        fe_explicit.eval()
        x = th.randn(3, 4, 6, 16)
        out_a = fe_default({"market": x, "portfolio": th.zeros(3, 3)})
        out_b = fe_explicit({"market": x, "portfolio": th.zeros(3, 3)})
        self.assertTrue(th.equal(out_a, out_b))

        # Active runtime mask must remain non-persistent and allow strict=True reload
        saved_sd = {k: v.clone() for k, v in fe_default.state_dict().items()}
        fe_default.set_feature_mask([1.0, 0.0, 1.0, 1.0])
        self.assertNotIn("_feature_mask", fe_default.state_dict())
        fe_default.load_state_dict(saved_sd, strict=True)
        fe_default.clear_feature_mask()
        self.assertIsNone(fe_default.get_feature_mask())

    def test_per_feature_fc_shapes_and_isolation(self) -> None:
        """PerFeatureFC isolates cross-feature temporal projections and backpropagates cleanly."""
        th.manual_seed(7)
        fe = TimeCNN(
            self.transposed_space,
            features_dim=32,
            cnn_layers=[16, 16],
            fc_layers=[12],
            enable_fc=True,
            use_layer_norm=True,
            activation_fn=nn.SiLU,
            per_feature_fc=True,
        )
        self.assertIsInstance(fe.fc_stage, PerFeatureFC)

        x = th.randn(2, 4, 6, 16, requires_grad=True)
        fc_base = fe.fc_stage(x)
        self.assertEqual(tuple(fc_base.shape), (2, 4, 6, 12))

        x_mod = x.detach().clone()
        x_mod[:, 2, :, :] += 5.0
        fc_mod = fe.fc_stage(x_mod)
        for f_idx in (0, 1, 3):
            diff = (fc_mod[:, f_idx] - fc_base[:, f_idx]).abs().max().item()
            self.assertAlmostEqual(diff, 0.0, places=6)
        self.assertGreater((fc_mod[:, 2] - fc_base[:, 2]).abs().max().item(), 1e-3)

        # Full forward + backward gradient flow
        out = fe({"market": x, "portfolio": th.zeros(2, 3)})
        self.assertEqual(tuple(out.shape), (2, 32))
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(x.grad.abs().sum().item(), 0.0)

    def test_invalid_arguments_raise_value_error(self) -> None:
        """Invalid per_feature_fc or feature_dropout_p configurations raise ValueError."""
        with self.assertRaises(ValueError):
            TimeCNN(self.non_transposed_space, per_feature_fc=True)
        with self.assertRaises(ValueError):
            TimeCNN(self.transposed_space, enable_fc=False, per_feature_fc=True)
        with self.assertRaises(ValueError):
            TimeCNN(self.transposed_space, feature_dropout_p=1.0)
        with self.assertRaises(ValueError):
            TimeCNN(self.transposed_space, feature_dropout_p=-0.1)

    def test_runtime_feature_mask_zeros_post_fc_without_bias_leakage(self) -> None:
        """Runtime mask zeroes disabled feature maps post-fc_stage with zero LayerNorm bias ghost."""
        for per_feature_fc in (False, True):
            th.manual_seed(11)
            fe = TimeCNN(
                self.transposed_space,
                features_dim=24,
                cnn_layers=[16],
                fc_layers=[12],
                enable_fc=True,
                use_layer_norm=True,
                activation_fn=nn.SiLU,
                per_feature_fc=per_feature_fc,
            )
            fe.eval()

            captured: list[th.Tensor] = []

            def _hook(_mod, inputs):
                captured.append(inputs[0].detach().clone())

            handle = fe.cnn[0].register_forward_pre_hook(_hook)
            try:
                x = th.randn(2, 4, 6, 16)
                base_out = fe({"market": x, "portfolio": th.zeros(2, 3)})

                fe.set_feature_mask([1.0, 0.0, 1.0, 1.0])
                captured.clear()
                masked_out = fe({"market": x, "portfolio": th.zeros(2, 3)})
                cnn_in = captured[0]  # (B, out_fc=12, F=4, C=6)
                self.assertAlmostEqual(cnn_in[:, :, 1, :].abs().max().item(), 0.0, places=7)
                self.assertGreater(cnn_in[:, :, 0, :].abs().max().item(), 1e-4)
                self.assertFalse(th.allclose(base_out, masked_out))

                with self.assertRaises(ValueError):
                    fe.set_feature_mask([1.0, 0.0])

                fe.clear_feature_mask()
                restored_out = fe({"market": x, "portfolio": th.zeros(2, 3)})
                self.assertTrue(th.equal(base_out, restored_out))
            finally:
                handle.remove()

    def test_feature_dropout_train_vs_eval(self) -> None:
        """feature_dropout_p drops at most one feature per sample in train mode and none in eval."""
        th.manual_seed(99)
        fe = TimeCNN(
            self.transposed_space,
            features_dim=24,
            cnn_layers=[16],
            fc_layers=[12],
            enable_fc=True,
            use_layer_norm=True,
            activation_fn=nn.SiLU,
            per_feature_fc=True,
            feature_dropout_p=0.99,
        )
        captured: list[th.Tensor] = []
        handle = fe.cnn[0].register_forward_pre_hook(lambda _m, inp: captured.append(inp[0].detach().clone()))
        try:
            x = th.randn(8, 4, 6, 16) + 0.5
            fe.train()
            captured.clear()
            _ = fe({"market": x, "portfolio": th.zeros(8, 3)})
            cnn_in_train = captured[0]  # (8, 12, 4, 6)
            zero_per_sample = (cnn_in_train.abs().amax(dim=(1, 3)) == 0.0).sum(dim=1)
            self.assertTrue(bool((zero_per_sample <= 1).all().item()))
            self.assertGreater(int(zero_per_sample.sum().item()), 0)

            fe.eval()
            captured.clear()
            out_eval_1 = fe({"market": x, "portfolio": th.zeros(8, 3)})
            out_eval_2 = fe({"market": x, "portfolio": th.zeros(8, 3)})
            self.assertTrue(th.equal(out_eval_1, out_eval_2))
            cnn_in_eval = captured[0]
            zero_eval = (cnn_in_eval.abs().amax(dim=(1, 3)) == 0.0).sum().item()
            self.assertEqual(int(zero_eval), 0)
        finally:
            handle.remove()

    def test_ddrqn_per_feature_fc_save_load_roundtrip(self) -> None:
        """DDRQN with per_feature_fc=True trains, saves, reloads identically, and supports masking."""
        env = _TinyTransposedMarketEnv()
        model = DDRQN(
            TimeCnnLstmDdrqnPolicy,
            env,
            learning_starts=8,
            batch_size=4,
            buffer_size=64,
            sequence_length=4,
            burn_in_steps=1,
            train_freq=4,
            gradient_steps=1,
            policy_kwargs={
                "use_layer_norm": True,
                "activation_fn": "silu",
                "lstm_hidden_size": 16,
                "n_lstm_layers": 1,
                "val_head_arch": [16],
                "adv_head_arch": [16],
                "features_extractor_kwargs": {
                    "features_dim": 24,
                    "cnn_layers": [16],
                    "enable_fc": True,
                    "fc_layers": [12],
                    "per_feature_fc": True,
                    "feature_dropout_p": 0.0,
                },
            },
            seed=42,
            device="cpu",
        )
        model.learn(total_timesteps=20)
        save_path = Path(self.temp_dir) / "ddrqn_per_feature_fc.zip"
        model.save(str(save_path))

        reloaded = DDRQN.load(str(save_path), env=env, device="cpu")
        self.assertIsInstance(reloaded.policy.q_net.features_extractor.fc_stage, PerFeatureFC)

        obs, _ = env.reset(seed=5)
        obs_t = {k: th.as_tensor(v).unsqueeze(0) for k, v in obs.items()}
        model.policy.set_training_mode(False)
        reloaded.policy.set_training_mode(False)
        with th.no_grad():
            q_orig, _ = model.policy.q_net.forward_actor_and_value(obs_t)
            q_load, _ = reloaded.policy.q_net.forward_actor_and_value(obs_t)
        self.assertTrue(th.allclose(q_orig, q_load, atol=1e-6))

        reloaded.policy.q_net.features_extractor.set_feature_mask([1.0, 0.0, 1.0, 1.0])
        with th.no_grad():
            q_masked, _ = reloaded.policy.q_net.forward_actor_and_value(obs_t)
        self.assertFalse(th.allclose(q_load, q_masked))
        reloaded.policy.q_net.features_extractor.clear_feature_mask()


if __name__ == "__main__":
    unittest.main()
