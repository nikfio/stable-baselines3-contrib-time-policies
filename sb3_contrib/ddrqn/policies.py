from typing import Any, Optional, Sequence, Type
import numpy as np
import torch as th
import torch.nn.functional as F
from torch import nn
from gymnasium import spaces
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
from sb3_contrib.common.recurrent.policies import (
    TimeCNN,
    _resolve_activation_fn,
)


class _CausalConv1d(nn.Module):
    """Strictly causal 1D convolution with left-only zero padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.left_pad = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class _ChannelLayerNorm(nn.Module):
    """Per-timestep channel-only LayerNorm for ``(B, C, L)`` sequences (no cross-time mixing)."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(num_channels))

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _CausalTimeframeStream(nn.Module):
    """Per-timeframe causal 1D dilated encoder producing a single summary token."""

    def __init__(
        self,
        num_features: int,
        seq_len: int,
        conv_channels: int | Sequence[int] = 64,
        token_dim: int = 128,
        act_cls: Type[nn.Module] = nn.SiLU,
        dilations: Optional[Sequence[int]] = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        k_size = int(kernel_size)
        if k_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {k_size}")

        if isinstance(conv_channels, (list, tuple)):
            ch_list = [int(c) for c in conv_channels]
            if len(ch_list) == 0 or any(c <= 0 for c in ch_list):
                raise ValueError(
                    f"conv_channels sequence must be non-empty with positive widths, got {conv_channels}"
                )
            if dilations is not None:
                dil_list = [int(d) for d in dilations]
                if len(dil_list) != len(ch_list) or any(d <= 0 for d in dil_list):
                    raise ValueError(
                        f"dilations ({dilations}) must be positive and match conv_channels length ({len(ch_list)})"
                    )
            else:
                base = 3 if seq_len > 1000 else 2
                dil_list = [base ** idx for idx in range(len(ch_list))]
            stem_ch = ch_list[0]
            block_specs = list(zip(ch_list, dil_list, strict=True))
        else:
            c_scalar = int(conv_channels)
            if c_scalar <= 0:
                raise ValueError(f"conv_channels must be > 0, got {conv_channels}")
            if dilations is not None:
                dil_list = [int(d) for d in dilations]
                if len(dil_list) == 0 or any(d <= 0 for d in dil_list):
                    raise ValueError(
                        f"dilations must be non-empty with positive integers, got {dilations}"
                    )
            elif seq_len > 1000:
                dil_list = [1, 3, 9]
            elif seq_len > 200:
                dil_list = [1, 2, 4]
            else:
                dil_list = [1, 2]
            stem_ch = c_scalar
            block_specs = [(c_scalar, d) for d in dil_list]

        layers: list[nn.Module] = []
        in_ch = int(num_features)

        if seq_len > 1000:
            layers.append(_CausalConv1d(in_ch, stem_ch, kernel_size=8, stride=4))
            layers.append(_ChannelLayerNorm(stem_ch))
            layers.append(act_cls())
            in_ch = stem_ch
        elif seq_len > 200:
            layers.append(_CausalConv1d(in_ch, stem_ch, kernel_size=4, stride=2))
            layers.append(_ChannelLayerNorm(stem_ch))
            layers.append(act_cls())
            in_ch = stem_ch

        for out_ch, d in block_specs:
            layers.append(
                _CausalConv1d(in_ch, out_ch, kernel_size=k_size, dilation=d)
            )
            layers.append(_ChannelLayerNorm(out_ch))
            layers.append(act_cls())
            in_ch = out_ch

        last_ch = in_ch
        self.out_channels = last_ch
        self.dilations = tuple(d for _, d in block_specs)
        self.net = nn.Sequential(*layers)
        self.attn_score = nn.Linear(last_ch, 1)
        self.proj = nn.Sequential(
            nn.Linear(last_ch * 2, int(token_dim)),
            nn.LayerNorm(int(token_dim)),
            act_cls(),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        # x: (B, F, L) ordered chronologically from oldest (0) to newest (L - 1)
        h = self.net(x)  # (B, C, L')
        last_step = h[:, :, -1]  # (B, C)
        seq = h.transpose(1, 2)  # (B, L', C)
        weights = th.softmax(self.attn_score(seq), dim=1)  # (B, L', 1)
        attn_pool = (seq * weights).sum(dim=1)  # (B, C)
        return self.proj(th.cat([last_step, attn_pool], dim=-1))


class MultiScaleTimeframeExtractor(BaseFeaturesExtractor):
    """
    Per-timeframe causal 1D CNN extractor for ForexEnvironment stacked windows.

    Slices the candle dimension according to ``timeframe_candle_counts`` without
    mixing timeframes across spatial 2D convolutions, unfolds each timeframe into
    strict chronological order (oldest -> newest), and produces ``S`` tokens of
    width ``token_dim`` via ``extract_scale_tokens(obs)``.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int = 128,
        token_dim: int = 128,
        conv_channels: int | Sequence[int] = 64,
        timeframe_candle_counts: Optional[Sequence[int]] = None,
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        dilations: Optional[Sequence[int]] = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__(observation_space, int(features_dim))
        if isinstance(observation_space, spaces.Dict):
            assert "market" in observation_space.spaces, (
                "MultiScaleTimeframeExtractor requires 'market' key in Dict space"
            )
            market_space = observation_space.spaces["market"]
        else:
            market_space = observation_space

        assert isinstance(market_space, spaces.Box) and len(market_space.shape) == 3, (
            f"MultiScaleTimeframeExtractor expects 3D Box market space, "
            f"got {market_space}"
        )

        # Transposed: (F, C_total, H); non-transposed: (H, C_total, F)
        self.is_transposed = market_space.shape[0] < market_space.shape[2]
        if self.is_transposed:
            num_features, num_candles, horizon_backward = market_space.shape
        else:
            horizon_backward, num_candles, num_features = market_space.shape

        self.num_features = int(num_features)
        self.num_candles = int(num_candles)
        self.horizon_backward = int(horizon_backward)
        self.token_dim = int(token_dim)
        self.conv_channels: int | tuple[int, ...] = (
            tuple(int(c) for c in conv_channels)
            if isinstance(conv_channels, (list, tuple))
            else int(conv_channels)
        )
        self.dilations: Optional[tuple[int, ...]] = (
            tuple(int(d) for d in dilations) if dilations is not None else None
        )
        self.kernel_size = int(kernel_size)
        self.use_layer_norm = bool(use_layer_norm)
        act_cls = _resolve_activation_fn(activation_fn)

        if timeframe_candle_counts is None or len(timeframe_candle_counts) == 0:
            counts = (self.num_candles,)
        else:
            counts = tuple(int(c) for c in timeframe_candle_counts)
            if sum(counts) != self.num_candles:
                counts = (self.num_candles,)

        self.timeframe_candle_counts = counts
        self.num_scales = len(counts)

        self.scale_slices: list[tuple[int, int]] = []
        cursor = 0
        streams: list[nn.Module] = []
        for cnt in counts:
            self.scale_slices.append((cursor, cursor + cnt))
            streams.append(
                _CausalTimeframeStream(
                    num_features=self.num_features,
                    seq_len=self.horizon_backward * cnt,
                    conv_channels=self.conv_channels,
                    token_dim=self.token_dim,
                    act_cls=act_cls,
                    dilations=self.dilations,
                    kernel_size=self.kernel_size,
                )
            )
            cursor += cnt
        self.streams = nn.ModuleList(streams)

        proj_layers: list[nn.Module] = [
            nn.Linear(self.num_scales * self.token_dim, int(features_dim))
        ]
        if self.use_layer_norm:
            proj_layers.append(nn.LayerNorm(int(features_dim)))
        proj_layers.append(act_cls())
        self.out_proj = nn.Sequential(*proj_layers)
        self.register_buffer("_feature_mask", None, persistent=False)

    def set_feature_mask(self, mask: np.ndarray | th.Tensor | Sequence[float]) -> None:
        """Apply channel-wise feature mask along the feature axis (feature ablation)."""
        mask_t = th.as_tensor(mask, dtype=th.float32)
        assert mask_t.shape == (self.num_features,), (
            f"Feature mask must have shape ({self.num_features},), got {tuple(mask_t.shape)}"
        )
        device = next(self.parameters()).device
        self._feature_mask = mask_t.to(device=device, dtype=th.float32)

    def clear_feature_mask(self) -> None:
        """Disable any active feature mask."""
        self._feature_mask = None

    def extract_scale_tokens(
        self, observations: th.Tensor | dict[str, th.Tensor]
    ) -> th.Tensor:
        """
        Return stacked per-timeframe causal embeddings of shape
        ``(B, num_scales, token_dim)``.
        """
        x = observations["market"] if isinstance(observations, dict) else observations
        x = x.float()
        if not self.is_transposed:
            # (B, H, C_total, F) -> (B, F, C_total, H)
            x = x.permute(0, 3, 2, 1)
        if self._feature_mask is not None:
            x = x * self._feature_mask.view(1, self.num_features, 1, 1)

        # In ForexEnvironment, H runs newest (0) -> oldest (H - 1), while
        # candles inside each H block run oldest (0) -> newest (cnt - 1).
        # Flipping H and flattening (H, cnt) restores exact chronological order.
        batch_size = x.shape[0]
        tokens: list[th.Tensor] = []
        for stream, (start, end) in zip(
            self.streams, self.scale_slices, strict=True
        ):
            s_slice = x[:, :, start:end, :]  # (B, F, cnt, H)
            s_chrono = th.flip(s_slice, dims=(3,)).permute(0, 1, 3, 2).reshape(
                batch_size, self.num_features, -1
            )
            tokens.append(stream(s_chrono))
        return th.stack(tokens, dim=1)

    def forward(
        self, observations: th.Tensor | dict[str, th.Tensor]
    ) -> th.Tensor:
        tokens = self.extract_scale_tokens(observations)
        return self.out_proj(tokens.flatten(start_dim=1))


class GatedResidualNetwork(nn.Module):
    """TFT-style Gated Residual Network (GLU + LayerNorm skip with optional context)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        context_dim: int = 0,
        dropout_p: float = 0.0,
        act_cls: Type[nn.Module] = nn.SiLU,
    ) -> None:
        super().__init__()
        self.skip_proj = (
            nn.Linear(input_dim, output_dim)
            if input_dim != output_dim
            else nn.Identity()
        )
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ctx_proj = (
            nn.Linear(context_dim, hidden_dim, bias=False)
            if context_dim > 0
            else None
        )
        self.act = act_cls()
        self.dropout = nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, output_dim * 2)
        self.norm = nn.LayerNorm(output_dim)

    def forward(
        self, x: th.Tensor, context: Optional[th.Tensor] = None
    ) -> th.Tensor:
        h = self.fc1(x)
        if self.ctx_proj is not None and context is not None:
            h = h + self.ctx_proj(context)
        h = self.dropout(self.act(h))
        val, gate = self.fc2(h).chunk(2, dim=-1)
        gated = val * th.sigmoid(gate)
        return self.norm(self.skip_proj(x) + gated)


class _GTrXLGate(nn.Module):
    """Parisotto et al. (ICML 2020) GRU-style residual gate with identity bias."""

    def __init__(self, dim: int, gate_bias: float = 2.0) -> None:
        super().__init__()
        self.w_r = nn.Linear(dim, dim, bias=False)
        self.u_r = nn.Linear(dim, dim, bias=False)
        self.w_z = nn.Linear(dim, dim, bias=False)
        self.u_z = nn.Linear(dim, dim)
        self.w_g = nn.Linear(dim, dim, bias=False)
        self.u_g = nn.Linear(dim, dim, bias=False)
        nn.init.constant_(self.u_z.bias, -float(gate_bias))

    def forward(self, x: th.Tensor, y: th.Tensor) -> th.Tensor:
        r = th.sigmoid(self.w_r(y) + self.u_r(x))
        z = th.sigmoid(self.w_z(y) + self.u_z(x))
        h = th.tanh(self.w_g(y) + self.u_g(r * x))
        return (1.0 - z) * x + z * h


class _SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block for GTrXL reasoning passes."""

    def __init__(self, dim: int, expansion: int = 2) -> None:
        super().__init__()
        inner = int(dim) * int(expansion)
        self.proj_in = nn.Linear(dim, inner * 2)
        self.proj_out = nn.Linear(inner, dim)

    def forward(self, x: th.Tensor) -> th.Tensor:
        a, b = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(F.silu(a) * b)


class _CausalSLSTMCell(nn.Module):
    """
    Pure-PyTorch stabilized exponential-gated sLSTM cell (Beck et al., NeurIPS 2024)
    with log-space normalizer and gated feed-forward residual refinement.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        ffn_mult: int = 2,
        act_cls: Type[nn.Module] = nn.SiLU,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.in_norm = nn.LayerNorm(self.input_size)
        self.w_x = nn.Linear(self.input_size, 4 * self.hidden_size)
        self.w_h = nn.Linear(self.hidden_size, 4 * self.hidden_size, bias=False)
        nn.init.constant_(self.w_x.bias[self.hidden_size:2 * self.hidden_size], 1.5)
        self.ffn_norm = nn.LayerNorm(self.hidden_size)
        inner = max(16, int(hidden_size) * int(ffn_mult))
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_size, inner),
            act_cls(),
            nn.Linear(inner, self.hidden_size),
        )
        self.out_norm = nn.LayerNorm(self.hidden_size)

    def forward_step(
        self,
        x_t: th.Tensor,
        c_prev: th.Tensor,
        n_prev: th.Tensor,
        h_prev: th.Tensor,
        m_prev: th.Tensor,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        # Run log-exponential normalizer strictly in FP32 for numeric safety.
        x_f = self.in_norm(x_t.float())
        gates = self.w_x(x_f) + self.w_h(h_prev.float())
        i_tilde, f_tilde, z_tilde, o_tilde = gates.chunk(4, dim=-1)

        f_log = F.logsigmoid(f_tilde)
        i_tilde = th.clamp(i_tilde, min=-20.0, max=20.0)
        m_next = th.maximum(f_log + m_prev.float(), i_tilde)
        i_gate = th.exp(th.clamp(i_tilde - m_next, min=-30.0, max=0.0))
        f_gate = th.exp(th.clamp(f_log + m_prev.float() - m_next, min=-30.0, max=0.0))

        z_t = th.tanh(z_tilde)
        o_t = th.sigmoid(o_tilde)
        c_next = f_gate * c_prev.float() + i_gate * z_t
        n_next = f_gate * n_prev.float() + i_gate
        h_tilde = o_t * (c_next / th.clamp(th.abs(n_next), min=1e-6))
        h_next = self.out_norm(h_tilde + self.ffn(self.ffn_norm(h_tilde)))
        return h_next, c_next, n_next, h_next, m_next


class CausalSLSTMStack(nn.Module):
    """Multi-layer causal sLSTM stack with 4-tensor state ``(c, n, h, m)``."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 2,
        ffn_mult: int = 2,
        act_cls: Type[nn.Module] = nn.SiLU,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        layers: list[nn.Module] = []
        curr = self.input_size
        for _ in range(self.num_layers):
            layers.append(
                _CausalSLSTMCell(
                    input_size=curr,
                    hidden_size=self.hidden_size,
                    ffn_mult=ffn_mult,
                    act_cls=act_cls,
                )
            )
            curr = self.hidden_size
        self.layers = nn.ModuleList(layers)

    def init_state(
        self, batch_size: int, device: th.device
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        shape = (self.num_layers, batch_size, self.hidden_size)
        return (
            th.zeros(shape, dtype=th.float32, device=device),
            th.ones(shape, dtype=th.float32, device=device),
            th.zeros(shape, dtype=th.float32, device=device),
            th.zeros(shape, dtype=th.float32, device=device),
        )

    def forward(
        self,
        features_seq: th.Tensor,
        states: tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]]:
        # features_seq: (seq_len, batch_size, input_size); episode_starts: (seq_len, batch_size)
        c_state, n_state, h_state, m_state = states
        c_list = [c_state[i] for i in range(self.num_layers)]
        n_list = [n_state[i] for i in range(self.num_layers)]
        h_list = [h_state[i] for i in range(self.num_layers)]
        m_list = [m_state[i] for i in range(self.num_layers)]

        seq_len = features_seq.shape[0]
        outputs: list[th.Tensor] = []
        for t in range(seq_len):
            ep = episode_starts[t].unsqueeze(-1)  # (B, 1)
            keep = 1.0 - ep
            inp = features_seq[t]
            for idx, cell in enumerate(self.layers):
                c_prev = c_list[idx] * keep
                n_prev = n_list[idx] * keep + ep
                h_prev = h_list[idx] * keep
                m_prev = m_list[idx] * keep
                inp, c_new, n_new, h_new, m_new = cell.forward_step(
                    inp, c_prev, n_prev, h_prev, m_prev
                )
                c_list[idx] = c_new
                n_list[idx] = n_new
                h_list[idx] = h_new
                m_list[idx] = m_new
            outputs.append(inp)

        out_seq = th.stack(outputs, dim=0)  # (seq_len, B, H)
        next_states = (
            th.stack(c_list, dim=0),
            th.stack(n_list, dim=0),
            th.stack(h_list, dim=0),
            th.stack(m_list, dim=0),
        )
        return out_seq, next_states

    def forward_sequence(
        self,
        features_seq: th.Tensor,
        states: tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]]:
        return self(features_seq, states, episode_starts)


class DdrqnQNetwork(nn.Module):
    """
    Q-Network containing feature extractor + recurrent core + Dueling heads
    (Value & Advantage). Supports Box observations as well as Dict
    observations with optional ``"regime"`` and ``"portfolio"`` modalities.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        lstm_hidden_size: int = 64,
        n_lstm_layers: int = 1,
        val_head_arch: list[int] = [32],
        adv_head_arch: list[int] = [32],
        use_layer_norm: bool = False,
        activation_fn: Type[nn.Module] | str = nn.ReLU,
        regime_embed_dim: int = 32,
        **_: Any,
    ):
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space
        self.features_dim = features_dim
        self.lstm_hidden_size = lstm_hidden_size
        self.n_lstm_layers = n_lstm_layers
        self.use_layer_norm = bool(use_layer_norm)
        self.activation_fn = _resolve_activation_fn(activation_fn)
        self.features_extractor = features_extractor
        self.regime_embed_dim = int(regime_embed_dim)

        if (
            isinstance(observation_space, spaces.Dict)
            and "portfolio" in observation_space.spaces
        ):
            self.portfolio_dim = int(
                np.prod(observation_space.spaces["portfolio"].shape)
            )
        else:
            self.portfolio_dim = 0

        if (
            isinstance(observation_space, spaces.Dict)
            and "regime" in observation_space.spaces
        ):
            self.regime_dim = int(
                np.prod(observation_space.spaces["regime"].shape)
            )
        else:
            self.regime_dim = 0

        if self.regime_dim > 0:
            self.regime_proj: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.regime_dim, self.regime_embed_dim),
                nn.LayerNorm(self.regime_embed_dim),
                self.activation_fn(),
            )
            self.regime_out_dim = self.regime_embed_dim
        else:
            self.regime_proj = None
            self.regime_out_dim = 0

        self.rnn_input_dim = self._compute_rnn_input_dim()
        self.lstm: Optional[nn.LSTM] = self._build_recurrent_module()

        head_in_dim = self._compute_head_input_dim()
        self.value_head = self._build_head(head_in_dim, val_head_arch, 1)
        self.advantage_head = self._build_head(
            head_in_dim, adv_head_arch, int(action_space.n)
        )

    def _compute_rnn_input_dim(self) -> int:
        return self.features_dim + self.regime_out_dim + self.portfolio_dim

    def _compute_head_input_dim(self) -> int:
        return self.lstm_hidden_size + self.regime_out_dim + self.portfolio_dim

    def _build_recurrent_module(self) -> Optional[nn.LSTM]:
        return nn.LSTM(
            input_size=self.rnn_input_dim,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.n_lstm_layers,
            batch_first=False,
        )

    def _build_head(
        self, in_dim: int, arch: Sequence[int], out_dim: int
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        curr = int(in_dim)
        for h_dim in arch:
            layers.append(nn.Linear(curr, int(h_dim)))
            if self.use_layer_norm:
                layers.append(nn.LayerNorm(int(h_dim)))
            layers.append(self.activation_fn())
            curr = int(h_dim)
        layers.append(nn.Linear(curr, out_dim))
        return nn.Sequential(*layers)

    def init_recurrent_state(
        self, batch_size: int, device: Optional[th.device] = None
    ) -> tuple[th.Tensor, ...]:
        dev = device if device is not None else next(self.parameters()).device
        shape = (self.n_lstm_layers, batch_size, self.lstm_hidden_size)
        return (
            th.zeros(shape, dtype=th.float32, device=dev),
            th.zeros(shape, dtype=th.float32, device=dev),
        )

    def _process_sequence(
        self,
        features: th.Tensor,
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
        """
        Do a forward pass in the LSTM network, resetting states when
        episode_starts is 1.
        """
        assert self.lstm is not None
        n_seq = lstm_states[0].shape[1]

        features_sequence = features.reshape(
            (n_seq, -1, self.rnn_input_dim)
        ).swapaxes(0, 1)
        episode_starts_seq = episode_starts.reshape((n_seq, -1)).swapaxes(0, 1)

        if th.all(episode_starts_seq == 0.0):
            lstm_output, next_states = self.lstm(
                features_sequence, (lstm_states[0], lstm_states[1])
            )
            lstm_output = th.flatten(
                lstm_output.transpose(0, 1), start_dim=0, end_dim=1
            )
            return lstm_output, next_states

        curr_states = (lstm_states[0], lstm_states[1])
        lstm_outputs = []
        for features_step, episode_start in zip(
            features_sequence, episode_starts_seq, strict=True
        ):
            hidden, curr_states = self.lstm(
                features_step.unsqueeze(dim=0),
                (
                    (1.0 - episode_start).view(1, n_seq, 1) * curr_states[0],
                    (1.0 - episode_start).view(1, n_seq, 1) * curr_states[1],
                ),
            )
            lstm_outputs.append(hidden)

        lstm_output = th.flatten(
            th.cat(lstm_outputs).transpose(0, 1), start_dim=0, end_dim=1
        )
        return lstm_output, curr_states

    def _extract_portfolio(
        self, obs: th.Tensor | dict[str, th.Tensor], batch_size: int, device: th.device
    ) -> Optional[th.Tensor]:
        if self.portfolio_dim <= 0:
            return None
        if isinstance(obs, dict) and "portfolio" in obs:
            return obs["portfolio"].float().view(batch_size, self.portfolio_dim)
        return th.zeros(
            (batch_size, self.portfolio_dim), dtype=th.float32, device=device
        )

    def _extract_regime_emb(
        self, obs: th.Tensor | dict[str, th.Tensor], batch_size: int, device: th.device
    ) -> Optional[th.Tensor]:
        if self.regime_proj is None or self.regime_dim <= 0:
            return None
        if isinstance(obs, dict) and "regime" in obs:
            raw = obs["regime"].float().view(batch_size, self.regime_dim)
        else:
            raw = th.zeros(
                (batch_size, self.regime_dim), dtype=th.float32, device=device
            )
        return self.regime_proj(raw)

    def _extract_features_and_portfolio(
        self, obs: th.Tensor | dict[str, th.Tensor]
    ) -> tuple[th.Tensor, Optional[th.Tensor]]:
        features = self.features_extractor(obs)
        portfolio = self._extract_portfolio(obs, features.shape[0], features.device)
        return features, portfolio

    def _extract_modalities(
        self, obs: th.Tensor | dict[str, th.Tensor]
    ) -> tuple[th.Tensor, Optional[th.Tensor], Optional[th.Tensor]]:
        features = self.features_extractor(obs)
        batch_size = features.shape[0]
        device = features.device
        regime_emb = self._extract_regime_emb(obs, batch_size, device)
        portfolio = self._extract_portfolio(obs, batch_size, device)
        return features, regime_emb, portfolio

    @staticmethod
    def _concat_modalities(*parts: Optional[th.Tensor]) -> th.Tensor:
        valid = [p for p in parts if p is not None]
        return valid[0] if len(valid) == 1 else th.cat(valid, dim=-1)

    def _dueling_q_and_value(
        self, head_input: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor]:
        value = self.value_head(head_input)
        advantages = self.advantage_head(head_input)
        q_values = value + (advantages - advantages.mean(dim=-1, keepdim=True))
        return q_values, value

    def forward(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
        features, regime_emb, portfolio = self._extract_modalities(obs)
        lstm_input = self._concat_modalities(features, regime_emb, portfolio)
        lstm_out, next_states = self._process_sequence(
            lstm_input, lstm_states, episode_starts
        )
        head_input = self._concat_modalities(lstm_out, regime_emb, portfolio)
        q_values, _ = self._dueling_q_and_value(head_input)
        return q_values, next_states

    def forward_actor_and_value(
        self, obs: th.Tensor | dict[str, th.Tensor]
    ) -> tuple[th.Tensor, th.Tensor]:
        """
        Stateless single-step forward helper for model decomposition /
        functional sensitivity probing. Returns (q_values, value).
        """
        batch_size = (
            int(next(iter(obs.values())).shape[0])
            if isinstance(obs, dict)
            else int(obs.shape[0])
        )
        device = (
            next(iter(obs.values())).device
            if isinstance(obs, dict)
            else obs.device
        )
        states = self.init_recurrent_state(batch_size, device=device)
        episode_starts = th.zeros(batch_size, dtype=th.float32, device=device)

        # Call subclass forward when overridden so FiLM / GTrXL / xLSTM paths execute
        if hasattr(self, "_forward_with_value"):
            q_values, _, value = self._forward_with_value(
                obs, states, episode_starts
            )
            return q_values, value
        if type(self).forward is not DdrqnQNetwork.forward:
            q_values, _ = self.forward(obs, states, episode_starts)
            value = q_values.max(dim=-1, keepdim=True).values
            return q_values, value

        features, regime_emb, portfolio = self._extract_modalities(obs)
        lstm_input = self._concat_modalities(features, regime_emb, portfolio)
        lstm_out, _ = self._process_sequence(lstm_input, states, episode_starts)
        head_input = self._concat_modalities(lstm_out, regime_emb, portfolio)
        return self._dueling_q_and_value(head_input)

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class DdrqnFiLMQNetwork(DdrqnQNetwork):
    """
    Variant 1 (Best fit for intraday causal DDRQN):
    FiLM regime/portfolio modulation over per-timeframe causal tokens +
    TFT-style Variable Scale Selection (VSN) + Gated Residual Network (GRN).
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_extractor: MultiScaleTimeframeExtractor,
        features_dim: int,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        film_hidden_dim: int = 64,
        grn_hidden_dim: int = 128,
        **kwargs: Any,
    ) -> None:
        assert isinstance(features_extractor, MultiScaleTimeframeExtractor), (
            "DdrqnFiLMQNetwork requires MultiScaleTimeframeExtractor"
        )
        self.num_scales = features_extractor.num_scales
        self.token_dim = features_extractor.token_dim
        self.film_hidden_dim = int(film_hidden_dim)
        self.grn_hidden_dim = int(grn_hidden_dim)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            features_extractor=features_extractor,
            features_dim=features_dim,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            **kwargs,
        )
        cond_dim = max(1, self.regime_out_dim + self.portfolio_dim)
        self.has_conditioning = (self.regime_out_dim + self.portfolio_dim) > 0
        film_out_dim = 2 * self.num_scales * self.token_dim
        self.film_generator = nn.Sequential(
            nn.Linear(cond_dim, self.film_hidden_dim),
            nn.LayerNorm(self.film_hidden_dim),
            self.activation_fn(),
            nn.Linear(self.film_hidden_dim, film_out_dim),
        )
        # Zero-init output so step 0 starts at exact identity modulation.
        nn.init.zeros_(self.film_generator[-1].weight)
        nn.init.zeros_(self.film_generator[-1].bias)

        self.scale_grns = nn.ModuleList([
            GatedResidualNetwork(
                input_dim=self.token_dim,
                hidden_dim=self.grn_hidden_dim,
                output_dim=self.token_dim,
                act_cls=self.activation_fn,
            )
            for _ in range(self.num_scales)
        ])
        router_ctx_dim = (
            self.lstm_hidden_size + self.regime_out_dim + self.portfolio_dim
        )
        self.vsn_router = GatedResidualNetwork(
            input_dim=self.num_scales * self.token_dim,
            hidden_dim=self.grn_hidden_dim,
            output_dim=self.num_scales,
            context_dim=router_ctx_dim,
            act_cls=self.activation_fn,
        )
        self.post_fusion_grn = GatedResidualNetwork(
            input_dim=self.token_dim + self.lstm_hidden_size,
            hidden_dim=self.grn_hidden_dim,
            output_dim=self.lstm_hidden_size,
            context_dim=self.regime_out_dim + self.portfolio_dim,
            act_cls=self.activation_fn,
        )
        self.last_scale_weights: Optional[th.Tensor] = None

    def _compute_rnn_input_dim(self) -> int:
        return (
            self.num_scales * self.token_dim
            + self.regime_out_dim
            + self.portfolio_dim
        )

    def _forward_with_value(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...], th.Tensor]:
        tokens = self.features_extractor.extract_scale_tokens(obs)  # (B, S, D)
        batch_size = tokens.shape[0]
        device = tokens.device
        regime_emb = self._extract_regime_emb(obs, batch_size, device)
        portfolio = self._extract_portfolio(obs, batch_size, device)

        if self.has_conditioning:
            cond = self._concat_modalities(regime_emb, portfolio)
        else:
            cond = th.zeros((batch_size, 1), dtype=th.float32, device=device)

        film_params = self.film_generator(cond).view(
            batch_size, 2, self.num_scales, self.token_dim
        )
        d_gamma = th.tanh(film_params[:, 0])
        beta = film_params[:, 1]
        mod_tokens = (1.0 + d_gamma) * tokens + beta  # (B, S, D)

        flat_mod = mod_tokens.flatten(start_dim=1)
        lstm_input = self._concat_modalities(flat_mod, regime_emb, portfolio)
        lstm_out, next_states = self._process_sequence(
            lstm_input, lstm_states, episode_starts
        )

        processed_scales = th.stack(
            [grn(mod_tokens[:, s]) for s, grn in enumerate(self.scale_grns)],
            dim=1,
        )  # (B, S, D)
        router_ctx = self._concat_modalities(lstm_out, regime_emb, portfolio)
        scale_weights = th.softmax(
            self.vsn_router(flat_mod, context=router_ctx), dim=-1
        )  # (B, S)
        self.last_scale_weights = scale_weights.detach()

        vsn_fused = (processed_scales * scale_weights.unsqueeze(-1)).sum(dim=1)
        ctx_only = (
            self._concat_modalities(regime_emb, portfolio)
            if self.has_conditioning
            else None
        )
        reasoning_vec = self.post_fusion_grn(
            th.cat([vsn_fused, lstm_out], dim=-1), context=ctx_only
        )
        head_input = self._concat_modalities(reasoning_vec, regime_emb, portfolio)
        q_values, value = self._dueling_q_and_value(head_input)
        return q_values, next_states, value

    def forward(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
        q_values, next_states, _ = self._forward_with_value(
            obs, lstm_states, episode_starts
        )
        return q_values, next_states


class DdrqnGTrXLQNetwork(DdrqnQNetwork):
    """
    Variant 2 (Closest direct relative to Step 4b):
    1-Pass (max 2) asymmetric Perceiver / GTrXL cross-attention querying a
    Context Token Bank [scale_tokens, regime_token, portfolio_token].
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_extractor: MultiScaleTimeframeExtractor,
        features_dim: int,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        n_gtrxl_passes: int = 1,
        n_attn_heads: int = 4,
        gtrxl_gate_bias: float = 2.0,
        attn_dropout: float = 0.05,
        **kwargs: Any,
    ) -> None:
        assert isinstance(features_extractor, MultiScaleTimeframeExtractor), (
            "DdrqnGTrXLQNetwork requires MultiScaleTimeframeExtractor"
        )
        passes = int(n_gtrxl_passes)
        if passes < 1 or passes > 2:
            raise ValueError(
                f"n_gtrxl_passes for DdrqnGTrXL must be 1 or 2, got {passes}"
            )
        self.num_scales = features_extractor.num_scales
        self.token_dim = features_extractor.token_dim
        self.n_gtrxl_passes = passes
        self.n_attn_heads = int(n_attn_heads)
        if self.token_dim % self.n_attn_heads != 0:
            raise ValueError(
                f"token_dim ({self.token_dim}) must be divisible by "
                f"n_attn_heads ({self.n_attn_heads})"
            )
        self.gtrxl_gate_bias = float(gtrxl_gate_bias)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            features_extractor=features_extractor,
            features_dim=features_dim,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            **kwargs,
        )
        d = self.token_dim
        self.regime_token_proj = nn.Linear(max(1, self.regime_out_dim), d)
        self.portfolio_token_proj = nn.Linear(max(1, self.portfolio_dim), d)

        n_bank = self.num_scales + 2
        self.token_type_emb = nn.Parameter(th.zeros(1, n_bank, d))
        self.pass_emb = nn.Parameter(th.zeros(self.n_gtrxl_passes, d))
        nn.init.normal_(self.token_type_emb, std=0.02)
        nn.init.normal_(self.pass_emb, std=0.02)

        q_in_dim = self.lstm_hidden_size + self.regime_out_dim + self.portfolio_dim
        self.query_init = nn.Sequential(
            nn.Linear(q_in_dim, d),
            nn.LayerNorm(d),
        )
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=self.n_attn_heads,
            dropout=float(attn_dropout),
            batch_first=True,
        )
        self.gate_attn = _GTrXLGate(d, gate_bias=self.gtrxl_gate_bias)
        self.ffn_norm = nn.LayerNorm(d)
        self.ffn = _SwiGLUFFN(d, expansion=2)
        self.gate_ffn = _GTrXLGate(d, gate_bias=self.gtrxl_gate_bias)

        self.last_attention_weights: Optional[th.Tensor] = None

    def _compute_rnn_input_dim(self) -> int:
        return (
            self.num_scales * self.token_dim
            + self.regime_out_dim
            + self.portfolio_dim
        )

    def _compute_head_input_dim(self) -> int:
        return self.token_dim + self.regime_out_dim + self.portfolio_dim

    def _forward_with_value(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...], th.Tensor]:
        scale_tokens = self.features_extractor.extract_scale_tokens(obs)
        batch_size = scale_tokens.shape[0]
        device = scale_tokens.device
        regime_emb = self._extract_regime_emb(obs, batch_size, device)
        portfolio = self._extract_portfolio(obs, batch_size, device)

        flat_scales = scale_tokens.flatten(start_dim=1)
        lstm_input = self._concat_modalities(flat_scales, regime_emb, portfolio)
        lstm_out, next_states = self._process_sequence(
            lstm_input, lstm_states, episode_starts
        )

        reg_raw = (
            regime_emb
            if regime_emb is not None
            else th.zeros((batch_size, 1), dtype=th.float32, device=device)
        )
        port_raw = (
            portfolio
            if portfolio is not None
            else th.zeros((batch_size, 1), dtype=th.float32, device=device)
        )
        reg_tok = self.regime_token_proj(reg_raw).unsqueeze(1)
        port_tok = self.portfolio_token_proj(port_raw).unsqueeze(1)
        bank = th.cat([scale_tokens, reg_tok, port_tok], dim=1) + self.token_type_emb
        kv = self.kv_norm(bank)

        z = self.query_init(
            self._concat_modalities(lstm_out, regime_emb, portfolio)
        ).unsqueeze(1)  # (B, 1, D)

        attn_per_pass: list[th.Tensor] = []
        for r in range(self.n_gtrxl_passes):
            q = self.q_norm(z + self.pass_emb[r].view(1, 1, -1))
            attn_out, attn_w = self.cross_attn(
                q, kv, kv, need_weights=True, average_attn_weights=True
            )
            z_mid = self.gate_attn(z, F.silu(attn_out))
            ffn_out = self.ffn(self.ffn_norm(z_mid))
            z = self.gate_ffn(z_mid, ffn_out)
            attn_per_pass.append(attn_w.squeeze(1))  # (B, S+2)

        self.last_attention_weights = th.stack(attn_per_pass, dim=1).detach()
        head_input = self._concat_modalities(z.squeeze(1), regime_emb, portfolio)
        q_values, value = self._dueling_q_and_value(head_input)
        return q_values, next_states, value

    def forward(
        self,
        obs: th.Tensor | dict[str, th.Tensor],
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
        q_values, next_states, _ = self._forward_with_value(
            obs, lstm_states, episode_starts
        )
        return q_values, next_states


class DdrqnxLSTMQNetwork(DdrqnQNetwork):
    """
    Variant 3 (Modern recurrent memory alternative):
    Replaces vanilla nn.LSTM with a stabilized exponential-gated Causal sLSTM
    stack over MultiScaleTimeframeExtractor + regime + portfolio modalities.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        features_extractor: MultiScaleTimeframeExtractor,
        features_dim: int,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        slstm_ffn_mult: int = 2,
        **kwargs: Any,
    ) -> None:
        self.slstm_ffn_mult = int(slstm_ffn_mult)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            features_extractor=features_extractor,
            features_dim=features_dim,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            **kwargs,
        )
        self._last_value: Optional[th.Tensor] = None

    def _build_recurrent_module(self) -> Optional[nn.LSTM]:
        self.slstm_stack = CausalSLSTMStack(
            input_size=self.rnn_input_dim,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.n_lstm_layers,
            ffn_mult=self.slstm_ffn_mult,
            act_cls=self.activation_fn,
        )
        return None

    def init_recurrent_state(
        self, batch_size: int, device: Optional[th.device] = None
    ) -> tuple[th.Tensor, ...]:
        dev = device if device is not None else next(self.parameters()).device
        return self.slstm_stack.init_state(batch_size, dev)

    def _process_sequence(
        self,
        features: th.Tensor,
        lstm_states: tuple[th.Tensor, ...],
        episode_starts: th.Tensor,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
        n_seq = lstm_states[0].shape[1]
        features_seq = features.reshape(
            (n_seq, -1, self.rnn_input_dim)
        ).swapaxes(0, 1)
        ep_seq = episode_starts.reshape((n_seq, -1)).swapaxes(0, 1)
        out_seq, next_states = self.slstm_stack(
            features_seq,
            (lstm_states[0], lstm_states[1], lstm_states[2], lstm_states[3]),
            ep_seq,
        )
        flat_out = th.flatten(out_seq.transpose(0, 1), start_dim=0, end_dim=1)
        return flat_out, next_states


class TimeCnnLstmDdrqnPolicy(BasePolicy):
    """
    TimeCnnLstmDdrqnPolicy is a recurrent DQN policy with Dueling heads
    and TimeCNN feature extractor.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        lr_schedule: Schedule,
        features_extractor_class: Type[BaseFeaturesExtractor] = TimeCNN,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.AdamW,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lstm_hidden_size: int = 64,
        n_lstm_layers: int = 1,
        val_head_arch: list[int] = [32],
        adv_head_arch: list[int] = [32],
        use_layer_norm: bool = False,
        activation_fn: Type[nn.Module] | str = nn.ReLU,
        regime_embed_dim: int = 32,
        **extra_q_net_kwargs: Any,
    ):
        extractor_kwargs = dict(features_extractor_kwargs or {})
        if features_extractor_class in (TimeCNN, MultiScaleTimeframeExtractor):
            extractor_kwargs.setdefault("use_layer_norm", use_layer_norm)
            extractor_kwargs.setdefault("activation_fn", activation_fn)

        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )
        self.lstm_hidden_size = lstm_hidden_size
        self.n_lstm_layers = n_lstm_layers
        self.val_head_arch = val_head_arch
        self.adv_head_arch = adv_head_arch
        self.use_layer_norm = bool(use_layer_norm)
        self.activation_fn = _resolve_activation_fn(activation_fn)
        self.regime_embed_dim = int(regime_embed_dim)
        self._extra_q_net_kwargs = dict(extra_q_net_kwargs)

        self.features_extractor = self.make_features_extractor()
        self.features_dim = self.features_extractor.features_dim

        self.q_net = self.make_q_net()
        self.q_net_target = self.make_q_net()
        self.q_net_target.load_state_dict(self.q_net.state_dict())
        self.q_net_target.set_training_mode(False)

        self.optimizer = self.optimizer_class(
            self.q_net.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def _q_net_class(self) -> Type[DdrqnQNetwork]:
        return DdrqnQNetwork

    def make_q_net(self) -> DdrqnQNetwork:
        features_extractor = self.make_features_extractor()
        q_cls = self._q_net_class()
        return q_cls(
            observation_space=self.observation_space,
            action_space=self.action_space,
            features_extractor=features_extractor,
            features_dim=self.features_dim,
            lstm_hidden_size=self.lstm_hidden_size,
            n_lstm_layers=self.n_lstm_layers,
            val_head_arch=self.val_head_arch,
            adv_head_arch=self.adv_head_arch,
            use_layer_norm=self.use_layer_norm,
            activation_fn=self.activation_fn,
            regime_embed_dim=self.regime_embed_dim,
            **self._extra_q_net_kwargs,
        ).to(self.device)

    def init_recurrent_state(
        self, batch_size: int, as_numpy: bool = False
    ) -> tuple[Any, ...]:
        states = self.q_net.init_recurrent_state(batch_size, device=self.device)
        if as_numpy:
            return tuple(s.detach().cpu().numpy() for s in states)
        return states

    @staticmethod
    def _batch_size_from_obs_tensor(
        obs_tensor: th.Tensor | dict[str, th.Tensor]
    ) -> int:
        if isinstance(obs_tensor, dict):
            first_tensor = next(iter(obs_tensor.values()))
            return int(first_tensor.shape[0])
        return int(obs_tensor.shape[0])

    def _apply_action_masks(
        self,
        q_values: th.Tensor,
        action_masks: Optional[np.ndarray | th.Tensor],
    ) -> tuple[th.Tensor, Optional[th.Tensor]]:
        if action_masks is None:
            return q_values, None
        mask_tensor = th.as_tensor(
            action_masks, dtype=th.bool, device=q_values.device
        ).view(-1, self.action_space.n)
        valid_rows = mask_tensor.any(dim=-1, keepdim=True)
        safe_mask = th.where(
            valid_rows, mask_tensor, th.ones_like(mask_tensor)
        )
        masked_q = q_values.masked_fill(~safe_mask, -1e8)
        return masked_q, safe_mask

    def predict(
        self,
        observation: Any,
        state: Optional[tuple[np.ndarray, ...]] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
        temperature: float = 1.0,
        action_masks: Optional[np.ndarray | th.Tensor] = None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        self.set_training_mode(False)

        with th.no_grad():
            if isinstance(observation, th.Tensor):
                obs_tensor: th.Tensor | dict[str, th.Tensor] = observation.to(
                    self.device
                )
                vectorized_env = True
            elif isinstance(observation, dict) and all(
                isinstance(v, th.Tensor) for v in observation.values()
            ):
                obs_tensor = {
                    k: v.to(self.device) for k, v in observation.items()
                }
                vectorized_env = True
            else:
                obs_tensor, vectorized_env = self.obs_to_tensor(observation)

            n_envs = self._batch_size_from_obs_tensor(obs_tensor)

            if state is None:
                state_tensor = self.q_net.init_recurrent_state(
                    n_envs, device=self.device
                )
            else:
                state_tensor = tuple(
                    th.as_tensor(s, dtype=th.float32, device=self.device)
                    for s in state
                )

            if episode_start is None:
                episode_start_tensor = th.zeros(n_envs, device=self.device)
            else:
                episode_start_tensor = th.as_tensor(
                    episode_start, device=self.device
                ).float()

            q_values, next_state_tensor = self.q_net(
                obs_tensor, state_tensor, episode_start_tensor
            )

            safe_q = (
                q_values
                if th.isfinite(q_values).all()
                else th.nan_to_num(
                    q_values, nan=0.0, posinf=50.0, neginf=-50.0
                )
            )
            masked_q, safe_mask = self._apply_action_masks(
                safe_q, action_masks
            )

            if not deterministic:
                temp = max(float(temperature), 1e-4)
                logits = masked_q.float() / temp
                if safe_mask is not None:
                    logits = logits.masked_fill(~safe_mask, -1e8)
                logits = logits - logits.max(dim=-1, keepdim=True).values
                probs = th.softmax(logits, dim=-1)
                if safe_mask is not None:
                    probs = probs * safe_mask.float()
                    row_sums = probs.sum(dim=-1, keepdim=True)
                    probs = th.where(
                        row_sums > 0,
                        probs / row_sums.clamp(min=1e-8),
                        safe_mask.float()
                        / safe_mask.float().sum(dim=-1, keepdim=True).clamp(
                            min=1.0
                        ),
                    )
                elif (
                    not th.isfinite(probs).all()
                    or not (probs.sum(dim=-1) > 0).all()
                ):
                    probs = th.full_like(
                        probs, 1.0 / float(self.action_space.n)
                    )
                actions_tensor = th.multinomial(
                    probs, num_samples=1
                ).squeeze(dim=-1)
            else:
                actions_tensor = masked_q.argmax(dim=-1)

            cleaned_states = []
            for s_t in next_state_tensor:
                if not th.isfinite(s_t).all():
                    s_t = th.nan_to_num(s_t, nan=0.0, posinf=1.0, neginf=-1.0)
                cleaned_states.append(s_t.cpu().numpy())

            actions = actions_tensor.cpu().numpy().reshape(
                (-1, *self.action_space.shape)
            )
            if not vectorized_env:
                actions = actions.squeeze(axis=0)

        return actions, tuple(cleaned_states)

    def _predict(
        self,
        observation: th.Tensor | dict[str, th.Tensor],
        deterministic: bool = True,
    ) -> th.Tensor:
        n_envs = self._batch_size_from_obs_tensor(observation)
        state = self.q_net.init_recurrent_state(n_envs, device=self.device)
        episode_start = th.zeros(n_envs, device=self.device)
        q_values, _ = self.q_net(observation, state, episode_start)
        return q_values.argmax(dim=-1)

    def set_training_mode(self, mode: bool) -> None:
        self.q_net.train(mode)
        self.training = mode


class DdrqnFiLMPolicy(TimeCnnLstmDdrqnPolicy):
    """DdrqnFiLM policy: FiLM regime modulation + VSN scale routing + GRN."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        lr_schedule: Schedule,
        features_extractor_class: Type[
            BaseFeaturesExtractor
        ] = MultiScaleTimeframeExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.AdamW,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        film_hidden_dim: int = 64,
        grn_hidden_dim: int = 128,
    ) -> None:
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            film_hidden_dim=film_hidden_dim,
            grn_hidden_dim=grn_hidden_dim,
        )

    def _q_net_class(self) -> Type[DdrqnQNetwork]:
        return DdrqnFiLMQNetwork


class DdrqnGTrXLPolicy(TimeCnnLstmDdrqnPolicy):
    """DdrqnGTrXL policy: 1-pass (max 2) asymmetric Perceiver / GTrXL."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        lr_schedule: Schedule,
        features_extractor_class: Type[
            BaseFeaturesExtractor
        ] = MultiScaleTimeframeExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.AdamW,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        n_gtrxl_passes: int = 1,
        n_attn_heads: int = 4,
        gtrxl_gate_bias: float = 2.0,
        attn_dropout: float = 0.05,
    ) -> None:
        self.n_gtrxl_passes = int(n_gtrxl_passes)
        self.n_attn_heads = int(n_attn_heads)
        self.gtrxl_gate_bias = float(gtrxl_gate_bias)
        self.attn_dropout = float(attn_dropout)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            n_gtrxl_passes=self.n_gtrxl_passes,
            n_attn_heads=self.n_attn_heads,
            gtrxl_gate_bias=self.gtrxl_gate_bias,
            attn_dropout=self.attn_dropout,
        )

    def _q_net_class(self) -> Type[DdrqnQNetwork]:
        return DdrqnGTrXLQNetwork


class DdrqnxLSTMPolicy(TimeCnnLstmDdrqnPolicy):
    """DdrqnxLSMT / DdrqnxLSTM policy: stabilized exponential-gated Causal sLSTM."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        lr_schedule: Schedule,
        features_extractor_class: Type[
            BaseFeaturesExtractor
        ] = MultiScaleTimeframeExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.AdamW,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        slstm_ffn_mult: int = 2,
    ) -> None:
        self.slstm_ffn_mult = int(slstm_ffn_mult)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            slstm_ffn_mult=self.slstm_ffn_mult,
        )

    def _q_net_class(self) -> Type[DdrqnQNetwork]:
        return DdrqnxLSTMQNetwork


class CausalCnnLstmDdrqnPolicy(TimeCnnLstmDdrqnPolicy):
    """
    CausalCnnLstmDdrqnPolicy: Per-timeframe causal 1D dilated CNN extractor
    (MultiScaleTimeframeExtractor) paired directly with fused CuDNN nn.LSTM
    and Dueling Q-heads (DdrqnQNetwork).
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Discrete,
        lr_schedule: Schedule,
        features_extractor_class: Type[
            BaseFeaturesExtractor
        ] = MultiScaleTimeframeExtractor,
        features_extractor_kwargs: Optional[dict[str, Any]] = None,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.AdamW,
        optimizer_kwargs: Optional[dict[str, Any]] = None,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 2,
        val_head_arch: list[int] = [128, 64],
        adv_head_arch: list[int] = [128, 64],
        use_layer_norm: bool = True,
        activation_fn: Type[nn.Module] | str = nn.SiLU,
        regime_embed_dim: int = 32,
        **extra_q_net_kwargs: Any,
    ) -> None:
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            val_head_arch=val_head_arch,
            adv_head_arch=adv_head_arch,
            use_layer_norm=use_layer_norm,
            activation_fn=activation_fn,
            regime_embed_dim=regime_embed_dim,
            **extra_q_net_kwargs,
        )
