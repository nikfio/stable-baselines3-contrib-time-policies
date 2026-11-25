import math
from typing import Any, Sequence, Type

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    MlpExtractor,
    NatureCNN,
)
from stable_baselines3.common.type_aliases import Schedule
from torch import nn
from torch.utils.checkpoint import checkpoint

from sb3_contrib.common.recurrent.type_aliases import RNNStates


class MultiLayerVarLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: list[int], **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.hidden_size = max(hidden_sizes)
        
        layers = []
        current_input_size = input_size
        for h_size in hidden_sizes:
            layers.append(nn.LSTM(current_input_size, h_size, num_layers=1, **kwargs))
            current_input_size = h_size
        self.layers = nn.ModuleList(layers)

    def forward(self, x: th.Tensor, states: tuple[th.Tensor, th.Tensor] | None = None) -> tuple[th.Tensor, tuple[th.Tensor, th.Tensor]]:
        seq_len, batch_size, _ = x.shape
        
        if states is None:
            h_out = x.new_zeros(self.num_layers, batch_size, self.hidden_size)
            c_out = x.new_zeros(self.num_layers, batch_size, self.hidden_size)
        else:
            h_out, c_out = states
            
        new_h = x.new_zeros(self.num_layers, batch_size, self.hidden_size)
        new_c = x.new_zeros(self.num_layers, batch_size, self.hidden_size)
        
        current_input = x
        for i, layer in enumerate(self.layers):
            h_i = h_out[i, :, :self.hidden_sizes[i]].unsqueeze(0)
            c_i = c_out[i, :, :self.hidden_sizes[i]].unsqueeze(0)
            
            output, (next_h_i, next_c_i) = layer(current_input, (h_i, c_i))
            
            new_h[i, :, :self.hidden_sizes[i]] = next_h_i.squeeze(0)
            new_c[i, :, :self.hidden_sizes[i]] = next_c_i.squeeze(0)
            
            current_input = output
            
        return current_input, (new_h, new_c)


class RecurrentActorCriticPolicy(ActorCriticPolicy):
    """
    Recurrent policy class for actor-critic algorithms (has both policy and value prediction).
    To be used with A2C, PPO and the likes.
    It assumes that both the actor and the critic LSTM
    have the same architecture.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param share_features_extractor: If True, the features extractor is shared between the policy and value networks.
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    :param lstm_hidden_size: Number of hidden units for each LSTM layer.
    :param n_lstm_layers: Number of LSTM layers.
    :param shared_lstm: Whether the LSTM is shared between the actor and the critic
        (in that case, only the actor gradient is used)
        By default, the actor and the critic have two separate LSTM.
    :param enable_critic_lstm: Use a seperate LSTM for the critic.
    :param lstm_kwargs: Additional keyword arguments to pass the the LSTM
        constructor.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        lstm_hidden_size: int | list[int] = 256,
        n_lstm_layers: int = 1,
        shared_lstm: bool = False,
        enable_critic_lstm: bool = True,
        lstm_kwargs: dict[str, Any] | None = None,
    ):
        if isinstance(lstm_hidden_size, list):
            self.lstm_output_dim = lstm_hidden_size[-1]
            max_lstm_hidden_size = max(lstm_hidden_size)
            n_lstm_layers = len(lstm_hidden_size)
        else:
            self.lstm_output_dim = lstm_hidden_size
            max_lstm_hidden_size = lstm_hidden_size

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
        )

        self.lstm_kwargs = lstm_kwargs or {}
        self.shared_lstm = shared_lstm
        self.enable_critic_lstm = enable_critic_lstm
        
        if isinstance(lstm_hidden_size, list):
            self.lstm_actor = MultiLayerVarLSTM(
                self.features_dim,
                lstm_hidden_size,
                **self.lstm_kwargs,
            )
        else:
            self.lstm_actor = nn.LSTM(
                self.features_dim,
                lstm_hidden_size,
                num_layers=n_lstm_layers,
                **self.lstm_kwargs,
            )
        # For the predict() method, to initialize hidden states
        # (n_lstm_layers, batch_size, lstm_hidden_size)
        self.lstm_hidden_state_shape = (n_lstm_layers, 1, max_lstm_hidden_size)
        self.critic = None
        self.lstm_critic = None
        assert not (
            self.shared_lstm and self.enable_critic_lstm
        ), "You must choose between shared LSTM, seperate or no LSTM for the critic."

        assert not (
            self.shared_lstm and not self.share_features_extractor
        ), "If the features extractor is not shared, the LSTM cannot be shared."

        # No LSTM for the critic, we still need to convert
        # output of features extractor to the correct size
        # (size of the output of the actor lstm)
        if not (self.shared_lstm or self.enable_critic_lstm):
            self.critic = nn.Linear(self.features_dim, self.lstm_output_dim)

        # Use a separate LSTM for the critic
        if self.enable_critic_lstm:
            if isinstance(lstm_hidden_size, list):
                self.lstm_critic = MultiLayerVarLSTM(
                    self.features_dim,
                    lstm_hidden_size,
                    **self.lstm_kwargs,
                )
            else:
                self.lstm_critic = nn.LSTM(
                    self.features_dim,
                    lstm_hidden_size,
                    num_layers=n_lstm_layers,
                    **self.lstm_kwargs,
                )

        # Setup optimizer with initial learning rate
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _build_mlp_extractor(self) -> None:
        """
        Create the policy and value networks.
        Part of the layers can be shared.
        """
        self.mlp_extractor = MlpExtractor(
            self.lstm_output_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

    @staticmethod
    def _process_sequence(
        features: th.Tensor,
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
        lstm: nn.LSTM,
    ) -> tuple[th.Tensor, th.Tensor]:
        """
        Do a forward pass in the LSTM network.

        :param features: Input tensor
        :param lstm_states: previous hidden and cell states of the LSTM, respectively
        :param episode_starts: Indicates when a new episode starts,
            in that case, we need to reset LSTM states.
        :param lstm: LSTM object.
        :return: LSTM output and updated LSTM states.
        """
        # LSTM logic
        # (sequence length, batch size, features dim)
        # (batch size = n_envs for data collection or n_seq when doing gradient update)
        n_seq = lstm_states[0].shape[1]
        # Batch to sequence
        # (padded batch size, features_dim) -> (n_seq, max length, features_dim) -> (max length, n_seq, features_dim)
        # note: max length (max sequence length) is always 1 during data collection
        features_sequence = features.reshape((n_seq, -1, lstm.input_size)).swapaxes(0, 1)
        episode_starts = episode_starts.reshape((n_seq, -1)).swapaxes(0, 1)

        # If we don't have to reset the state in the middle of a sequence
        # we can avoid the for loop, which speeds up things
        if th.all(episode_starts == 0.0):
            lstm_output, lstm_states = lstm(features_sequence, lstm_states)
            lstm_output = th.flatten(lstm_output.transpose(0, 1), start_dim=0, end_dim=1)
            return lstm_output, lstm_states

        lstm_output = []
        # Iterate over the sequence
        for features, episode_start in zip(features_sequence, episode_starts, strict=True):
            hidden, lstm_states = lstm(
                features.unsqueeze(dim=0),
                (
                    # Reset the states at the beginning of a new episode
                    (1.0 - episode_start).view(1, n_seq, 1) * lstm_states[0],
                    (1.0 - episode_start).view(1, n_seq, 1) * lstm_states[1],
                ),
            )
            lstm_output += [hidden]
        # Sequence to batch
        # (sequence length, n_seq, lstm_out_dim) -> (batch_size, lstm_out_dim)
        lstm_output = th.flatten(th.cat(lstm_output).transpose(0, 1), start_dim=0, end_dim=1)
        return lstm_output, lstm_states

    def forward(
        self,
        obs: th.Tensor,
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, RNNStates]:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation. Observation
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value and log probability of the action
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features  # alis
        else:
            pi_features, vf_features = features
        # latent_pi, latent_vf = self.mlp_extractor(features)
        latent_pi, lstm_states_pi = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, lstm_states_vf = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            # Re-use LSTM features but do not backpropagate
            latent_vf = latent_pi.detach()
            lstm_states_vf = (lstm_states_pi[0].detach(), lstm_states_pi[1].detach())
        else:
            # Critic only has a feedforward network
            latent_vf = self.critic(vf_features)
            lstm_states_vf = lstm_states_pi

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        # Evaluate the values for the given observations
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc])
        return actions, values, log_prob, RNNStates(lstm_states_pi, lstm_states_vf)

    def get_distribution(
        self,
        obs: th.Tensor,
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> tuple[Distribution, tuple[th.Tensor, ...]]:
        """
        Get the current policy distribution given the observations.

        :param obs: Observation.
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: the action distribution and new hidden states.
        """
        # Call the method from the parent of the parent class
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        latent_pi, lstm_states = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        return self._get_action_dist_from_latent(latent_pi), lstm_states

    def predict_values(
        self,
        obs: th.Tensor,
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
    ) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation.
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: the estimated values.
        """
        # Call the method from the parent of the parent class
        features = super(ActorCriticPolicy, self).extract_features(obs, self.vf_features_extractor)

        if self.lstm_critic is not None:
            latent_vf, _ = self._process_sequence(features, lstm_states, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            # Use LSTM from the actor
            latent_pi, _ = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(features)

        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        return self.value_net(latent_vf)

    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor, lstm_states: RNNStates, episode_starts: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation.
        :param actions:
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features  # alias
        else:
            pi_features, vf_features = features
        latent_pi, _ = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, _ = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(vf_features)

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()

    def _predict(
        self,
        observation: th.Tensor,
        lstm_states: tuple[th.Tensor, th.Tensor],
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple[th.Tensor, tuple[th.Tensor, ...]]:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy and hidden states of the RNN
        """
        distribution, lstm_states = self.get_distribution(observation, lstm_states, episode_starts)
        return distribution.get_actions(deterministic=deterministic), lstm_states

    def predict(
        self,
        observation: np.ndarray | dict[str, np.ndarray],
        state: tuple[np.ndarray, ...] | None = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
        # Switch to eval mode (this affects batch norm / dropout)
        self.set_training_mode(False)

        observation, vectorized_env = self.obs_to_tensor(observation)

        if isinstance(observation, dict):
            n_envs = observation[next(iter(observation.keys()))].shape[0]
        else:
            n_envs = observation.shape[0]
        # state : (n_layers, n_envs, dim)
        if state is None:
            # Initialize hidden states to zeros
            state = np.concatenate([np.zeros(self.lstm_hidden_state_shape) for _ in range(n_envs)], axis=1)
            state = (state, state)

        if episode_start is None:
            episode_start = np.array([False for _ in range(n_envs)])

        with th.no_grad():
            # Convert to PyTorch tensors
            states = th.tensor(state[0], dtype=th.float32, device=self.device), th.tensor(
                state[1], dtype=th.float32, device=self.device
            )
            episode_starts = th.tensor(episode_start, dtype=th.float32, device=self.device)
            actions, states = self._predict(
                observation, lstm_states=states, episode_starts=episode_starts, deterministic=deterministic
            )
            states = (states[0].cpu().numpy(), states[1].cpu().numpy())

        # Convert to numpy
        actions = actions.cpu().numpy().reshape((-1, *self.action_space.shape))  # type: ignore[assignment]

        if isinstance(self.action_space, spaces.Box):
            if self.squash_output:
                # Rescale to proper domain when using squashing
                actions = self.unscale_action(actions)
            else:
                # Actions could be on arbitrary scale, so clip the actions to avoid
                # out of bound error (e.g. if sampling from a Gaussian distribution)
                actions = np.clip(actions, self.action_space.low, self.action_space.high)

        # Remove batch dimension if needed
        if not vectorized_env:
            actions = actions.squeeze(axis=0)

        return actions, states


class RecurrentActorCriticCnnPolicy(RecurrentActorCriticPolicy):
    """
    CNN recurrent policy class for actor-critic algorithms (has both policy and value prediction).
    Used by A2C, PPO and the likes.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param share_features_extractor: If True, the features extractor is shared between the policy and value networks.
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    :param lstm_hidden_size: Number of hidden units for each LSTM layer.
    :param n_lstm_layers: Number of LSTM layers.
    :param shared_lstm: Whether the LSTM is shared between the actor and the critic.
        By default, only the actor has a recurrent network.
    :param enable_critic_lstm: Use a seperate LSTM for the critic.
    :param lstm_kwargs: Additional keyword arguments to pass the the LSTM
        constructor.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = NatureCNN,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        lstm_hidden_size: int = 256,
        n_lstm_layers: int = 1,
        shared_lstm: bool = False,
        enable_critic_lstm: bool = True,
        lstm_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            lstm_hidden_size,
            n_lstm_layers,
            shared_lstm,
            enable_critic_lstm,
            lstm_kwargs,
        )


class RecurrentMultiInputActorCriticPolicy(RecurrentActorCriticPolicy):
    """
    MultiInputActorClass policy class for actor-critic algorithms (has both policy and value prediction).
    Used by A2C, PPO and the likes.

    :param observation_space: Observation space
    :param action_space: Action space
    :param lr_schedule: Learning rate schedule (could be constant)
    :param net_arch: The specification of the policy and value networks.
    :param activation_fn: Activation function
    :param ortho_init: Whether to use or not orthogonal initialization
    :param use_sde: Whether to use State Dependent Exploration or not
    :param log_std_init: Initial value for the log standard deviation
    :param full_std: Whether to use (n_features x n_actions) parameters
        for the std instead of only (n_features,) when using gSDE
    :param use_expln: Use ``expln()`` function instead of ``exp()`` to ensure
        a positive standard deviation (cf paper). It allows to keep variance
        above zero and prevent it from growing too fast. In practice, ``exp()`` is usually enough.
    :param squash_output: Whether to squash the output using a tanh function,
        this allows to ensure boundaries when using gSDE.
    :param features_extractor_class: Features extractor to use.
    :param features_extractor_kwargs: Keyword arguments
        to pass to the features extractor.
    :param share_features_extractor: If True, the features extractor is shared between the policy and value networks.
    :param normalize_images: Whether to normalize images or not,
         dividing by 255.0 (True by default)
    :param optimizer_class: The optimizer to use,
        ``th.optim.Adam`` by default
    :param optimizer_kwargs: Additional keyword arguments,
        excluding the learning rate, to pass to the optimizer
    :param lstm_hidden_size: Number of hidden units for each LSTM layer.
    :param n_lstm_layers: Number of LSTM layers.
    :param shared_lstm: Whether the LSTM is shared between the actor and the critic.
        By default, only the actor has a recurrent network.
    :param enable_critic_lstm: Use a seperate LSTM for the critic.
    :param lstm_kwargs: Additional keyword arguments to pass the the LSTM
        constructor.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        full_std: bool = True,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: type[BaseFeaturesExtractor] = CombinedExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        lstm_hidden_size: int = 256,
        n_lstm_layers: int = 1,
        shared_lstm: bool = False,
        enable_critic_lstm: bool = True,
        lstm_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            full_std,
            use_expln,
            squash_output,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            lstm_hidden_size,
            n_lstm_layers,
            shared_lstm,
            enable_critic_lstm,
            lstm_kwargs,
        )


def _resolve_activation_fn(
    activation_fn: Type[nn.Module] | str | None,
) -> Type[nn.Module]:
    """Resolve activation function class from string name or Module type."""
    if activation_fn is None:
        return nn.ReLU
    if isinstance(activation_fn, str):
        mapping: dict[str, Type[nn.Module]] = {
            "relu": nn.ReLU,
            "silu": nn.SiLU,
            "swish": nn.SiLU,
            "gelu": nn.GELU,
            "elu": nn.ELU,
            "tanh": nn.Tanh,
            "leaky_relu": nn.LeakyReLU,
        }
        return mapping.get(activation_fn.strip().lower(), nn.SiLU)
    return activation_fn


class PerFeatureLinear(nn.Module):
    """Batched per-feature linear projection for transposed tensors (B, F, C, H)."""

    def __init__(self, num_features: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            th.empty(self.num_features, self.in_features, self.out_features)
        )
        self.bias = nn.Parameter(th.empty(self.num_features, self.out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
        for f_idx in range(self.num_features):
            tmp = th.empty(self.out_features, self.in_features)
            nn.init.kaiming_uniform_(tmp, a=math.sqrt(5))
            self.weight.data[f_idx].copy_(tmp.t())
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: th.Tensor) -> th.Tensor:
        proj = th.einsum("bfch,fho->bfco", x, self.weight)
        return proj + self.bias.view(1, self.num_features, 1, self.out_features)


class PerFeatureLayerNorm(nn.Module):
    """Per-feature affine LayerNorm over the trailing embedding dimension."""

    def __init__(self, num_features: int, normalized_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.normalized_dim = int(normalized_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(th.ones(1, self.num_features, 1, self.normalized_dim))
        self.bias = nn.Parameter(th.zeros(1, self.num_features, 1, self.normalized_dim))

    def forward(self, x: th.Tensor) -> th.Tensor:
        x_fp32 = x.float()
        mean = x_fp32.mean(dim=-1, keepdim=True)
        var = x_fp32.var(dim=-1, unbiased=False, keepdim=True)
        normed = (x_fp32 - mean) * th.rsqrt(var + self.eps)
        return normed.to(dtype=x.dtype) * self.weight + self.bias


class PerFeatureFC(nn.Module):
    """Per-feature temporal projection stack for transposed TimeCNN inputs (B, F, C, H)."""

    def __init__(
        self,
        num_features: int,
        in_features: int,
        fc_layers: list[int],
        use_layer_norm: bool = False,
        act_cls: Type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        curr = int(in_features)
        for out_features in fc_layers:
            modules.append(PerFeatureLinear(num_features, curr, out_features))
            if use_layer_norm:
                modules.append(PerFeatureLayerNorm(num_features, out_features))
            modules.append(act_cls())
            curr = int(out_features)
        self.net = nn.Sequential(*modules)

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.net(x)


class TimeCNN(BaseFeaturesExtractor):
    """
    2D CNN Features Extractor for time-series / windowed observations.
    Expects observations of shape (horizon_backward, num_candles, 4) or
    a spaces.Dict containing a 3D 'market' Box.
    Convolves along both the horizon_backward (time) and num_candles dimensions.
    """
    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int | None = None,
        cnn_layers: list[int] | None = None,
        n_cnn_layers: int = 2,
        fc_layers: list[int] | None = None,
        enable_fc: bool = True,
        use_layer_norm: bool = False,
        activation_fn: Type[nn.Module] | str = nn.ReLU,
        per_feature_fc: bool = False,
        feature_dropout_p: float = 0.0,
    ):
        if isinstance(observation_space, spaces.Dict):
            assert "market" in observation_space.spaces, (
                f"TimeCNN with spaces.Dict requires a 'market' key, "
                f"got keys {list(observation_space.spaces.keys())}"
            )
            market_space = observation_space.spaces["market"]
        else:
            market_space = observation_space

        assert isinstance(market_space, spaces.Box), (
            f"TimeCNN market space must be spaces.Box, not {market_space}"
        )
        assert len(market_space.shape) == 3, (
            f"TimeCNN expects a 3D market observation space, got shape {market_space.shape}"
        )

        act_cls = _resolve_activation_fn(activation_fn)
        self.use_layer_norm = bool(use_layer_norm)
        self.activation_fn = act_cls
        
        if cnn_layers is None:
            cnn_layers = []
            for i in range(n_cnn_layers):
                if i == 0:
                    out_channels = 64
                else:
                    out_channels = min(512, 64 * (2 ** i))
                cnn_layers.append(out_channels)
                
        # Detect layout transposition based on shape comparison
        # Default: (horizon_backward, num_candles, num_features)
        # Transposed: (num_features, num_candles, horizon_backward)
        is_transposed = (market_space.shape[0] < market_space.shape[2])
        if is_transposed:
            num_features, num_candles, horizon_backward = market_space.shape
        else:
            horizon_backward, num_candles, num_features = market_space.shape

        self.is_transposed = is_transposed
        self.enable_fc = enable_fc
        self.num_features = num_features
        self.per_feature_fc = bool(per_feature_fc)
        self.feature_dropout_p = float(feature_dropout_p)

        if not (0.0 <= self.feature_dropout_p < 1.0):
            raise ValueError(
                f"feature_dropout_p must be in [0.0, 1.0), got {self.feature_dropout_p}"
            )
        if self.per_feature_fc and (not is_transposed or not enable_fc):
            raise ValueError(
                "per_feature_fc=True requires transposed layout (num_features < horizon_backward) "
                "and enable_fc=True."
            )

        # Fully connected stage
        fc_seq: nn.Module | None = None
        if enable_fc:
            if fc_layers is None:
                fc_layers = [64]

            if self.per_feature_fc:
                fc_seq = PerFeatureFC(
                    num_features=num_features,
                    in_features=horizon_backward,
                    fc_layers=fc_layers,
                    use_layer_norm=self.use_layer_norm,
                    act_cls=act_cls,
                )
                current_channels = fc_layers[-1]
            else:
                fc_modules: list[nn.Module] = []
                current_features = horizon_backward if is_transposed else num_features
                for out_features in fc_layers:
                    fc_modules.append(nn.Linear(current_features, out_features))
                    if self.use_layer_norm:
                        fc_modules.append(nn.LayerNorm(out_features))
                    fc_modules.append(act_cls())
                    current_features = out_features
                fc_seq = nn.Sequential(*fc_modules)
                current_channels = current_features
        else:
            current_channels = num_features
        
        layers: list[nn.Module] = []
        if enable_fc:
            if is_transposed:
                current_height = num_features
                current_width = num_candles
            else:
                current_height = horizon_backward
                current_width = num_candles
        else:
            if is_transposed:
                current_height = num_candles
                current_width = horizon_backward
            else:
                current_height = horizon_backward
                current_width = num_candles
        
        for i, out_channels in enumerate(cnn_layers):
            kernel_size = 5 if i == 0 else 3
            padding = kernel_size // 2
            
            layers.append(
                nn.Conv2d(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding
                )
            )
            layers.append(act_cls())
            
            # MaxPool2d pooling only when height/width is large enough to avoid shrinking to 0
            pool_h = 2 if current_height >= 4 else 1
            pool_w = 2 if current_width >= 4 else 1
            if pool_h > 1 or pool_w > 1:
                layers.append(nn.MaxPool2d(kernel_size=(pool_h, pool_w)))
                current_height = current_height // pool_h
                current_width = current_width // pool_w
                
            current_channels = out_channels
            
        layers.append(nn.Flatten())
        cnn_seq = nn.Sequential(*layers)
        
        # Resolve flattened size dynamically using local cnn_seq and fc_stage
        with th.no_grad():
            dummy = th.as_tensor(market_space.sample()[None]).float()
            if fc_seq is not None:
                dummy_fc = fc_seq(dummy)
                cnn_input = dummy_fc.permute(0, 3, 1, 2)
            else:
                if is_transposed:
                    cnn_input = dummy
                else:
                    cnn_input = dummy.permute(0, 3, 1, 2)
            n_flatten = cnn_seq(cnn_input).shape[1]
            
        features_dim_resolved = n_flatten if features_dim is None else features_dim
        super().__init__(observation_space, features_dim_resolved)
        
        self.is_transposed = is_transposed
        self.enable_fc = enable_fc
        self.num_features = num_features
        self.per_feature_fc = bool(per_feature_fc)
        self.feature_dropout_p = float(feature_dropout_p)
        self.register_buffer("_feature_mask", None, persistent=False)
        self.fc_stage = fc_seq
        self.cnn = cnn_seq
        if features_dim is None:
            self.linear = nn.Identity()
        else:
            proj_layers: list[nn.Module] = [nn.Linear(n_flatten, features_dim)]
            if self.use_layer_norm:
                proj_layers.append(nn.LayerNorm(features_dim))
            proj_layers.append(act_cls())
            self.linear = nn.Sequential(*proj_layers)

    def set_feature_mask(
        self, mask: Sequence[float] | np.ndarray | th.Tensor | None
    ) -> None:
        """Set or clear a non-persistent runtime feature mask of shape (num_features,)."""
        if mask is None:
            self._feature_mask = None
            return
        mask_t = th.as_tensor(mask, dtype=th.float32).detach().clone()
        if mask_t.ndim != 1 or mask_t.shape[0] != self.num_features:
            raise ValueError(
                f"Expected 1D feature mask of length {self.num_features}, got shape {tuple(mask_t.shape)}"
            )
        self._feature_mask = mask_t

    def clear_feature_mask(self) -> None:
        """Clear any active runtime feature mask."""
        self._feature_mask = None

    def get_feature_mask(self) -> th.Tensor | None:
        """Return a copy of the current runtime feature mask (num_features,) or None."""
        if self._feature_mask is None:
            return None
        return self._feature_mask.detach().clone()

    def _apply_feature_gates(self, x: th.Tensor, feature_dim: int) -> th.Tensor:
        """Apply optional training single-feature dropout and runtime eval mask."""
        out = x
        if self.training and self.feature_dropout_p > 0.0 and self.num_features > 1:
            batch_size = out.shape[0]
            drop_trigger = th.rand(batch_size, device=out.device) < self.feature_dropout_p
            if drop_trigger.any():
                drop_idx = th.randint(
                    0, self.num_features, (batch_size,), device=out.device
                )
                scale = float(self.num_features) / float(self.num_features - 1)
                gate = th.ones(
                    (batch_size, self.num_features), device=out.device, dtype=out.dtype
                )
                trig_rows = th.nonzero(drop_trigger, as_tuple=False).squeeze(-1)
                gate[trig_rows] = scale
                gate[trig_rows, drop_idx[trig_rows]] = 0.0
                view_shape = [1] * out.ndim
                view_shape[0] = batch_size
                view_shape[feature_dim] = self.num_features
                out = out * gate.view(*view_shape)

        if self._feature_mask is not None:
            view_shape = [1] * out.ndim
            view_shape[feature_dim] = self.num_features
            mask = self._feature_mask.to(device=out.device, dtype=out.dtype).view(
                *view_shape
            )
            out = out * mask
        return out

    def forward(self, observations: th.Tensor | dict[str, th.Tensor]) -> th.Tensor:
        if isinstance(observations, dict):
            market_obs = observations["market"]
        else:
            market_obs = observations

        # Pass observations through the fully connected stage and CNN stage.
        # Use PyTorch gradient checkpointing during training to avoid CUDA OOM.
        def _forward_helper(obs: th.Tensor) -> th.Tensor:
            if self.fc_stage is not None:
                if self.is_transposed:
                    fc_out = self.fc_stage(obs)
                    fc_out = self._apply_feature_gates(fc_out, feature_dim=1)
                else:
                    gated_obs = self._apply_feature_gates(obs, feature_dim=3)
                    fc_out = self.fc_stage(gated_obs)
                cnn_input = fc_out.permute(0, 3, 1, 2)
            else:
                if self.is_transposed:
                    cnn_input = self._apply_feature_gates(obs, feature_dim=1)
                else:
                    gated_obs = self._apply_feature_gates(obs, feature_dim=3)
                    cnn_input = gated_obs.permute(0, 3, 1, 2)
            return self.cnn(cnn_input)

        if self.training and th.is_grad_enabled():
            # Ensure observations requires grad so that checkpointing is triggered correctly
            observations_checked = market_obs
            if not observations_checked.requires_grad:
                observations_checked = observations_checked.detach().requires_grad_(True)
            cnn_out = checkpoint(_forward_helper, observations_checked, use_reentrant=False)
        else:
            cnn_out = _forward_helper(market_obs)

        return self.linear(cnn_out)



# Import from policies_LoRA to support LoRA parametrization
from sb3_contrib.common.recurrent.policies_LoRA import TimeCnnLstmPolicy  # noqa: F401, E402
