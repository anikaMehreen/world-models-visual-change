"""V (ConvVAE), M (MDN-RNN with an LSTM or a GRU) and C (linear controller).

Architectures and losses follow the CarRacing setup of World Models (Ha & Schmidhuber, 2018).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import ACTION_SIZE, NUM_MIXTURES, RNN_SIZE, Z_SIZE, controller_input_size

LOG_SQRT_2PI = math.log(math.sqrt(2.0 * math.pi))


# --------------------------------------------------------------------------- V
class ConvVAE(nn.Module):
    """V: a 64 x 64 x 3 frame <-> a Gaussian over 32 numbers z."""

    def __init__(self, z_size: int = Z_SIZE):
        super().__init__()
        self.z_size = z_size
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(2 * 2 * 256, z_size)
        self.fc_logvar = nn.Linear(2 * 2 * 256, z_size)
        self.decoder_fc = nn.Linear(z_size, 1024)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1024, 128, 5, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 6, stride=2), nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor):
        """x: (B, 3, 64, 64) in [0, 1] -> (mu, logvar), each (B, 32)."""
        hidden = self.encoder(x).flatten(1)
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.decoder_fc(z).view(-1, 1024, 1, 1))

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def vae_loss(x, reconstruction, mu, logvar, kl_tolerance: float = 0.5):
    """Sum-of-squares reconstruction + KL with the paper's free-bits floor (kl_tolerance * z_size)."""
    reconstruction_loss = ((x - reconstruction) ** 2).sum(dim=(1, 2, 3)).mean()
    kl = -0.5 * (1.0 + logvar - mu ** 2 - torch.exp(logvar)).sum(dim=1)
    kl_loss = torch.clamp(kl, min=kl_tolerance * mu.shape[1]).mean()
    return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss


# --------------------------------------------------------------------------- M
class MDNRNN(nn.Module):
    """M: a recurrent layer over (z_t, a_t) that outputs a mixture of Gaussians for each number of z_{t+1}.

    rnn_type 'lstm' is the paper's M; 'gru' is the swap tested here (same width, 256 units).
    The state is always a pair (h, c); for the GRU, c stays zero, so callers do not need to know the type.
    """

    def __init__(self, rnn_type: str = "lstm", z_size: int = Z_SIZE, action_size: int = ACTION_SIZE,
                 hidden_size: int = RNN_SIZE, num_mixtures: int = NUM_MIXTURES):
        super().__init__()
        assert rnn_type in ("lstm", "gru"), rnn_type
        self.rnn_type, self.z_size, self.hidden_size, self.num_mixtures = rnn_type, z_size, hidden_size, num_mixtures
        layer = nn.GRU if rnn_type == "gru" else nn.LSTM
        self.rnn = layer(z_size + action_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, z_size * num_mixtures * 3)
        if rnn_type == "lstm":   # forget-gate bias of 1.0, as in TensorFlow's BasicLSTMCell used by the paper
            with torch.no_grad():
                self.rnn.bias_ih_l0[hidden_size:2 * hidden_size].fill_(1.0)
                self.rnn.bias_hh_l0[hidden_size:2 * hidden_size].zero_()

    def initial_state(self, batch: int = 1):
        zeros = torch.zeros(1, batch, self.hidden_size)
        return zeros, zeros.clone()

    def mixture(self, output: torch.Tensor):
        p = self.head(output).view(*output.shape[:-1], self.z_size, self.num_mixtures, 3)
        return p[..., 0], p[..., 1], p[..., 2]          # log mixture weights, means, log standard deviations

    def forward(self, z: torch.Tensor, action: torch.Tensor, state=None):
        """z: (B, T, 32), action: (B, T, 3) -> (mixture of z_{t+1}, new state (h, c))."""
        x = torch.cat([z, action], dim=-1)
        if self.rnn_type == "gru":
            output, h = self.rnn(x, None if state is None else state[0])
            return self.mixture(output), (h, torch.zeros_like(h))
        output, state = self.rnn(x, state)
        return self.mixture(output), state


def mdn_loss(logmix, mean, logstd, target, mask=None) -> torch.Tensor:
    """Negative log-likelihood of the next z under M's mixtures, averaged over valid steps."""
    target = target.unsqueeze(-1)
    log_weights = F.log_softmax(logmix, dim=-1)
    log_normal = -0.5 * ((target - mean) / torch.exp(logstd)) ** 2 - logstd - LOG_SQRT_2PI
    nll = -torch.logsumexp(log_weights + log_normal, dim=-1).mean(dim=-1)        # (B, T)
    return nll.mean() if mask is None else (nll * mask).sum() / mask.sum()


def load_rnn(path: str, device="cpu") -> MDNRNN:
    checkpoint = torch.load(path, map_location=device)
    rnn = MDNRNN(rnn_type=checkpoint["rnn_type"])
    rnn.load_state_dict(checkpoint["state_dict"])
    return rnn.to(device).eval()


def load_vae(path: str, device="cpu") -> ConvVAE:
    vae = ConvVAE()
    vae.load_state_dict(torch.load(path, map_location=device))
    return vae.to(device).eval()


# --------------------------------------------------------------------------- C
class LinearController:
    """C: action = squash(W^T x + b), with x = [z, h] ('zh') or z ('z').

    Parameter layout as in the paper code: bias [3] first, then W [input, 3]. Output squashing:
    steering tanh in [-1, 1], gas (tanh + 1) / 2 in [0, 1], brake clipped to [0, 1].
    """

    def __init__(self, params, inputs: str = "zh"):
        params = np.asarray(params, dtype=np.float64)
        self.inputs = inputs
        n_in = controller_input_size(inputs)
        assert params.size == n_in * ACTION_SIZE + ACTION_SIZE, (params.size, inputs)
        self.bias = params[:ACTION_SIZE]
        self.weight = params[ACTION_SIZE:].reshape(n_in, ACTION_SIZE)

    def __call__(self, z: np.ndarray, h: np.ndarray) -> np.ndarray:
        x = np.concatenate([z, h]) if self.inputs == "zh" else np.asarray(z)
        action = np.tanh(x @ self.weight + self.bias)
        action[1] = (action[1] + 1.0) / 2.0
        action[2] = np.clip(action[2], 0.0, 1.0)
        return action.astype(np.float32)
