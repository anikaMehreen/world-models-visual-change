"""Swap: V trained WITHOUT a decoder (self-predictive V, following SPR, Schwarzer et al. 2021).

The same encoder as V is trained so that, from z_t and the next K actions, a helper network predicts the
encoder's own latents for the next K frames:
  - targets come from a slowly updated copy of the encoder (EMA, no gradient), compared with a cosine loss
  - a reward head predicts each step's reward (rewards scaled by their standard deviation)
  - a variance floor keeps every number of z spread out, so the encoder cannot give all frames the same z
  - training frames get random shifts of up to 4 pixels
No colour changes or other test-like changes are used.

The result is saved as a normal vae.pt (same ConvVAE), so M and C are trained on it exactly as on the VAE:
z is standardized (mean 0, std 1 per number) inside fc_mu, fc_logvar gives a fixed tiny variance, and the
decoder stays untrained (it is never used for driving).

    python -m wmvc.train_selfpred_v --data-dir data/rollouts --out-dir runs/wm_selfpred/vae --steps 30000
"""
import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import ACTION_SIZE, Z_SIZE
from .data import episode_files, load_episodes, write_json
from .models import ConvVAE


def random_shift(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """x: (N, 3, 64, 64). Each image moves by up to `pad` pixels (replicate padding, random crop)."""
    n, _, h, _ = x.shape
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    base = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    gy, gx = torch.meshgrid(base, base, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=x.device).float() * 2.0 / (h + 2 * pad)
    return F.grid_sample(padded, grid + shift, padding_mode="zeros", align_corners=False)


class Heads(nn.Module):
    """The helper network (35 -> 256 -> 256 -> 32, residual) and the reward head (35 -> 128 -> 1)."""

    def __init__(self):
        super().__init__()
        self.dynamics = nn.Sequential(nn.Linear(Z_SIZE + ACTION_SIZE, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                                      nn.Linear(256, Z_SIZE))
        self.reward = nn.Sequential(nn.Linear(Z_SIZE + ACTION_SIZE, 128), nn.ELU(), nn.Linear(128, 1))

    def step(self, z, a):
        za = torch.cat([z, a], dim=-1)
        return z + self.dynamics(za), self.reward(za).squeeze(-1)


def embed(model: ConvVAE, x: torch.Tensor) -> torch.Tensor:
    return model.fc_mu(model.encoder(x).flatten(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=5, help="K: how many future latents are predicted")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema", type=float, default=0.99)
    parser.add_argument("--reward-weight", type=float, default=0.5)
    parser.add_argument("--variance-weight", type=float, default=1.0)
    parser.add_argument("--holdout-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = episode_files(args.data_dir)
    obs, act, rew, ep = load_episodes(files)
    obs, act, rew = torch.from_numpy(obs), torch.from_numpy(act), torch.from_numpy(rew)
    K = args.horizon
    valid = np.flatnonzero(ep[:-K] == ep[K:])                     # t such that t .. t+K are in the same game
    is_val = ep[valid] < args.holdout_episodes
    train_starts, val_starts = valid[~is_val], valid[is_val]
    reward_scale = float(rew.std()) + 1e-6
    print(f"{len(obs):,} frames, {len(train_starts):,} training sequences, device {dev}", flush=True)

    vae = ConvVAE().to(dev)
    target = copy.deepcopy(vae).eval()
    for p in target.parameters():
        p.requires_grad_(False)
    heads = Heads().to(dev)
    online = list(vae.encoder.parameters()) + list(vae.fc_mu.parameters())
    slow = list(target.encoder.parameters()) + list(target.fc_mu.parameters())
    params = online + list(heads.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)

    def losses(starts, train=True):
        idx = torch.from_numpy(starts[:, None] + np.arange(K + 1)[None, :])
        x = obs[idx].to(dev).permute(0, 1, 4, 2, 3).float().div_(255.0)          # (B, K+1, 3, 64, 64)
        a, r = act[idx[:, :K]].to(dev), rew[idx[:, :K]].to(dev) / reward_scale
        b = x.shape[0]
        flat = x.reshape(-1, *x.shape[2:])
        x = (random_shift(flat) if train else flat).view(b, K + 1, *x.shape[2:])
        z = embed(vae, x[:, 0])
        with torch.no_grad():
            targets = embed(target, x[:, 1:].reshape(-1, *x.shape[2:])).view(b, K, -1)
        pred_loss, reward_loss, zk = 0.0, 0.0, z
        for k in range(K):
            zk, r_hat = heads.step(zk, a[:, k])
            pred_loss = pred_loss + (2 - 2 * F.cosine_similarity(zk, targets[:, k], dim=-1)).mean() / K
            reward_loss = reward_loss + F.mse_loss(r_hat, r[:, k]) / K
        variance_loss = F.relu(1.0 - z.std(0)).mean()
        return pred_loss, reward_loss, variance_loss, z

    started, log = time.time(), []
    for step in range(1, args.steps + 1):
        pred, rl, vl, _ = losses(rng.choice(train_starts, args.batch_size))
        loss = pred + args.reward_weight * rl + args.variance_weight * vl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        with torch.no_grad():
            for p, q in zip(online, slow):
                q.mul_(args.ema).add_(p.detach(), alpha=1 - args.ema)
        if step % max(1, args.steps // 30) == 0 or step == args.steps:
            with torch.no_grad():
                vp, vr, _, vz = losses(rng.choice(val_starts, min(512, len(val_starts))), train=False)
            log.append({"step": step, "train_pred": pred.item(), "train_reward": rl.item(), "val_pred": vp.item(),
                        "val_reward": vr.item(), "val_z_std_min": vz.std(0).min().item(),
                        "seconds": time.time() - started})
            print(f"step {step} | pred {pred.item():.4f} reward {rl.item():.4f} | val pred {vp.item():.4f} | "
                  f"smallest z std {log[-1]['val_z_std_min']:.3f} | {time.time() - started:.0f}s", flush=True)

    vae.eval()
    with torch.no_grad():          # standardize z inside fc_mu; fixed tiny variance in fc_logvar
        sample = torch.from_numpy(rng.choice(len(obs), min(50000, len(obs)), replace=False))
        zs = torch.cat([embed(vae, obs[s].to(dev).permute(0, 3, 1, 2).float() / 255.0) for s in sample.split(1024)])
        m, s = zs.mean(0), zs.std(0) + 1e-6
        vae.fc_mu.weight.div_(s[:, None])
        vae.fc_mu.bias.sub_(m).div_(s)
        vae.fc_logvar.weight.zero_()
        vae.fc_logvar.bias.fill_(-8.0)
    torch.save({k: v.cpu() for k, v in vae.state_dict().items()}, os.path.join(args.out_dir, "vae.pt"))
    torch.save({k: v.cpu() for k, v in heads.state_dict().items()}, os.path.join(args.out_dir, "heads.pt"))
    write_json(os.path.join(args.out_dir, "selfpred_log.json"), {"args": vars(args), "log": log})


if __name__ == "__main__":
    main()
