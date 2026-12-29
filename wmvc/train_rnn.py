"""Train M, the MDN-RNN, on V's latents (paper settings: 256 units, 5 mixtures, whole games, batch 100).

At every step z is sampled from V's posterior (mu, logvar), as in the paper. --rnn-type gru gives the GRU swap.

    python -m wmvc.train_rnn --series runs/wm/series.npz --out-dir runs/wm/rnn
    python -m wmvc.train_rnn --series runs/wm/series.npz --out-dir runs/wm_gru/rnn --rnn-type gru
"""
import argparse
import os
import time

import numpy as np
import torch

from .data import write_json
from .models import MDNRNN, mdn_loss


def padded_games(series: str):
    """(games, T, 32) mu and logvar, (games, T, 3) actions and a (games, T) mask, padded to the longest game."""
    d = np.load(series)
    lengths = d["lengths"]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    T = int(lengths.max())
    n = len(lengths)
    mu = np.zeros((n, T, d["mu"].shape[1]), np.float32)
    logvar = np.zeros_like(mu)
    action = np.zeros((n, T, 3), np.float32)
    mask = np.zeros((n, T), np.float32)
    for i, (s, l) in enumerate(zip(starts, lengths)):
        mu[i, :l], logvar[i, :l], action[i, :l], mask[i, :l] = d["mu"][s:s + l], d["logvar"][s:s + l], d["action"][s:s + l], 1
    return [torch.from_numpy(a) for a in (mu, logvar, action, mask)]


def batch_loss(rnn, mu, logvar, action, mask):
    """Predict z_{t+1} from (z_t, a_t) along each game."""
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
    (logmix, mean, logstd), _ = rnn(z[:, :-1], action[:, :-1])
    return mdn_loss(logmix, mean, logstd, z[:, 1:], mask[:, 1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rnn-type", default="lstm", choices=["lstm", "gru"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--holdout-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    games = [a.to(dev) for a in padded_games(args.series)]
    val = [a[:args.holdout_episodes] for a in games]
    train = [a[args.holdout_episodes:] for a in games]
    rnn = MDNRNN(rnn_type=args.rnn_type).to(dev)
    print(f"M with a {args.rnn_type.upper()}: {sum(p.numel() for p in rnn.parameters()):,} parameters, "
          f"{len(train[0])} training games, device {dev}", flush=True)
    opt = torch.optim.Adam(rnn.parameters(), lr=args.lr)
    started, log = time.time(), []
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(train[0]), (args.batch_size,), device=dev)
        loss = batch_loss(rnn, *[a[idx] for a in train])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rnn.parameters(), args.grad_clip)
        opt.step()
        if step % max(1, args.steps // 20) == 0 or step == args.steps:
            with torch.no_grad():
                torch.manual_seed(12345)           # the same posterior samples at every check
                val_loss = batch_loss(rnn, *val).item()
                torch.manual_seed(args.seed + step)
            log.append({"step": step, "train": loss.item(), "val": val_loss, "seconds": time.time() - started})
            print(f"step {step} | train {loss.item():.4f} | val {val_loss:.4f} | {time.time() - started:.0f}s", flush=True)
    torch.save({"rnn_type": args.rnn_type, "state_dict": {k: v.cpu() for k, v in rnn.state_dict().items()}},
               os.path.join(args.out_dir, "rnn.pt"))
    write_json(os.path.join(args.out_dir, "rnn_log.json"), {"args": vars(args), "log": log})


if __name__ == "__main__":
    main()
