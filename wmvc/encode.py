"""Encode every recorded game with V: store mu and logvar of z for each frame, and the actions, for training M.

    python -m wmvc.encode --data-dir data/rollouts --vae runs/wm/vae/vae.pt --out runs/wm/series.npz
"""
import argparse

import numpy as np
import torch

from .data import episode_files
from .frames import to_tensor
from .models import load_vae


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = load_vae(args.vae, dev)
    mus, logvars, actions, lengths = [], [], [], []
    with torch.no_grad():
        for f in episode_files(args.data_dir):
            with np.load(f) as d:
                obs, act = d["obs"], d["action"]
            mu, logvar = zip(*[vae.encode(to_tensor(chunk).to(dev)) for chunk in np.array_split(obs, max(1, len(obs) // 500))])
            mus.append(torch.cat(mu).cpu().numpy())
            logvars.append(torch.cat(logvar).cpu().numpy())
            actions.append(act)
            lengths.append(len(obs))
    np.savez_compressed(args.out, mu=np.concatenate(mus).astype(np.float32), logvar=np.concatenate(logvars).astype(np.float32),
                        action=np.concatenate(actions).astype(np.float32), lengths=np.array(lengths))
    print(f"{len(lengths)} games, {sum(lengths):,} frames -> {args.out}")


if __name__ == "__main__":
    main()
