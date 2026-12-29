"""Train V, the ConvVAE, on recorded frames (paper settings: batch 128, Adam 1e-4, KL tolerance 0.5).

    python -m wmvc.train_vae --data-dir data/rollouts --out-dir runs/wm/vae --steps 50000
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from .data import load_frames, split_files, write_json
from .frames import to_tensor
from .models import ConvVAE, vae_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-tolerance", type=float, default=0.5)
    parser.add_argument("--holdout-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_files, val_files = split_files(args.data_dir, args.holdout_episodes)
    train = torch.from_numpy(load_frames(train_files)).to(dev)
    val = torch.from_numpy(load_frames(val_files, every=10)).to(dev)
    print(f"{len(train):,} training frames, {len(val):,} validation frames, device {dev}", flush=True)

    vae = ConvVAE().to(dev)
    opt = torch.optim.Adam(vae.parameters(), lr=args.lr)
    started, log = time.time(), []
    for step in range(1, args.steps + 1):
        x = to_tensor(train[torch.randint(len(train), (args.batch_size,), device=dev)])
        loss, rec, kl = vae_loss(x, *vae(x), kl_tolerance=args.kl_tolerance)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, args.steps // 25) == 0 or step == args.steps:
            vae.eval()
            with torch.no_grad():
                xv = to_tensor(val[:2048])
                _, val_rec, val_kl = vae_loss(xv, *vae(xv), kl_tolerance=args.kl_tolerance)
            vae.train()
            log.append({"step": step, "train_rec": rec.item(), "train_kl": kl.item(),
                        "val_rec": val_rec.item(), "val_kl": val_kl.item(), "seconds": time.time() - started})
            print(f"step {step} | rec {rec.item():.1f} kl {kl.item():.1f} | val rec {val_rec.item():.1f} | "
                  f"{time.time() - started:.0f}s", flush=True)

    vae.eval()
    torch.save({k: v.cpu() for k, v in vae.state_dict().items()}, os.path.join(args.out_dir, "vae.pt"))
    with torch.no_grad():          # picture: validation frames (top) and their reconstructions (bottom)
        x = to_tensor(val[:: max(1, len(val) // 8)][:8])
        rec = vae.decode(vae.encode(x)[0])
        grid = torch.cat([torch.cat(list(x), 2), torch.cat(list(rec), 2)], 1)
        Image.fromarray((grid.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize(
            (grid.shape[2] * 3, grid.shape[1] * 3), Image.NEAREST).save(os.path.join(args.out_dir, "reconstructions.png"))
    write_json(os.path.join(args.out_dir, "vae_log.json"), {"args": vars(args), "log": log})


if __name__ == "__main__":
    main()
