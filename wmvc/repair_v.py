"""Repair only V, so that the agent ignores visual changes. M and C are reused unchanged.

Following SODA (Hansen & Wang, 2021): the agent's V encoder is the teacher; a copy of it (the student) is trained
so that a randomly changed frame aug(x) gives the teacher's latent for the clean frame x, and the clean frame
itself stays unchanged:

    loss = |mu_s(aug(x)) - mu_t(x)|^2 + |logvar_s(aug(x)) - logvar_t(x)|^2
         + |mu_s(x)      - mu_t(x)|^2 + |logvar_s(x)      - logvar_t(x)|^2

The random changes (wmvc.augment) are generic, NOT Tang et al.'s test changes. The decoder is copied unchanged
and the output is a normal vae.pt, so the original M and C use it directly.

    python -m wmvc.repair_v --vae runs/wm/vae/vae.pt --data-dir data/repair --out-dir runs/wm_repaired/vae
    # leave one kind out:  --kinds colour   or   --kinds rect
"""
import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .augment import KINDS, augment
from .data import load_frames, split_files, write_json
from .frames import to_tensor
from .models import load_vae


def alignment_error(student, teacher, frames, gen, kinds, batch=512):
    """Mean squared distance between student and teacher mu, for clean and for randomly changed frames."""
    clean, changed = [], []
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = to_tensor(frames[i:i + batch])
            mu_t, _ = teacher.encode(x)
            clean.append(F.mse_loss(student.encode(x)[0], mu_t).item())
            changed.append(F.mse_loss(student.encode(augment(x, gen, kinds))[0], mu_t).item())
    return {"clean": float(np.mean(clean)), "changed": float(np.mean(changed))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae", required=True, help="the agent's trained vae.pt (teacher)")
    parser.add_argument("--data-dir", required=True, help="clean games recorded with wmvc.collect")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--kinds", default="both", choices=KINDS,
                        help="both = the repair; colour or rect = leave-one-kind-out repairs")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--holdout-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    val_gen = torch.Generator(device=dev)

    teacher = load_vae(args.vae, dev)
    student = copy.deepcopy(teacher).train()
    params = list(student.encoder.parameters()) + list(student.fc_mu.parameters()) + list(student.fc_logvar.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)

    train_files, val_files = split_files(args.data_dir, args.holdout_episodes)
    train = torch.from_numpy(load_frames(train_files)).to(dev)
    val = torch.from_numpy(load_frames(val_files, every=10)).to(dev)
    print(f"{len(train):,} training frames, changes: {args.kinds}, device {dev}", flush=True)
    before = alignment_error(student, teacher, val, val_gen.manual_seed(123), args.kinds)

    started, log = time.time(), []
    for step in range(1, args.steps + 1):
        x = to_tensor(train[torch.randint(len(train), (args.batch_size,), generator=gen, device=dev)])
        with torch.no_grad():
            mu_t, logvar_t = teacher.encode(x)
        mu_a, logvar_a = student.encode(augment(x, gen, args.kinds))
        mu_c, logvar_c = student.encode(x)
        loss = (F.mse_loss(mu_a, mu_t) + F.mse_loss(logvar_a, logvar_t) +
                F.mse_loss(mu_c, mu_t) + F.mse_loss(logvar_c, logvar_t))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, args.steps // 20) == 0 or step == args.steps:
            student.eval()
            err = alignment_error(student, teacher, val, val_gen.manual_seed(123), args.kinds)
            student.train()
            log.append({"step": step, "loss": loss.item(), **{f"val_{k}": v for k, v in err.items()}})
            print(f"step {step} | loss {loss.item():.4f} | val error clean {err['clean']:.4f} "
                  f"changed {err['changed']:.4f} | {time.time() - started:.0f}s", flush=True)

    student.eval()
    torch.save({k: v.cpu() for k, v in student.state_dict().items()}, os.path.join(args.out_dir, "vae.pt"))
    write_json(os.path.join(args.out_dir, "repair_log.json"),
               {"args": vars(args), "val_error_before": before, "log": log, "seconds": time.time() - started})


if __name__ == "__main__":
    main()
