"""Figure of the repair: in each game, the frame the agent sees, the original V's redraw and the repaired V's redraw.

    python -m wmvc.show_repair --original runs/wm/vae/vae.pt --repaired runs/wm_repaired/vae/vae.pt \
        --out docs/figures/repair.png
"""
import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw

from .config import ALL_GAMES, TEST_SEED
from .envs import make_env
from .frames import preprocess, to_tensor
from .models import load_vae


def frame_after(game: str, seed: int, steps: int = 60) -> np.ndarray:
    """Drive slowly straight ahead for a few steps and return the agent's 64 x 64 frame."""
    env = make_env(game)
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        obs, *_ = env.step(np.array([0.0, 0.2, 0.0], dtype=np.float32))
    env.close()
    return preprocess(obs)


@torch.no_grad()
def redraw(vae, frame: np.ndarray) -> np.ndarray:
    mu, _ = vae.encode(to_tensor(frame)[None])
    return (vae.decode(mu)[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", required=True)
    parser.add_argument("--repaired", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    args = parser.parse_args()
    original, repaired = load_vae(args.original), load_vae(args.repaired)
    size, pad, top, left = 192, 10, 40, 110
    canvas = Image.new("RGB", (left + 3 * (size + pad), top + len(ALL_GAMES) * (size + pad)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(["agent input", "original V redraws", "repaired V redraws"]):
        draw.text((left + j * (size + pad) + 10, 12), title, fill="black")
    for i, game in enumerate(ALL_GAMES):
        frame = frame_after(game, args.seed)
        y = top + i * (size + pad)
        draw.text((8, y + size // 2), game.replace("CarRacing", "").replace("-v3", "") or "Normal", fill="black")
        for j, image in enumerate([frame, redraw(original, frame), redraw(repaired, frame)]):
            canvas.paste(Image.fromarray(image).resize((size, size), Image.NEAREST), (left + j * (size + pad), y))
    canvas.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
