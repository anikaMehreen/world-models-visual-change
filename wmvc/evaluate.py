"""Test a World Models agent on the same 100 tracks (seeds 2,000,000+) in the normal and the changed games.

Any V can be combined with an M and a C: pass the repaired V with the original M and C to test the repair.

    python -m wmvc.evaluate --vae runs/wm/vae/vae.pt --rnn runs/wm/rnn/rnn.pt \
        --controller runs/wm/controller/controller.json --label "World Models, z + h" --out-dir results/wm_zh
    # optional: --video-seed 2000000 writes one video per game (game frame, V's input, V's redraw)
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np
import torch

from .config import ALL_GAMES, TEST_SEED
from .data import write_json

WORKER = {}


def init_worker(vae, rnn, controller):
    from .agent import WorldModelsAgent
    torch.set_num_threads(1)
    WORKER["agent"] = WorldModelsAgent.from_files(vae, rnn, controller)


def play(task):
    game, seed = task
    return WORKER["agent"].play(game, seed)


def video(agent, game: str, seed: int, path: str, scale: int = 4) -> float:
    """Side by side: the game frame, the 64 x 64 frame V sees, and V's redraw of it from z."""
    import imageio
    from PIL import Image
    writer = imageio.get_writer(path, fps=50, codec="libx264", macro_block_size=8, pixelformat="yuv420p")

    def record(obs, frame, z, step, total):
        with torch.no_grad():
            redraw = (agent.vae.decode(z[None])[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        size = 64 * scale
        panels = [Image.fromarray(obs).resize((size, size), Image.NEAREST), Image.fromarray(frame).resize((size, size), Image.NEAREST),
                  Image.fromarray(redraw).resize((size, size), Image.NEAREST)]
        canvas = Image.new("RGB", (3 * size, size))
        for i, p in enumerate(panels):
            canvas.paste(p, (i * size, 0))
        writer.append_data(np.asarray(canvas))

    result = agent.play(game, seed, record=record)
    writer.close()
    return result["return"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--rnn", required=True)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--label", required=True, help="name of the agent in the results table")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--games", default=",".join(ALL_GAMES))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--video-seed", type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    games = args.games.split(",")
    started = time.time()
    tasks = [(g, TEST_SEED + i) for g in games for i in range(args.episodes)]
    with get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(args.vae, args.rnn, args.controller)) as pool:
        results = pool.map(play, tasks, chunksize=1)
    summary = {"agent": args.label, "vae": args.vae, "rnn": args.rnn, "controller": args.controller, "games": {}}
    for game in games:
        returns = np.array([r["return"] for r in results if r["game"] == game])
        summary["games"][game] = {"mean": float(returns.mean()), "std": float(returns.std()), "episodes": len(returns),
                                  "returns": [round(float(v), 2) for v in returns]}
        print(f"{args.label} | {game}: {returns.mean():.0f} +- {returns.std():.0f} over {len(returns)} tracks", flush=True)
    if args.video_seed is not None:
        from .agent import WorldModelsAgent
        agent = WorldModelsAgent.from_files(args.vae, args.rnn, args.controller)
        for game in games:
            video(agent, game, args.video_seed, os.path.join(args.out_dir, f"{game}_seed{args.video_seed}.mp4"))
    write_json(os.path.join(args.out_dir, "scores.json"), summary)
    print(f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
