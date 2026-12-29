"""Train C, the linear controller, with CMA-ES in the real game (CarRacing-v3).

Each candidate's fitness is its mean return over --rollouts tracks shared by the whole population in that
generation, minus a small weight decay. A training game ends after --patience steps without a new road tile.
Every --eval-every generations, the CMA-ES mean and the best candidate are checked on 32 fixed tracks
(seeds 1,000,000+); the best checked controller is saved as controller.json. Training can be resumed.

    python -m wmvc.train_controller --vae runs/wm/vae/vae.pt --rnn runs/wm/rnn/rnn.pt \
        --out-dir runs/wm/controller --inputs zh --max-generations 70
"""
import argparse
import csv
import os
import pickle
import time
from multiprocessing import get_context

import cma
import numpy as np
import torch

from .config import CHECK_SEED, controller_param_count
from .data import write_json

WORKER = {}


def init_worker(vae_path, rnn_path, inputs):
    from .models import load_rnn, load_vae
    torch.set_num_threads(1)
    WORKER.update(vae=load_vae(vae_path), rnn=load_rnn(rnn_path), inputs=inputs)


def play(task):
    from .agent import WorldModelsAgent
    from .models import LinearController
    params, seed, patience = task
    agent = WorldModelsAgent(WORKER["vae"], WORKER["rnn"], LinearController(params, WORKER["inputs"]))
    result = agent.play("CarRacing-v3", seed, patience=patience)
    return result["return"], result["steps"]


def save(path, params, inputs, info):
    write_json(path, {"params": [float(v) for v in params], "inputs": inputs, **info})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--rnn", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--inputs", default="zh", choices=["zh", "z"], help="zh = [z, h] (paper), z = z only")
    parser.add_argument("--popsize", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--rollouts", type=int, default=4, help="tracks per candidate per generation")
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-rollouts", type=int, default=32)
    parser.add_argument("--max-generations", type=int, default=70)
    parser.add_argument("--hours", type=float, default=11.0, help="stop after this much time (resume to continue)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    state_path = os.path.join(args.out_dir, "cma_state.pkl")
    check_seeds = CHECK_SEED + np.arange(args.eval_rollouts)

    rng = np.random.default_rng(args.seed)
    best = {"check_mean": float("-inf")}
    first = 1
    if args.resume and os.path.exists(state_path):
        with open(state_path, "rb") as handle:
            saved = pickle.load(handle)
        es, rng, best, first = saved["es"], saved["rng"], saved["best"], saved["generation"] + 1
        print(f"resumed at generation {first}, best check {best['check_mean']:.1f}", flush=True)
    else:
        es = cma.CMAEvolutionStrategy(np.zeros(controller_param_count(args.inputs)), args.sigma,
                                      {"popsize": args.popsize, "seed": args.seed + 1})

    started = time.time()
    log_path = os.path.join(args.out_dir, "controller_log.csv")
    append = args.resume and os.path.exists(log_path)
    with get_context("spawn").Pool(args.workers, initializer=init_worker, initargs=(args.vae, args.rnn, args.inputs)) as pool, \
            open(log_path, "a" if append else "w", newline="") as log_file:
        writer = csv.writer(log_file)
        if not append:
            writer.writerow(["generation", "seconds", "fitness_mean", "fitness_max", "check_mean", "check_best", "best_check"])
        generation = first - 1
        for generation in range(first, args.max_generations + 1):
            solutions = es.ask()
            tracks = rng.integers(0, 2 ** 31 - 1, size=args.rollouts)
            results = pool.map(play, [(s, int(t), args.patience) for s in solutions for t in tracks], chunksize=1)
            fitness = np.array([r for r, _ in results]).reshape(len(solutions), args.rollouts).mean(1)
            decay = -args.weight_decay * np.mean(np.square(solutions), axis=1)
            es.tell(solutions, list(-(fitness + decay)))

            checked = {}
            if generation % args.eval_every == 0 or generation == args.max_generations:
                for name, candidate in [("mean", np.array(es.mean)), ("best", np.array(solutions[int(np.argmax(fitness))]))]:
                    returns = np.array([r for r, _ in pool.map(play, [(candidate, int(s), 0) for s in check_seeds], chunksize=1)])
                    checked[name] = float(returns.mean())
                    if returns.mean() > best["check_mean"]:
                        best = {"check_mean": float(returns.mean()), "check_std": float(returns.std()),
                                "generation": generation, "candidate": name}
                        save(os.path.join(args.out_dir, "controller.json"), candidate, args.inputs, best)
            elapsed = time.time() - started
            writer.writerow([generation, round(elapsed), round(fitness.mean(), 1), round(fitness.max(), 1),
                             checked.get("mean", ""), checked.get("best", ""), round(best["check_mean"], 1)])
            log_file.flush()
            print(f"gen {generation} | fitness mean {fitness.mean():.1f} max {fitness.max():.1f} | "
                  f"best check {best['check_mean']:.1f} | {elapsed:.0f}s", flush=True)
            with open(state_path, "wb") as handle:
                pickle.dump({"es": es, "rng": rng, "best": best, "generation": generation}, handle)
            if elapsed > args.hours * 3600:
                print("time budget reached; run again with --resume to continue", flush=True)
                break
    write_json(os.path.join(args.out_dir, "controller_summary.json"), {"args": vars(args), "generations": generation, "best": best})


if __name__ == "__main__":
    main()
