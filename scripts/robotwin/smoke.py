"""Measure actual RoboTwin reset/render/qpos stepping, without reporting policy SR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

from runtime import build_task, close_env, enter_simulator, setup_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", default="adjust_bottle")
    parser.add_argument("--condition", choices=["demo_clean", "demo_randomized"], default="demo_clean")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=14300000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.robotwin_root.resolve(), args.output.resolve()
    module = enter_simulator(root)
    env, config = build_task(module, args.task, args.condition)
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from z_sight.deploy.sim_observations import robotwin_observation
    started = time.monotonic()
    try:
        setup_episode(env, config, {"episode_index": 0, "seed": args.seed})
        setup_seconds = time.monotonic() - started
        latencies = []
        obs_times = []
        step_times = []
        image_stats = None
        for _ in range(args.steps):
            before = time.monotonic()
            obs = env.get_obs()
            images, state = robotwin_observation(obs)
            after = time.monotonic()
            assert state.shape == (14,) and np.isfinite(state).all()
            assert len(images) == 3 and all(image.ndim == 3 and image.shape[-1] == 3 for image in images.values())
            if image_stats is None:
                from PIL import Image
                output.parent.mkdir(parents=True, exist_ok=True)
                image_stats = {}
                for key, image in images.items():
                    image_stats[key] = {"mean": float(image.mean()), "std": float(image.std()),
                                        "min": int(image.min()), "max": int(image.max())}
                    if image.std() < 1:
                        raise ValueError(f"Blank or constant camera image: {key}: {image_stats[key]}")
                    Image.fromarray(image).save(output.with_name(output.stem + "_" + key + ".png"))
            # Hold current absolute joints and grippers, exactly the documented
            # qpos contract. This is a simulator check, never a model score.
            env.take_action(state.copy(), action_type="qpos")
            end = time.monotonic()
            latencies.append(end - before)
            obs_times.append(after - before)
            step_times.append(end - after)
        result = {"kind": "simulator_noop_smoke", "task": args.task, "condition": args.condition,
                  "seed": args.seed, "steps": len(latencies), "task_step_limit": int(env.step_lim),
                  "setup_seconds": setup_seconds, "image_shapes": {key: list(image.shape) for key, image in images.items()},
                  "state_shape": list(state.shape), "total_seconds": time.monotonic() - started,
                  "image_stats": image_stats,
                  "median_control_seconds": statistics.median(latencies[5:] or latencies),
                  "mean_control_seconds": statistics.mean(latencies),
                  "mean_observation_seconds": statistics.mean(obs_times),
                  "mean_action_seconds": statistics.mean(step_times),
                  "latencies_seconds": latencies}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "latencies_seconds"}, indent=2))
    finally:
        close_env(env)


if __name__ == "__main__":
    main()
