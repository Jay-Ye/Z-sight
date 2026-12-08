"""RoboTwin 2.0 rollouts of one task/condition, following the official evaluation loop.

The loop is the one of RoboTwin's `script/eval_policy.py`: scene seeds start at 100000 * (1 + seed) and are tried
in order. On every seed the scripted expert runs first (setup_demo, play_once); a seed whose scene is unstable,
whose expert raises, or whose expert does not solve the task is skipped. On an accepted seed the scene is set up
again, an unseen instruction is drawn and the policy is rolled out, until --episodes seeds have been evaluated.

Every evaluated episode and every skipped seed is appended to <output-dir>/episodes.jsonl, so rerunning the same
command resumes after the last recorded seed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from runtime import SIM_COMPILE_MODE, SIM_DENOISING_STEPS, acquire_run_lock, append_jsonl, build_task, close_env, enter_simulator, read_jsonl, setup_episode, sha256

# Third argument of generate_episode_descriptions in the official loop (its test_num).
MAX_DESCRIPTIONS = 100
MAX_CONSECUTIVE_SKIPS = 200


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--condition", choices=["demo_clean", "demo_randomized"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--exec-horizon", default=25, type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--render", choices=["every_step", "history_only"], default="history_only",
                        help="history_only renders only the control steps a replan's frame history reads "
                             "(replans every exec-horizon steps; frames at stride offsets)")
    args = parser.parse_args()
    root, output = args.robotwin_root.resolve(), args.output_dir.resolve()
    project_root = Path(__file__).resolve().parents[2]
    client_files = ["scripts/robotwin/evaluate.py", "scripts/robotwin/runtime.py",
                    "scripts/robotwin/z_sight_policy/deploy_policy.py", "src/z_sight/deploy/sim_observations.py",
                    "src/z_sight/inference_protocol.py", "src/z_sight/deploy/client/websocket_client_policy.py"]
    protocol = {"kind": "protocol", "benchmark": "robotwin", "task": args.task, "condition": args.condition,
                "seed": args.seed, "episodes": args.episodes, "instruction_type": "unseen",
                "checkpoint_sha256": args.checkpoint_sha256, "exec_horizon": args.exec_horizon,
                "compile_mode": SIM_COMPILE_MODE, "num_steps": SIM_DENOISING_STEPS, "render": args.render,
                "client_implementation": {name: sha256(project_root / name) for name in client_files}}
    output.mkdir(parents=True, exist_ok=True)
    run_lock = acquire_run_lock(output / ".lock")
    records_path = output / "episodes.jsonl"
    now_seed, now_id, successes = 100000 * (1 + args.seed), 0, 0
    records, _ = read_jsonl(records_path, recover=True)
    if records:
        if records[0] != protocol:
            raise ValueError("Output protocol differs; use a separate output directory")
        for row in records[1:]:
            now_seed = row["seed"] + 1
            if row["status"] == "completed":
                now_id += 1
                successes += bool(row["success"])
    else:
        append_jsonl(records_path, protocol)
    if now_id >= args.episodes:
        print(f"{args.task} {args.condition}: {successes}/{now_id} (already complete)", flush=True)
        return

    module = enter_simulator(root)
    import numpy as np
    env, config = build_task(module, args.task, args.condition)
    from z_sight_policy.deploy_policy import ZSightRoboTwinPolicy
    policy = ZSightRoboTwinPolicy({"checkpoint_sha256": args.checkpoint_sha256,
                                   "server_host": args.host, "server_port": args.port,
                                   "exec_horizon": args.exec_horizon, "eval_output_dir": str(output),
                                   "expected_compile_mode": SIM_COMPILE_MODE, "expected_num_steps": SIM_DENOISING_STEPS,
                                   "task_name": args.task, "task_config": args.condition,
                                   "seed": args.seed, "instruction_type": "unseen"})
    frames, stride = policy.history.frames, policy.history.stride

    def needs_render(control_step: int) -> bool:
        """A frame is read by the replan at step t when t - k*stride == control_step, k < frames."""
        return (args.render == "every_step"
                or any((control_step + k * stride) % args.exec_horizon == 0 for k in range(frames)))

    skipped = 0
    while now_id < args.episodes:
        episode = {"episode_index": now_id, "seed": now_seed}
        started = time.monotonic()
        # Expert check of the official loop: any exception skips the seed.
        reason = None
        try:
            setup_episode(env, config, episode)
            info = env.play_once()
            if not (env.plan_success and env.check_success()):
                reason = "expert_unsuccessful"
        except module.UnStableError as error:
            reason = f"unstable_scene: {error}"
        except Exception as error:
            reason = f"expert_error: {type(error).__name__}: {error}"
        close_env(env)
        if reason is not None:
            append_jsonl(records_path, {"kind": "seed", "seed": now_seed, "status": "skipped", "reason": reason})
            skipped += 1
            if skipped >= MAX_CONSECUTIVE_SKIPS:
                raise RuntimeError(f"{skipped} consecutive seeds skipped, last: {reason}")
            now_seed += 1
            continue
        skipped = 0

        setup_episode(env, config, episode)
        descriptions = module.generate_episode_descriptions(args.task, [info["info"]], MAX_DESCRIPTIONS)
        instruction = str(np.random.choice(descriptions[0]["unseen"]))
        env.set_instruction(instruction=instruction)
        policy.set_episode(now_seed)
        rollout_started = time.monotonic()
        observation, rendered = None, 0
        while env.take_action_cnt < env.step_lim and not env.eval_success:
            if observation is None or needs_render(int(env.take_action_cnt)):
                observation = env.get_obs()
                rendered += 1
            policy.step(env, observation)
        record = {"kind": "episode", "episode_index": now_id, "seed": now_seed, "instruction": instruction,
                  "status": "completed", "success": bool(env.eval_success), "steps": int(env.take_action_cnt),
                  "step_limit": int(env.step_lim), "replans": policy.replan_count, "rendered_steps": rendered,
                  "inference_seconds": policy.inference_seconds, "action_seconds": policy.action_seconds,
                  "setup_seconds": rollout_started - started, "rollout_seconds": time.monotonic() - rollout_started}
        close_env(env)
        append_jsonl(records_path, record)
        successes += record["success"]
        now_id += 1
        now_seed += 1
        print(f"{args.task} {args.condition} seed {record['seed']}: {'success' if record['success'] else 'fail'} "
              f"({successes}/{now_id})", flush=True)


if __name__ == "__main__":
    main()
