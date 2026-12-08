"""RoboTwin evaluator hooks for Z-sight's websocket policy server.

Symlink this directory into RoboTwin/policy/z_sight_policy. The simulator and model
run in separate environments. Keep skip_get_obs_within_replan=false: MEM needs
history sampled at control steps, including steps without a model request.
"""
from collections import deque
import hashlib
import json
import pickle
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from z_sight.deploy.client.websocket_client_policy import WebsocketClientPolicy
from z_sight.deploy.sim_observations import FrameHistory, robotwin_observation
from z_sight.inference_protocol import QWEN35_FLOW_SAMPLING, validate_sim_checkpoint_keys


class ZSightRoboTwinPolicy:
    def __init__(self, args):
        if args.get("skip_get_obs_within_replan", False):
            raise ValueError("MEM requires observations on every control step")
        checkpoint_sha = args.get("checkpoint_sha256")
        if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64 or any(
            c not in "0123456789abcdef" for c in checkpoint_sha
        ):
            raise ValueError("Provide checkpoint_sha256 of the served model.safetensors")
        self.client = WebsocketClientPolicy(args.get("server_host", "127.0.0.1"), int(args.get("server_port", 8000)))
        self.tag = "robotwin_fastwam"
        meta = self.client.get_server_metadata()
        if meta.get("checkpoint", {}).get("sha256") != checkpoint_sha:
            raise ValueError("Server's measured checkpoint SHA does not match requested checkpoint")
        if args.get("expected_compile_mode") is not None and meta["checkpoint"].get("compile_mode") != args["expected_compile_mode"]:
            raise ValueError("Server compile mode differs from pinned evaluation protocol")
        if args.get("expected_num_steps") is not None and meta["checkpoint"].get("num_steps") != args["expected_num_steps"]:
            raise ValueError("Server denoising steps differ from pinned evaluation protocol")
        if args.get("require_complete_checkpoint", True):
            validate_sim_checkpoint_keys(meta["checkpoint"].get("load_keys"))
            if meta["checkpoint"].get("sampling_family") != QWEN35_FLOW_SAMPLING:
                raise ValueError("Server sampler differs from the validated RoboTwin protocol")
        self.metadata = meta
        self.task = args.get("task_name")
        self.condition = args.get("task_config")
        self.scene_seed = None
        self.replan_count = 0
        self.inference_seconds = 0.0
        self.action_seconds = 0.0
        self.capture_request_path = args.get("capture_request_path")
        self.seeded_inference = bool(args.get("seeded_inference", True))
        if self.seeded_inference and not meta.get("inference_seed", {}).get("supported", False):
            raise ValueError("Seeded evaluation requires a server mode with verified inference_seed support")
        contract = meta["embodiments"][self.tag]
        self.exec_horizon = int(args.get("exec_horizon", 18))
        if contract["action_keys"] != {"action": 14} or not 1 <= self.exec_horizon <= contract["action_horizon"]:
            raise ValueError("RoboTwin action contract mismatch")
        self.history = FrameHistory(meta["video_history"]["frames"], meta["video_history"]["stride_steps"])
        self.pending = deque()
        output_dir = args.get("eval_output_dir")
        if output_dir:
            path = Path(output_dir)
            path.mkdir(parents=True, exist_ok=True)
            record = {"server": meta, "checkpoint_sha256": checkpoint_sha,
                      "exec_horizon": self.exec_horizon, "seeded_inference": self.seeded_inference,
                      "task": self.task, "condition": self.condition,
                      "seed": args.get("seed"), "instruction_type": args.get("instruction_type")}
            metadata_path = path / "z_sight_policy_metadata.json"
            if metadata_path.exists():
                if json.loads(metadata_path.read_text()) != record:
                    raise ValueError("Existing evaluation metadata differs from current server or protocol")
            else:
                with metadata_path.open("x") as stream:
                    json.dump(record, stream, indent=2)

    def set_episode(self, scene_seed):
        self.scene_seed = int(scene_seed)
        self.reset()

    def reset(self):
        self.history.reset()
        self.pending.clear()
        self.replan_count = 0
        self.inference_seconds = 0.0
        self.action_seconds = 0.0
        self.client.reset()

    def should_request_observation(self):
        return True

    def step(self, env, observation):
        if observation is None:
            raise ValueError("Every control step needs an observation for MEM")
        images, state = robotwin_observation(observation)
        self.history.append(images)
        if not self.pending:
            instruction = env.get_instruction()
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("Missing RoboTwin task instruction")
            request = {"images": self.history.stacked(), "states": {"state": state},
                       "text": instruction, "embodiment_tag": self.tag}
            if self.seeded_inference:
                if self.scene_seed is None:
                    raise ValueError("Call set_episode(scene_seed) before seeded evaluation")
                value = f"robotwin:{self.task}:{self.condition}:{self.scene_seed}:{self.replan_count}"
                request["inference_seed"] = int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "big")
            if self.capture_request_path and self.replan_count == 2:
                path = Path(self.capture_request_path)
                self.capture_request_path = None
                if not path.exists():  # a resumed shard keeps its earlier capture
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        pickle.dump(request, stream, protocol=pickle.HIGHEST_PROTOCOL)
            before_infer = time.monotonic()
            result = self.client.infer(request)
            self.inference_seconds += time.monotonic() - before_infer
            self.replan_count += 1
            chunk = np.asarray(result["action"], dtype=np.float32)
            if chunk.ndim != 2 or chunk.shape[1] != 14 or len(chunk) < self.exec_horizon or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid action chunk {chunk.shape}")
            self.pending.extend(row.copy() for row in chunk[:self.exec_horizon])
        before_action = time.monotonic()
        env.take_action(self.pending.popleft(), action_type="qpos")
        self.action_seconds += time.monotonic() - before_action


def encode_obs(observation):
    return observation


def get_model(usr_args):
    return ZSightRoboTwinPolicy(usr_args)


def eval(TASK_ENV, model, observation):
    model.step(TASK_ENV, observation)


def reset_model(model):
    model.reset()
