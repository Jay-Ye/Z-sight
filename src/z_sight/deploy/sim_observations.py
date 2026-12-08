"""NumPy-only FastWAM dataset / simulator boundary conversions."""
from collections import deque

import numpy as np


def _vector(value, dim):
    x = np.asarray(value, dtype=np.float32)
    if x.shape != (dim,) or not np.isfinite(x).all():
        raise ValueError(f"Expected {dim} finite values, got {x.shape}")
    return x


def libero_observation(obs):
    # LIBERO/robosuite supplies xyzw; training state is position + axis-angle
    # + the two finger qpos.
    q = _vector(obs["robot0_eef_quat"], 4).copy()
    w = np.clip(q[3], -1., 1.)
    den = np.sqrt(1. - w*w)
    aa = np.zeros(3) if den < 1e-8 else q[:3] * (2*np.arccos(w)/den)
    state = np.concatenate([_vector(obs["robot0_eef_pos"], 3), aa,
                            _vector(obs["robot0_gripper_qpos"], 2)]).astype(np.float32)
    images = {key: np.ascontiguousarray(obs[raw][::-1, ::-1]) for key, raw in
              (("image", "agentview_image"), ("wrist_image", "robot0_eye_in_hand_image"))}
    return images, state


def libero_env_action(action):
    x = _vector(action, 7).copy()
    # Dataset: 0=closed, 1=open. Simulator: +1=closed, -1=open.
    x[-1] = 1.0 if x[-1] <= 0.5 else -1.0
    return x


def robotwin_observation(obs):
    images = {key: np.ascontiguousarray(obs["observation"][raw]["rgb"]) for key, raw in
              (("cam_high", "head_camera"), ("cam_left_wrist", "left_camera"),
               ("cam_right_wrist", "right_camera"))}
    return images, _vector(obs["joint_action"]["vector"], 14)


class FrameHistory:
    """Every control step is appended, even when consuming a pending action chunk."""
    def __init__(self, frames, stride):
        if frames < 1 or stride < 1:
            raise ValueError("History frames and stride must be positive")
        self.frames, self.stride = frames, stride
        self.buffer = deque(maxlen=(frames-1)*stride+1)

    def reset(self):
        self.buffer.clear()

    def append(self, images):
        self.buffer.append({k: np.array(v, copy=True) for k, v in images.items()})

    def stacked(self):
        if not self.buffer:
            raise ValueError("Empty history")
        if self.frames == 1:
            return self.buffer[-1]
        indices = [max(0, len(self.buffer)-1-i*self.stride) for i in range(self.frames-1,-1,-1)]
        return {k: np.stack([self.buffer[i][k] for i in indices]) for k in self.buffer[-1]}
