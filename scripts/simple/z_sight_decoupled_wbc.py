"""Z-sight agents for SIMPLE: psi0's ``/act`` protocol plus the trained video history.

SIMPLE's psi0 agents (``simple.baselines.psi0`` for the ``*MP-v0`` tasks, ``psi0_decoupled_wbc``
for the ``*Teleop-v0`` tasks) send ONE frame per executed action chunk, so a policy server can
only assemble a frame history at the chunk cadence (every ``exec_horizon`` control steps).
Z-sight checkpoints with ``img_history_size`` H > 1 were trained on H frames at
``vision_expert_stride`` S control steps (the released SIMPLE checkpoint: H = 3, S = 10 at 50 Hz). The
``z_sight*`` agents therefore buffer every control step's head frame and send ``image`` as an
(H, h, w, 3) clip at offsets [-(H-1)S, ..., -S, 0] -- oldest first, clamped to the first frame
of the episode exactly as the training loader clamps its window indices. H and S are read from
the server's ``GET /config`` (``video_frames_per_chunk`` / ``video_stride``, see
``z_sight.deploy.simple_http_server``), so the same agents serve any Z-sight checkpoint.
State packing, action decoding and the WBC hand-off are inherited unchanged from the psi0
agents: an eval differs from a psi0 eval only in what the policy sees.

Install: copy ``z_sight_decoupled_wbc.py`` (this file) and ``z_sight.py`` to
``<SIMPLE>/src/simple/baselines/`` (the package is installed editable) and evaluate with
``eval-decoupled-wbc <task> z_sight_decoupled_wbc ...`` / ``eval <task> z_sight ...``. ``ZSIGHT_HISTORY_FRAMES`` / ``ZSIGHT_HISTORY_STRIDE``
override the server-advertised window.
"""

import json
import os
import time
import urllib.request
from collections import deque

import numpy as np

from simple.baselines.psi0_decoupled_wbc import Psi0DecoupledWbcAgent

IMAGE_KEY = "head_stereo_left"


def select_clip(buffer, frames: int, stride: int) -> np.ndarray:
    """``frames`` entries of ``buffer`` (one per control step, oldest first) at ``stride`` steps,
    aligned to the newest entry and clamped to the oldest one (episode start).

    A ``None`` entry is a control step whose observation carried no Isaac render (the dev fork's
    ``--isaac-render on-query`` mode); such an index falls back to the nearest EARLIER rendered
    frame. With renders requested every ``stride`` steps (see ``ZSightClipMixin.needs_render_next``)
    the selected indices are rendered frames and the fallback never fires."""
    n = len(buffer)
    if n == 0:
        raise ValueError("empty frame buffer")
    indices = [max(0, n - 1 - i * stride) for i in range(frames - 1, -1, -1)]
    out = []
    for i in indices:
        j = i
        while j > 0 and buffer[j] is None:
            j -= 1
        if buffer[j] is None:  # only un-rendered frames so far: take the newest rendered one, if any
            rendered = [f for f in buffer if f is not None]
            if not rendered:
                raise ValueError("frame buffer holds no rendered frame")
            out.append(rendered[-1])
        else:
            out.append(buffer[j])
    return np.stack(out, axis=0)


def fetch_server_config(host: str, port: int, timeout_s: float = 600.0) -> dict:
    url = f"http://{host}:{port}/config"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # server still warming up
            if time.monotonic() > deadline:
                raise RuntimeError(f"no policy server config at {url}: {exc}") from exc
            time.sleep(5)


class ClipHistory:
    """Per-control-step frame buffer that yields the server's history window as a clip."""

    def __init__(self, host: str, port: int):
        cfg = fetch_server_config(host, port)
        self.frames = int(os.environ.get("ZSIGHT_HISTORY_FRAMES") or cfg.get("video_frames_per_chunk") or 1)
        self.stride = int(os.environ.get("ZSIGHT_HISTORY_STRIDE") or cfg.get("video_stride") or 1)
        if self.frames < 1 or self.stride < 1:
            raise ValueError(f"bad history window: {self.frames} frames at stride {self.stride}")
        self._buffer = deque(maxlen=(self.frames - 1) * self.stride + 1)
        print(f"[z_sight agent] {self.frames}-frame clip at stride {self.stride} control steps "
              f"(server {host}:{port}, {cfg.get('model')}, chunk {cfg.get('action_horizon')})")

    def push(self, observation, rendered: bool = True) -> None:
        """Append this control step's head frame; ``rendered=False`` (the step's image is a MuJoCo
        stand-in under ``--isaac-render on-query``) appends a ``None`` placeholder so the stride
        arithmetic of :func:`select_clip` stays aligned without contaminating the clip."""
        frame = observation.get(IMAGE_KEY) if observation is not None else None
        if frame is None:
            return
        self._buffer.append(np.array(frame, copy=True) if rendered else None)

    def clip(self) -> np.ndarray:
        return select_clip(self._buffer, self.frames, self.stride)

    def clear(self) -> None:
        self._buffer.clear()


class ZSightClipMixin:
    """Shared by the Teleop and MP z_sight agents: buffers rendered frames and tells the dev fork's
    ``--isaac-render on-query`` eval loop which steps need an Isaac render.

    The loop calls ``needs_render_next()`` after ``get_action`` and before ``env.step``; the
    answer decides whether the NEXT observation carries an Isaac image. psi0's agents only need
    the frame that starts a new action chunk (queue empty). The clip needs, in addition, the
    frames at stride S behind every query step, so render whenever the next step index is a
    multiple of S (queries happen at multiples of the chunk length, itself a multiple of S in the
    released SIMPLE checkpoint: 30 and 10). Everything else behaves exactly as before in ``always`` mode.
    """

    def _init_clip(self, host: str, port: int) -> None:
        self._clip = ClipHistory(host, port)
        self.client = ClipClient(self.client, self)
        self._clip_step = 0            # index of the observation about to be consumed
        self._next_rendered = True     # the first observation of an episode is an Isaac render

    def needs_render_next(self) -> bool:
        queue_empty = len(getattr(self, "_action_queue", ())) == 0
        # a single-frame checkpoint (frames == 1) only needs the chunk-start frame, like psi0
        stride_hit = self._clip.frames > 1 and (self._clip_step + 1) % self._clip.stride == 0
        self._next_rendered = queue_empty or stride_hit
        return self._next_rendered

    def _push_clip_frame(self, observation) -> None:
        self._clip.push(observation, rendered=self._next_rendered)
        self._clip_step += 1
        self._next_rendered = True     # "always" mode never calls needs_render_next

    def _reset_clip(self) -> None:
        self._clip.clear()
        self._clip_step = 0
        self._next_rendered = True


class ClipClient:
    """Wraps the psi0 agent's ``HttpActionClient``: swaps the single current frame for the
    agent's clip and tags the request with the agent's session (one server, many sim workers)."""

    def __init__(self, inner, agent):
        self._inner, self._agent = inner, agent

    def query_action(self, image_dict, instruction, state_dict, condition_dict, history=None,
                     dataset="simple", gt_action=None):
        clip = self._agent._clip.clip()
        image_dict = {key: clip for key in image_dict}
        history = dict(history or {})
        history.setdefault("session_id", f"z_sight-{os.getpid()}-{id(self._agent):x}")
        history.setdefault("step_index", int(getattr(self._agent, "_global_step_idx", 0)))
        return self._inner.query_action(image_dict, instruction, state_dict, condition_dict,
                                        history=history, dataset=dataset, gt_action=gt_action)


class ZSightDecoupledWbcAgent(ZSightClipMixin, Psi0DecoupledWbcAgent):
    def __init__(self, robot, host: str, port: int, **kwargs):
        super().__init__(robot, host, port, **kwargs)
        self._init_clip(host, port)

    def get_action(self, observation, instruction=None, info=None, conditions=None, **kwargs):
        self._push_clip_frame(observation)
        return super().get_action(observation, instruction=instruction, info=info,
                                  conditions=conditions, **kwargs)

    def reset(self, **kwargs):
        super().reset(**kwargs)
        self._reset_clip()
