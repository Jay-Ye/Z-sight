"""SIMPLE (USC PSI Lab) ``HttpActionClient`` server in front of an Z-sight policy.

SIMPLE's psi0 baseline agents (``simple.baselines.psi0`` for the ``*MP-v0`` tasks,
``simple.baselines.psi0_decoupled_wbc`` for the ``*Teleop-v0`` tasks) POST one observation
per action chunk to ``/act`` and execute every returned row before asking again. This server
speaks that protocol for a checkpoint trained on the ``simple_g1`` embodiment (SIMPLE's
32-D psi0-flat state / 36-D action layout), so SIMPLE evaluates an Z-sight policy through
its unmodified psi0 agents. ``--upstream`` puts the same front end in front of any Z-sight
websocket policy server (e.g. FastWam's) instead of an in-process checkpoint.

Wire format (``simple/baselines/client.py``): JSON, numpy arrays encoded as
``{"__numpy__": base64, "dtype": descr, "shape": [...]}``.

    POST /act    {"image": {"rgb_head_stereo_left": uint8 (H, W, 3) or (T, H, W, 3)},
                  "instruction": str, "history": {"reset": bool, ...},
                  "state": {"states": float32 (1, 32)}, "condition": {}, "gt_action": [],
                  "dataset_name": "simple", "timestamp": str}
              -> {"action": float32 (exec_horizon, 36), "err": 0.0, "traj_image": uint8 (1, 1, 3)}
    GET  /health, /healthz -> 200;  GET /config -> chunk settings;  POST /flush -> 200

State/action packing is the embodiment's key order from the checkpoint's server metadata
(the dataset's modality.json), for simple_g1:

    state  32 = left_hand 7 | right_hand 7 | left_arm 7 | right_arm 7 | rpy 3 | height 1
    action 36 = the same 32 | torso_vx 1 | torso_vy 1 | torso_vyaw 1 | target_yaw 1

Video history: a model trained with ``img_history_size`` H sees H frames at a fixed step
stride S (``vision_expert_stride``; server metadata ``video_history``). Two ways to supply it:

- a clip-aware agent (``scripts/simple/z_sight_decoupled_wbc.py``, installed into SIMPLE
  as ``simple.baselines.z_sight_decoupled_wbc``) reads H and S from ``GET /config``
  (``video_frames_per_chunk`` / ``video_stride``), buffers every control step's frame and
  sends ``image`` as an (H, h, w, 3) clip at offsets [-(H-1)S, ..., -S, 0], oldest first,
  clamped to the episode's first frame like the training loader. The clip IS the history.
- SIMPLE's unmodified psi0 agents send ONE frame per executed chunk; the server then keeps
  the last H request frames per session, i.e. a history at the chunk cadence (exec_horizon
  steps), which matches training only when exec_horizon == S. Logged once as a warning.

    python -m z_sight.deploy.simple_http_server --checkpoint <dir> --port 22085
    python -m z_sight.deploy.simple_http_server --upstream 127.0.0.1:8000 --port 22085

The server binds 127.0.0.1 by default and has no authentication; pass ``--host 0.0.0.0``
when SIMPLE runs in another container or host. ``/flush`` is accepted and ignored. Errors:
400 for a malformed request, 502 for a backend reply that does not fit the embodiment,
504 when inference exceeds ``--request-timeout``, 500 otherwise.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import itertools
import json
import logging
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.format import descr_to_dtype, dtype_to_descr

from z_sight.deploy.sim_observations import FrameHistory

logger = logging.getLogger("simple-http")

DEFAULT_IMAGE_KEY = "rgb_head_stereo_left"
MAX_REQUEST_BYTES = 256 * 1024 * 1024  # a 50-frame 360x640 clip is ~35 MB


class BadRequest(ValueError):
    """The request cannot be served as sent (HTTP 400)."""


class BadBackendReply(RuntimeError):
    """The policy backend answered with something that does not fit the embodiment (HTTP 502)."""


# ----------------------------------------------------------------------------- wire codec


def encode_numpy(obj: Any) -> Any:
    """SIMPLE's JSON convention: arrays -> {"__numpy__", "dtype", "shape"}, recursively."""
    if isinstance(obj, np.ndarray):
        data = obj.tobytes()  # C order regardless of the array's layout
        return {"__numpy__": base64.b64encode(data).decode(), "dtype": dtype_to_descr(obj.dtype),
                "shape": list(obj.shape)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: encode_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode_numpy(v) for v in obj]
    return obj


def decode_numpy(obj: Any) -> Any:
    if isinstance(obj, dict):
        if "__numpy__" in obj:
            arr = np.frombuffer(base64.b64decode(obj["__numpy__"]), descr_to_dtype(obj["dtype"]))
            shape = obj.get("shape")
            return arr.reshape(shape) if shape else arr[0]
        return {k: decode_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode_numpy(v) for v in obj]
    return obj


# ----------------------------------------------------------------------------- backends


class LocalPolicyBackend:
    """An in-process ``z_sight.policy.policy.Policy`` loaded from a checkpoint dir."""

    def __init__(self, checkpoint: str, *, embodiment: str | None, num_steps: int,
                 device: str, compile_mode: str) -> None:
        from z_sight.data.gr00t.embodiment_tags import EmbodimentTag
        from z_sight.policy.policy import Policy

        tag = EmbodimentTag.resolve(embodiment) if embodiment else None
        self.policy = Policy.from_checkpoint(
            Path(checkpoint).resolve(), embodiment_tag=tag, num_steps=num_steps,
            device=device, compile_mode=compile_mode,
        )
        self._metadata = self.policy.server_metadata()

    def get_server_metadata(self) -> dict:
        return self._metadata

    def infer(self, obs: dict) -> dict:
        return self.policy.infer(obs)

    def warmup(self, image_hw: tuple[int, int]) -> None:
        self.policy.warmup(image_size=image_hw)

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


class WebsocketBackend:
    """An Z-sight-protocol websocket policy server (``scripts/serve.py``, FastWam serving)."""

    def __init__(self, upstream: str, *, connect_timeout: float | None = None,
                 request_timeout: float | None = None) -> None:
        from z_sight.deploy.client.websocket_client_policy import WebsocketClientPolicy

        host, _, port = upstream.rpartition(":")
        self.client = WebsocketClientPolicy(
            host=host or "127.0.0.1", port=int(port),
            connect_timeout=connect_timeout, request_timeout=request_timeout,
        )
        self._metadata = self.client.get_server_metadata()

    def get_server_metadata(self) -> dict:
        return self._metadata

    def infer(self, obs: dict) -> dict:
        return self.client.infer(obs)

    def warmup(self, image_hw: tuple[int, int]) -> None:
        pass

    def reset(self) -> None:
        self.client.reset()

    def close(self) -> None:
        self.client.close()


# ----------------------------------------------------------------------------- adapter


class SimplePolicyAdapter:
    """Flat SIMPLE observation -> per-key Z-sight obs; per-key actions -> flat chunk."""

    def __init__(self, backend: Any, *, embodiment: str | None = None,
                 exec_horizon: int | None = None, image_key: str = DEFAULT_IMAGE_KEY,
                 canonical_instructions: dict[str, str] | None = None) -> None:
        self.backend = backend
        # Optional {normalized text: training string}: SIMPLE's eval sets replay several
        # instructions that differ from the training strings only by punctuation/spacing
        # (" pick up the cracker box from table1,locomotion to table2,and place  on table2.").
        # With a map, such a request is served with the training string; genuinely different
        # instructions (no normalized match) pass through unchanged.
        self.canonical = dict(canonical_instructions or {})
        self._canonical_seen: dict[str, str] = {}
        md = backend.get_server_metadata()
        embodiments = md.get("embodiments") or {}
        if not embodiments:
            raise ValueError("backend metadata lists no embodiments")
        emb = embodiment or md.get("default_embodiment") or next(iter(embodiments))
        if emb not in embodiments:
            raise ValueError(f"embodiment {emb!r} not served; have {sorted(embodiments)}")
        spec = embodiments[emb]
        views = list(spec.get("image_keys") or [])
        if len(views) != 1:
            raise ValueError(f"{emb}: SIMPLE provides one camera, checkpoint wants {views}")
        self.embodiment = emb
        self.view = views[0]
        self.image_key = image_key
        for group in ("state_keys", "action_keys"):
            unsized = [k for k, d in spec[group].items() if d is None]
            if unsized:
                raise ValueError(
                    f"{emb}: {group} {unsized} have no width in the server metadata "
                    "(the checkpoint is missing their statistics)"
                )
        self.state_keys = [(k, int(d)) for k, d in spec["state_keys"].items()]
        self.action_keys = [(k, int(d)) for k, d in spec["action_keys"].items()]
        self.state_dim = sum(d for _, d in self.state_keys)
        self.action_dim = sum(d for _, d in self.action_keys)
        self.action_horizon = int(spec["action_horizon"])
        self.exec_horizon = int(exec_horizon or self.action_horizon)
        if not 1 <= self.exec_horizon <= self.action_horizon:
            raise ValueError(
                f"exec_horizon {self.exec_horizon} must be in [1, {self.action_horizon}]")
        hist = md.get("video_history") or {}
        self.history_frames = int(hist.get("frames", 1) or 1)
        self.history_stride = int(hist.get("stride_steps", 1) or 1)
        # Single-frame clients: successive request frames ARE the history. SIMPLE's eval runs
        # several sim workers against one server, each tagging requests with
        # history['session_id'], so the history is kept per session (a shared one would
        # interleave frames from different episodes). Clip clients bypass this buffer.
        self.histories: dict[str, FrameHistory] = {}
        self._history_last_use: dict[str, float] = {}
        self.session_idle_s = 1800.0
        self._cadence_warned = False

    def _history_for(self, session: str) -> FrameHistory:
        history = self.histories.get(session)
        if history is None:
            now = time.monotonic()
            for sid in [s for s, t in self._history_last_use.items() if now - t > self.session_idle_s]:
                self.histories.pop(sid, None)
                self._history_last_use.pop(sid, None)
            history = self.histories[session] = FrameHistory(frames=self.history_frames, stride=1)
        self._history_last_use[session] = time.monotonic()
        return history

    def describe(self) -> dict:
        return {
            "embodiment": self.embodiment, "view": self.view, "image_key": self.image_key,
            "state_keys": dict(self.state_keys), "action_keys": dict(self.action_keys),
            "state_dim": self.state_dim, "action_dim": self.action_dim,
            "action_horizon": self.action_horizon, "exec_horizon": self.exec_horizon,
            "history_frames": self.history_frames, "history_stride": self.history_stride,
        }

    def reset(self, session: str | None = None) -> None:
        """Clear one session's frame history (all of them without a session). The backend
        is reset too: Z-sight policies keep no per-session state, so an episode reset of
        one sim worker cannot disturb another."""
        if session is None:
            self.histories.clear()
            self._history_last_use.clear()
        else:
            self._history_for(session).reset()
        self.backend.reset()

    def split_state(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        try:
            flat = np.asarray(flat, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise BadRequest(f"state.states is not a float array: {exc}") from exc
        if flat.shape[0] != self.state_dim:
            raise BadRequest(f"state has {flat.shape[0]} dims, {self.embodiment} needs {self.state_dim}")
        if not np.isfinite(flat).all():
            raise BadRequest("state.states contains NaN or inf")
        out, i = {}, 0
        for key, dim in self.state_keys:
            out[key] = flat[i:i + dim]
            i += dim
        return out

    @staticmethod
    def normalize_instruction(text: str) -> str:
        return "".join(ch for ch in text.lower() if ch.isalnum())

    def canonical_text(self, text: str) -> str:
        mapped = self.canonical.get(text) or self.canonical.get(self.normalize_instruction(text), text)
        if text not in self._canonical_seen and len(self._canonical_seen) < 256:  # log-once, bounded
            self._canonical_seen[text] = mapped
            logger.info("instruction %r -> %s", text, repr(mapped) if mapped != text else "unchanged")
        return mapped

    @staticmethod
    def load_canonical_instructions(path: str) -> dict[str, str]:
        """Instruction map for ``canonical_text``. A LeRobot ``meta/tasks.jsonl`` (one {"task": ...}
        per line) maps every training string's normalized form to itself (format-only differences
        are undone). A ``.json`` file holding {"eval string": "training string"} maps those exact
        eval strings (normalized forms too), so even genuinely different eval sentences are served
        with the task's training string."""
        p = Path(path)
        out: dict[str, str] = {}
        if p.suffix == ".json":
            for src, dst in json.loads(p.read_text()).items():
                out[str(src)] = str(dst)
                out[SimplePolicyAdapter.normalize_instruction(str(src))] = str(dst)
            return out
        for line in p.read_text().splitlines():
            if line.strip():
                task = str(json.loads(line)["task"])
                out[SimplePolicyAdapter.normalize_instruction(task)] = task
        return out

    def join_action(self, per_key: dict[str, np.ndarray]) -> np.ndarray:
        """Per-key backend actions -> ``(exec_horizon, action_dim)`` float32, validated."""
        parts = []
        for key, dim in self.action_keys:
            try:
                a = np.asarray(per_key[key], dtype=np.float32)
            except (KeyError, TypeError, ValueError) as exc:
                raise BadBackendReply(f"backend reply lacks a usable {key!r} action: {exc}") from exc
            if a.ndim != 2 or a.shape[1] != dim:
                raise BadBackendReply(f"backend {key!r} action has shape {a.shape}, want (horizon, {dim})")
            parts.append(a)
        rows = {p.shape[0] for p in parts}
        if len(rows) != 1:
            raise BadBackendReply(f"action keys disagree on the horizon: {rows}")
        chunk = np.concatenate(parts, axis=1)
        if chunk.shape[0] < self.exec_horizon:
            raise BadBackendReply(f"backend returned {chunk.shape[0]} rows, exec_horizon is {self.exec_horizon}")
        if not np.isfinite(chunk).all():
            raise BadBackendReply("backend action contains NaN or inf")
        return np.ascontiguousarray(chunk[: self.exec_horizon])

    def parse_frames(self, request: dict) -> np.ndarray:
        """The request image as a ``(T, H, W, 3)`` uint8 clip (T = 1 for a single frame)."""
        images = request.get("image") or {}
        if not isinstance(images, dict):
            raise BadRequest("request image must be a {key: array} mapping")
        img = images.get(self.image_key)
        if img is None:
            if len(images) != 1:
                raise BadRequest(f"request has no {self.image_key!r} image (got {sorted(images)})")
            img = next(iter(images.values()))
        frames = np.asarray(img)
        if frames.ndim == 3:
            frames = frames[None]
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] == 0:
            raise BadRequest(f"image must be (H, W, 3) or (T, H, W, 3), got {frames.shape}")
        if frames.dtype != np.uint8:
            raise BadRequest(f"image must be uint8, got {frames.dtype}")
        return frames

    def act(self, request: dict) -> np.ndarray:
        meta = request.get("history") or {}
        session = str(meta.get("session_id") or meta.get("client_id") or "default")
        frames = self.parse_frames(request)
        state = request.get("state") or {}
        flat = state.get("states") if isinstance(state, dict) else state
        if flat is None:
            raise BadRequest("request has no state.states")
        states = self.split_state(flat)
        # The request is valid from here on; only now may it touch the session state.
        if meta.get("reset"):
            self.reset(session)
        history = self._history_for(session)
        history.append({self.view: frames[-1]})
        if frames.shape[0] > 1:
            # A client-side clip at the trained cadence (oldest -> newest) is the history
            # itself; a short clip (episode start) is clamped to its first frame like the
            # training loader clamps window indices.
            clip = frames[-self.history_frames:]
            if clip.shape[0] < self.history_frames:
                pad = np.repeat(clip[:1], self.history_frames - clip.shape[0], axis=0)
                clip = np.concatenate([pad, clip])
            images = {self.view: clip[-1] if self.history_frames == 1 else clip}
        else:
            images = history.stacked()
            if self.history_frames > 1 and self.exec_horizon != self.history_stride and not self._cadence_warned:
                self._cadence_warned = True
                logger.warning(
                    "single-frame requests: the history is the last %d request frames, one per "
                    "executed chunk of %d steps, but the checkpoint was trained at stride %d; "
                    "use a clip-aware agent (simple.baselines.z_sight_decoupled_wbc) for the trained cadence",
                    self.history_frames, self.exec_horizon, self.history_stride)
        text = str(request.get("instruction") or "")
        if self.canonical:
            text = self.canonical_text(text)
        obs = {
            "images": images,
            "states": states,
            "text": text,
            "embodiment_tag": self.embodiment,
        }
        return self.join_action(self.backend.infer(obs))


# ----------------------------------------------------------------------------- HTTP server


class SimpleHttpServer:
    def __init__(self, adapter: SimplePolicyAdapter, *, host: str, port: int, fps: float,
                 request_timeout: float | None = None) -> None:
        self.adapter = adapter
        self.host, self.port, self.fps = host, int(port), float(fps)
        self.request_timeout = request_timeout
        # Every policy call (warmup included) runs on this one thread: compiled CUDA graphs
        # and per-thread cuDNN handles break when inference hops between request threads.
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy")
        self._request_ids = itertools.count(1)

    def run_on_policy_thread(self, fn, *args, timeout: float | None = None):
        """Run ``fn`` on the policy thread; ``concurrent.futures.TimeoutError`` after ``timeout``."""
        return self.executor.submit(fn, *args).result(timeout=timeout)

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.adapter.backend.close()

    def config(self) -> dict:
        d = self.adapter.describe()
        return {
            "model": "z-sight", "action_horizon": d["exec_horizon"], "chunk_size": d["action_horizon"],
            "action_dim": d["action_dim"], "state_dim": d["state_dim"], "embodiment": d["embodiment"],
            # Clip-aware agents (z_sight_decoupled_wbc) collect this many frames at
            # this stride (control steps) and send them as one (T, H, W, 3) image.
            "history_frames": d["history_frames"], "video_frames_per_chunk": d["history_frames"],
            "video_stride": d["history_stride"],
            "fps": self.fps,
        }

    def act(self, body: dict) -> dict:
        t0 = time.perf_counter()
        action = self.run_on_policy_thread(self.adapter.act, body, timeout=self.request_timeout)
        n = next(self._request_ids)
        if n <= 3 or n % 50 == 0:
            img = next(iter((body.get("image") or {}).values()), None)
            logger.info("act #%d: %s rows in %.0f ms, image %s (%r)", n, action.shape[0],
                        (time.perf_counter() - t0) * 1e3, getattr(img, "shape", None),
                        (body.get("instruction") or "")[:60])
        return {"action": action, "err": 0.0, "traj_image": np.zeros((1, 1, 3), dtype=np.uint8)}

    def make_httpd(self) -> ThreadingHTTPServer:
        """Bind the HTTP server (``port`` 0 picks a free port: ``httpd.server_address``)."""
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # quiet access log
                pass

            def _send(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _error(self, status: int, exc: BaseException) -> None:
                self._send(status, {"err": f"{type(exc).__name__}: {exc}"})

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/health", "/healthz"):
                    self._send(HTTPStatus.OK, {"status": "ok"})
                elif path == "/config":
                    self._send(HTTPStatus.OK, outer.config())
                else:
                    self._send(HTTPStatus.NOT_FOUND, {"err": f"unknown path {path}"})

            def _read_body(self) -> bytes | None:
                """The request body, or None after an error reply was sent."""
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    if length < 0:
                        raise ValueError("negative Content-Length")
                except ValueError as exc:
                    self._error(HTTPStatus.BAD_REQUEST, exc)
                    self.close_connection = True
                    return None
                if length > MAX_REQUEST_BYTES:
                    self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                               {"err": f"body of {length} bytes exceeds {MAX_REQUEST_BYTES}"})
                    self.close_connection = True
                    return None
                return self.rfile.read(length) if length else b""

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                raw = self._read_body()
                if raw is None:
                    return
                if path == "/flush":
                    self._send(HTTPStatus.OK, {"status": "ok"})
                    return
                if path != "/act":
                    self._send(HTTPStatus.NOT_FOUND, {"err": f"unknown path {path}"})
                    return
                try:
                    body = decode_numpy(json.loads(raw))
                    if not isinstance(body, dict):
                        raise BadRequest("request body must be a JSON object")
                except (json.JSONDecodeError, UnicodeDecodeError, BadRequest, KeyError, TypeError, ValueError) as exc:
                    self._error(HTTPStatus.BAD_REQUEST, exc)
                    return
                try:
                    reply = outer.act(body)
                except BadRequest as exc:
                    self._error(HTTPStatus.BAD_REQUEST, exc)
                except BadBackendReply as exc:
                    logger.error("backend reply rejected: %s", exc)
                    self._error(HTTPStatus.BAD_GATEWAY, exc)
                except concurrent.futures.TimeoutError as exc:
                    logger.error("inference exceeded %.1f s", outer.request_timeout)
                    self._error(HTTPStatus.GATEWAY_TIMEOUT, exc)
                except Exception as exc:  # the client surfaces err/text; keep serving
                    logger.exception("act failed")
                    self._error(HTTPStatus.INTERNAL_SERVER_ERROR, exc)
                else:
                    self._send(HTTPStatus.OK, encode_numpy(reply))

        httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        httpd.daemon_threads = True
        return httpd

    def serve_forever(self) -> None:
        httpd = self.make_httpd()
        logger.info("SIMPLE http server on http://%s:%d  %s", *httpd.server_address[:2],
                    json.dumps(self.adapter.describe()))
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="Z-sight checkpoint dir (metadata.pt + model.safetensors + norm_stats.pt)")
    src.add_argument("--upstream", help="host:port of an Z-sight websocket policy server to front instead")
    ap.add_argument("--embodiment", default=None, help="embodiment served (default: the checkpoint's default)")
    ap.add_argument("--exec-horizon", type=int, default=None,
                    help="rows of each chunk returned to SIMPLE (default: the full action horizon)")
    ap.add_argument("--image-key", default=DEFAULT_IMAGE_KEY, help="SIMPLE request image key")
    ap.add_argument("--canonical-instructions", default=None, metavar="TASKS_JSONL|MAP_JSON",
                    help="training-set meta/tasks.jsonl (requests whose instruction matches a training "
                         "string up to case/punctuation/whitespace are served with that string) or a "
                         "{eval string: training string} .json map")
    ap.add_argument("--num-steps", type=int, default=10, help="flow-matching denoising steps")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile-mode", default="auto")
    ap.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--image-size", type=int, nargs=2, default=(360, 640), metavar=("H", "W"),
                    help="SIMPLE camera frame size, for warmup")
    ap.add_argument("--fps", type=float, default=50.0, help="control rate reported by /config")
    ap.add_argument("--request-timeout", type=float, default=None, metavar="S",
                    help="fail an /act request (504) when inference takes longer; default: wait")
    ap.add_argument("--upstream-connect-timeout", type=float, default=None, metavar="S",
                    help="--upstream: give up connecting after this long; default: retry forever")
    ap.add_argument("--upstream-request-timeout", type=float, default=None, metavar="S",
                    help="--upstream: fail a request the upstream does not answer in time; default: wait")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=22085)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.checkpoint:
        backend = LocalPolicyBackend(args.checkpoint, embodiment=args.embodiment, num_steps=args.num_steps,
                                     device=args.device, compile_mode=args.compile_mode)
    else:
        backend = WebsocketBackend(args.upstream, connect_timeout=args.upstream_connect_timeout,
                                   request_timeout=args.upstream_request_timeout)
    canonical = (SimplePolicyAdapter.load_canonical_instructions(args.canonical_instructions)
                 if args.canonical_instructions else None)
    adapter = SimplePolicyAdapter(backend, embodiment=args.embodiment, exec_horizon=args.exec_horizon,
                                  image_key=args.image_key, canonical_instructions=canonical)
    server = SimpleHttpServer(adapter, host=args.host, port=args.port, fps=args.fps,
                              request_timeout=args.request_timeout)
    try:
        if args.warmup:
            logger.info("warming up on the policy thread ...")
            server.run_on_policy_thread(backend.warmup, tuple(args.image_size))
        server.serve_forever()
    finally:
        server.close()


if __name__ == "__main__":
    main()
