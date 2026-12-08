"""Generic websocket policy server.

Handler: send metadata on connect; recv msgpack obs; policy.infer(obs); send msgpack action.
Health check: GET /healthz -> 200 OK.
"""

from __future__ import annotations

import asyncio
import http
import logging
import traceback
from typing import Any

import websockets.asyncio.server as _server
import websockets.frames

from z_sight.deploy.client import msgpack_numpy
from z_sight.inference_protocol import supports_seeded_inference

logger = logging.getLogger(__name__)


def infer_with_seed(policy: Any, obs: dict, *, enabled: bool = True) -> dict:
    """Optionally isolate a request's RNG state; legacy requests are unchanged.

    This controls PyTorch sampling, NumPy, and Python RNGs. It does not
    promise identical floating-point results across hardware or software builds.
    In the validated Qwen3.5 reduce-overhead path, diffusion noise is sampled
    outside compiled/captured kernels. Other compiled paths must not opt in.
    """
    if "inference_seed" not in obs:
        return policy.infer(obs)
    seed = obs["inference_seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("inference_seed must be an integer in [0, 2**32)")
    if not enabled:
        raise ValueError("This model/compile mode has not been validated for per-request inference_seed")
    import random
    import numpy as np
    import torch

    request = {key: value for key, value in obs.items() if key != "inference_seed"}
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return policy.infer(request)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class WebsocketPolicyServer:
    """Serves a policy over websocket protocol.

    Parameters
    ----------
    policy:
        Any object with an ``infer(obs: dict) -> dict`` method.
    host:
        Bind address (default ``"0.0.0.0"``).
    port:
        Port number. If ``None``, the OS picks a free port (retrieve via
        ``server.sockets[0].getsockname()[1]`` after binding).
    metadata:
        Arbitrary dict sent to the client immediately on connect (packed via
        msgpack_numpy). Useful for embedding action-key / horizon info.
    """

    def __init__(
        self,
        policy: Any,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = dict(metadata or {})
        checkpoint = self._metadata.get("checkpoint", {})
        self._seed_enabled = supports_seeded_inference(
            checkpoint.get("compile_mode", "off"), checkpoint.get("sampling_family")
        )
        self._metadata["inference_seed"] = {
            "supported": self._seed_enabled,
            "request_field": "inference_seed",
            "min": 0,
            "max": 2**32 - 1,
            "scope": "isolated PyTorch, NumPy, and Python RNG state; diffusion noise outside compiled/captured kernels",
            "cross_hardware_bitwise_reproducible": False,
        }
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        """Block forever, serving requests (asyncio.run entry point)."""
        asyncio.run(self._run())

    async def _run(self) -> None:
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            # No keepalive pings: a simulator client can hold the GIL for tens of seconds
            # while rendering and would miss the pong, closing a healthy connection (1011).
            ping_interval=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection) -> None:
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        # Send metadata on connect
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                raw = await websocket.recv()
                obs = msgpack_numpy.unpackb(raw)
                action = infer_with_seed(self._policy, obs, enabled=self._seed_enabled)
                await websocket.send(packer.pack(action))

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                tb = traceback.format_exc()
                logger.error(f"Error during inference:\n{tb}")
                await websocket.send(tb)
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(
    connection: _server.ServerConnection,
    request: _server.Request,
) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None
