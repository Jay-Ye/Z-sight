import logging
import math
import time
from contextlib import ExitStack

import websockets.sync.client
from typing_extensions import override

from z_sight.deploy.client import base_policy as _base_policy
from z_sight.deploy.client import msgpack_numpy

logger = logging.getLogger(__name__)


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.

    Optional timeouts bound connection/metadata acquisition and waiting for an
    inference reply. Defaults retain the legacy unlimited waits. A timed-out request
    closes the client (its late reply can no longer be matched to an observation), so
    the caller creates a new one. Call close() when finished; reset() remains a no-op
    for the stateless wire protocol.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int | None = None,
        api_key: str | None = None,
        *,
        connect_timeout: float | None = None,
        request_timeout: float | None = None,
    ) -> None:
        for name, value in (
            ("connect_timeout", connect_timeout),
            ("request_timeout", request_timeout),
        ):
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive, or None")
        self._connect_timeout = connect_timeout
        self._request_timeout = request_timeout
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._connection_stack: ExitStack | None = None
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def _wait_for_server(self) -> tuple[websockets.sync.client.ClientConnection, dict]:
        logger.info(f"Waiting for server at {self._uri}...")
        deadline = (
            None
            if self._connect_timeout is None
            else time.monotonic() + self._connect_timeout
        )
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(
                    f"Timed out connecting to policy server at {self._uri}"
                )
            try:
                headers = (
                    {"Authorization": f"Api-Key {self._api_key}"}
                    if self._api_key
                    else None
                )
                with ExitStack() as stack:
                    conn = stack.enter_context(
                        websockets.sync.client.connect(
                            self._uri,
                            compression=None,
                            max_size=None,
                            additional_headers=headers,
                            # Synchronous inference can exceed the default keepalive interval.
                            ping_interval=None,
                            open_timeout=remaining,
                            close_timeout=10
                            if self._connect_timeout is None
                            else min(1, self._connect_timeout),
                        )
                    )
                    remaining = (
                        None
                        if deadline is None
                        else max(0, deadline - time.monotonic())
                    )
                    raw = conn.recv(timeout=remaining)
                    if isinstance(raw, str):
                        # Text frames carry remote exceptions, not malformed metadata.
                        raise RuntimeError(f"Error in policy server handshake:\n{raw}")  # noqa: TRY004
                    metadata = msgpack_numpy.unpackb(raw)
                    if not isinstance(metadata, dict):
                        raise TypeError("Policy server metadata must be a dictionary")
                    self._connection_stack = stack.pop_all()
                    return conn, metadata
            except ConnectionRefusedError:
                logger.info("Still waiting for server...")
                time.sleep(
                    5
                    if deadline is None
                    else min(5, max(0, deadline - time.monotonic()))
                )

    @override
    def infer(self, obs: dict) -> dict:
        if self._connection_stack is None:
            raise ConnectionError(
                f"policy client to {self._uri} is closed (a timed-out request closes it: the "
                "late reply would be returned for the wrong observation); create a new client"
            )
        data = self._packer.pack(obs)
        self._ws.send(data)
        try:
            response = self._ws.recv(timeout=self._request_timeout)
        except TimeoutError:
            self.close()
            raise
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")  # noqa: TRY004
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass

    def close(self) -> None:
        """Close the connection; safe to call more than once."""
        stack, self._connection_stack = self._connection_stack, None
        if stack is not None:
            stack.close()

    def __enter__(self) -> "WebsocketClientPolicy":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
