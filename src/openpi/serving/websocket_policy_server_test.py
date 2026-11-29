import asyncio

import numpy as np
from openpi_client import msgpack_numpy
import pytest
from websockets.exceptions import ConnectionClosedOK

from openpi.serving import websocket_policy_server


class _Connection:
    remote_address = ("localhost", 12345)

    def __init__(self, requests):
        self.requests = iter(requests)
        self.responses = []

    async def recv(self):
        try:
            return msgpack_numpy.packb(next(self.requests))
        except StopIteration:
            raise ConnectionClosedOK(None, None) from None

    async def send(self, payload):
        self.responses.append(msgpack_numpy.unpackb(payload))


class _OrdinaryPolicy:
    def infer(self, obs):
        return {"actions": obs["state"][None, :]}


class _RTCPolicy:
    def __init__(self):
        self.calls = []

    def infer(self, obs, prev_action=None, *, use_rtc=False):
        self.calls.append((obs, prev_action, use_rtc))
        return {"actions": np.zeros((32, 2)), "origin_actions": np.ones((32, 2))}


@pytest.mark.parametrize("envelope", [False, True])
def test_server_keeps_ordinary_protocol_compatible(envelope):
    obs = {"state": np.array([1.0, 2.0])}
    request = {"obs": obs, "use_rtc": False} if envelope else obs
    connection = _Connection([request])
    server = websocket_policy_server.WebsocketPolicyServer(_OrdinaryPolicy())
    asyncio.run(server._handler(connection))  # noqa: SLF001
    np.testing.assert_array_equal(connection.responses[1]["actions"], [[1, 2]])


def test_server_accepts_rtc_first_and_following_requests():
    obs = {"state": np.array([1.0, 2.0])}
    previous = np.arange(64, dtype=np.float32).reshape(32, 2)
    connection = _Connection(
        [
            {"obs": obs, "prev_action": None, "use_rtc": True},
            {"obs": obs, "prev_action": previous, "use_rtc": True},
        ]
    )
    instance = _RTCPolicy()
    server = websocket_policy_server.WebsocketPolicyServer(instance)
    asyncio.run(server._handler(connection))  # noqa: SLF001
    assert instance.calls[0][1] is None
    assert instance.calls[0][2] is True
    np.testing.assert_array_equal(instance.calls[1][1], previous)
    assert instance.calls[1][2] is True
    assert connection.responses[2]["origin_actions"].shape == (32, 2)
    assert "server_timing" in connection.responses[2]
