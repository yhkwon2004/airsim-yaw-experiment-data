"""Minimal synchronous client for the AirSim v1 MessagePack RPC interface."""
import argparse
from pathlib import Path
from secrets import randbelow
import socket

import msgpack


class AirSim:
    def __init__(self, port, timeout=20):
        endpoint = ("127.0.0.1", port)
        try:
            self.connection = socket.create_connection(endpoint, timeout)
        except OSError as error:
            if getattr(error, "winerror", None) != 10048:
                raise
            for attempt in range(8):
                try:
                    self.connection = socket.create_connection(
                        endpoint, timeout, ("127.0.0.1", 55000+randbelow(9000)))
                    break
                except OSError as retry:
                    if getattr(retry, "winerror", None) != 10048 or attempt == 7:
                        raise
        self.inbox = msgpack.Unpacker(raw=True, strict_map_key=False, max_buffer_size=32 << 20)
        self.sequence = 0

    def close(self):
        self.connection.close()

    def call(self, method, *args):
        self.sequence += 1
        self.connection.sendall(msgpack.packb([0, self.sequence, method, args], use_bin_type=True))
        while True:
            for kind, sequence, error, result in self.inbox:
                if kind != 1 or sequence != self.sequence:
                    raise RuntimeError(f"Unexpected response to {method}")
                if error is not None:
                    raise RuntimeError(f"{method}: {error!r}")
                return result
            block = self.connection.recv(65536)
            if not block:
                raise ConnectionError(f"AirSim disconnected during {method}")
            self.inbox.feed(block)

    def image(self, camera="0"):
        payload = self.call("simGetImage", camera, 0, "")
        data = bytes(payload)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError(f"AirSim did not deliver a PNG for camera {camera}")
        return data


def pose(x, y, z, yaw_deg=0):
    from math import cos, radians, sin
    half = radians(yaw_deg)/2
    return {"position": {"x_val": float(x), "y_val": float(y), "z_val": float(z)},
            "orientation": {"w_val": cos(half), "x_val": 0., "y_val": 0., "z_val": sin(half)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    client = AirSim(args.port)
    try:
        print("ping", client.call("ping"))
        for name, params in [("getServerVersion", ()), ("listVehicles", ()),
                             ("simGetVehiclePose", ("",)), ("getCarState", ("",)),
                             ("simGetCameraInfo", ("0", "")),
                             ("simListSceneObjects", (".*(Cone|Car|Barrel|Vehicle|Traffic).*",))]:
            try:
                value = client.call(name, *params)
                print(name, str(value)[:3500], flush=True)
            except RuntimeError as exc:
                print(exc, flush=True)
        if args.png:
            args.png.write_bytes(client.image())
    finally:
        client.close()
