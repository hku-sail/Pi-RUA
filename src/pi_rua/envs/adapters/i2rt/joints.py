"""Bounded DM telemetry with an explicit, operator-authorized disable-feedback mode.

Protocol source: i2rt 120c3c8 motor_config_tool/dm_motor_registers.py.
Default: only register READs. Old firmware may require the separately selected
disable-feedback mode. That mode sends FF*7 FD and removes torque; arms MUST be
physically supported. No path sends enable, setpoint, zero, register-write or save.
"""

from __future__ import annotations

import fcntl
import math
import os
import struct
import tempfile
import time
from pathlib import Path


def interfaces():
    result = {}
    for path in Path("/sys/class/net").glob("can*"):
        for parent in (path.joinpath("device").resolve(), *path.joinpath("device").resolve().parents):
            if (parent / "idVendor").exists():
                result[(parent / "serial").read_text().strip()] = path.name
                break
    return result


def read_register(bus, motor_id, address, timeout=0.05):
    import can

    if motor_id not in range(1, 7):
        raise ValueError("Only arm joints 1..6 may be queried")
    if address not in (20, 21, 81):
        raise ValueError("Only gear ratio, PMAX and xout register reads are permitted")
    payload = bytes([motor_id, 0, 0x33, address, 0, 0, 0, 0])
    for _ in range(3):
        bus.send(can.Message(arbitration_id=0x7FF, is_extended_id=False, data=payload))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reply = bus.recv(timeout=max(0, deadline - time.monotonic()))
            if reply is None:
                break
            d = reply.data
            if reply.is_error_frame or reply.is_extended_id or len(d) != 8:
                continue
            if reply.arbitration_id in (0x7FF, motor_id + 16) and d[:4] == payload[:4]:
                value = struct.unpack("<f", d[4:])[0]
                if not math.isfinite(value):
                    raise ValueError(f"Motor {motor_id}: unsupported/nonfinite register {address}")
                return value
    raise TimeoutError(f"Motor {motor_id}: no valid register {address} reply")


def read_disabled_position(bus, motor_id, pmax, timeout=0.05):
    import can

    if motor_id not in range(1, 7) or not math.isfinite(pmax) or pmax <= 0:
        raise ValueError("Invalid joint or verified position scale")
    # Drain only bounded pre-existing responses before this transaction.
    for _ in range(64):
        if bus.recv(timeout=0) is None:
            break
    else:
        raise RuntimeError("Unexpected continuous CAN traffic")
    bus.send(can.Message(arbitration_id=motor_id, is_extended_id=False, data=bytes([255] * 7 + [253])))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        reply = bus.recv(timeout=max(0, deadline - time.monotonic()))
        if reply is None:
            break
        d = reply.data
        if reply.is_error_frame or reply.is_extended_id or reply.arbitration_id != motor_id + 16 or len(d) != 8:
            continue
        if (d[0] & 15) != motor_id:
            continue
        if (d[0] >> 4) != 0:
            raise RuntimeError(f"Motor {motor_id}: feedback does not confirm disabled state ({d[0] >> 4})")
        return ((d[1] << 8) | d[2]) / 65535.0 * (2 * pmax) - pmax
    raise TimeoutError(f"Motor {motor_id}: no disabled-state feedback")


class JointReader:
    def __init__(self, serials, *, mode="register"):
        if mode not in ("register", "disable-feedback"):
            raise ValueError("Unknown telemetry mode")
        self.mode, self.scales = mode, {}
        self.serials, self.buses, self.locks = serials, {}, []
        self.channels = {}

    def __enter__(self):
        import can

        try:
            actual = interfaces()
            for side, serial in sorted(self.serials.items()):
                channel = actual[serial]
                self.channels[side] = channel
                if not int((Path("/sys/class/net") / channel / "flags").read_text(), 16) & 1:
                    raise RuntimeError(f"{side} {serial} ({channel}) is DOWN")
                lock = open(os.path.join(tempfile.gettempdir(), f"yam-station-{os.getuid()}-{channel}.lock"), "a+")
                self.locks.append(lock)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                counter = Path("/sys/class/net") / channel / "statistics/tx_packets"
                before = counter.read_text()
                time.sleep(0.1)
                if counter.read_text() != before:
                    raise RuntimeError(f"{channel}: another writer is active")
                self.buses[side] = can.Bus(interface="socketcan", channel=channel, receive_own_messages=False)
                if self.mode == "disable-feedback":
                    scales = []
                    for i in range(1, 7):
                        expected_ratio = 40 if i <= 3 else 10
                        if abs(read_register(self.buses[side], i, 20) - expected_ratio) > 0.01:
                            raise ValueError(f"{side} joint {i}: not the expected Ultra v1 motor")
                        scale = read_register(self.buses[side], i, 21)
                        if abs(scale - 12.5) > 0.001:
                            raise ValueError(f"{side} joint {i}: unexpected PMAX {scale}")
                        scales.append(scale)
                    self.scales[side] = scales
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def sample(self):
        start = time.monotonic()
        values = {
            side: [
                read_disabled_position(bus, i, self.scales[side][i - 1])
                if self.mode == "disable-feedback"
                else read_register(bus, i, 81)
                for i in range(1, 7)
            ]
            for side, bus in self.buses.items()
        }
        return {
            "started_monotonic_s": start,
            "ended_monotonic_s": time.monotonic(),
            "raw_joints_rad": values,
            "source": "DM_" + self.mode,
            "position_scales": self.scales,
            "enable_commands_sent": False,
            "channels": self.channels,
            "adapter_serials": self.serials,
        }

    def __exit__(self, *_):
        for bus in self.buses.values():
            bus.shutdown()
        self.buses.clear()
        for lock in self.locks:
            lock.close()
        self.locks.clear()
