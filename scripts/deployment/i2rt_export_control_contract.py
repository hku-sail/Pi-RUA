"""Freeze control facts from approved PEAR config; never imports a hardware driver."""

import argparse
import hashlib
import json
from pathlib import Path

from pi_rua.envs.adapters.i2rt.control_contract import ControlContract, derive_contract


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controller-config", type=Path, required=True)
    p.add_argument("--station-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.station_config.read_text())
    base = a.station_config.parent
    raw = a.controller_config.read_bytes()
    model = {key: hashlib.sha256((base / cfg[key]).read_bytes()).hexdigest() for key in ("arm_urdf", "station_urdf")}
    tcp = cfg.get("tcp_calibration", {})
    if tcp and hashlib.sha256((base / tcp["path"]).read_bytes()).hexdigest() != tcp["sha256"]:
        raise ValueError("Station TCP pin mismatch")
    value = derive_contract(json.loads(raw), hashlib.sha256(raw).hexdigest(), model, tcp.get("sha256"))
    ControlContract(value).check_controller_config(a.controller_config)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        f.write(json.dumps(value, indent=2) + "\n")
    print(
        json.dumps(
            dict(path=a.output.name, sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(), hardware_opened=False)
        )
    )


if __name__ == "__main__":
    main()
