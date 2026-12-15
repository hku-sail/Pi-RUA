# i2rt Station Setup

The repository supplies the adapter, final manipulation protocol and panel, without real station paths, serial numbers, extrinsics, TCP files or control-contract snapshots. `configs/stations/` is ignored; preferably keep private assets outside the source tree. Do not force-add them to Git.

## Environments and dependencies

Hardware services run on Linux with three RealSense USB connections, usable CAN interfaces, the PEAR/i2rt SDK and robot model assets. Bind CAN adapters by serial number rather than assuming interface numbers remain stable. Each station records its camera models, SDK version and calibration compatibility.

Pi-RUA and PEAR use separate Python environments. Pi-RUA handles models, cameras, geometry, panel and Trace; `pear_python` loads the native SDK configuration. The `i2rt-perception` extra neither installs PEAR/model assets nor creates CAN interfaces.

```sh
uv sync --extra i2rt-perception
uv pip install --python .venv/bin/python -r tools/station_console/requirements.txt
```

The extra includes SciPy >=1.16, OpenCV, python-can and Linux pyrealsense2. The panel also pins imageio-ffmpeg. The host needs Codex, bubblewrap (`bwrap`), `flock` and GNU `readlink -f`, with a working isolation environment. Install virtual environments in their intended runtime locations rather than moving environments with fixed interpreter paths.

Launchers target an existing deployment layout. There is no installer for PEAR, assets, device permissions or release manifests. The CLI validates `source_sha256` in `manifest.json` beside the deployed source; cloning alone does not generate that file. A station maintainer must prepare and verify assets before software and physical acceptance.

The host proxy holds credentials: `DEEPSEEK_API_KEY` for DeepSeek and `M3_LAB_API_KEY` for M3 profiles. Available models are defined by [i2rt_model_profiles.py](../../scripts/deployment/i2rt_model_profiles.py); the protocol selects the agent backend. Never place keys in panel JSON, tasks, prompts or Git.

## Panel JSON

Create a private server JSON file. This is a field template: required empty paths must be filled before launch, and no hardware-ready default calibration is supplied.

```json
{
  "source": "",
  "runtime": "",
  "pear_python": "",
  "controller_config": "",
  "station_config": "",
  "runs": "",
  "task_file": "",
  "port": 18780,
  "minimum_free_gb": 5,
  "trace_enabled": true
}
```

| Field | Private station value |
| --- | --- |
| source | Deployed source containing scripts, src, tools and configs |
| runtime | Runtime root containing `.venv`, `config` and `panel-current` |
| pear_python | Python executable with PEAR/i2rt SDK installed |
| controller_config | Frozen PEAR configuration bound to TCP and control contract |
| station_config | Geometry JSON referencing private station assets |
| runs | Formal record directory, normally `runs/evaluation` under runtime |
| task_file | Optional task text; leave empty to enter a task in the panel |

Optional `debug_runs` selects the debug directory; omission uses `debug` beside `runs`. Do not set it to an empty string. Optional `model_preflight` points to model diagnostics; omit it when unused. Operators supply all host paths, preferably absolute paths to avoid working-directory ambiguity.

Geometry JSON requires actual `arm_urdf`, `station_urdf`, `cameras`, `follower_serials`, `profile`, `perception_candidate`, `tcp_calibration` and `control_contract` entries. Keep the established 848x480@30 profile. URDFs, calibration files and SHA-256 pins, validation records, CAN and camera serials remain private. Asset paths resolve relative to the station JSON or may use private absolute paths. Repository cleanup does not require refitting an already valid calibration or changing the frozen contract.

See `--help` for `i2rt_export_tcp.py` and `i2rt_export_control_contract.py`. Their outputs contain local model paths/hashes and remain on the server. Exporting a contract does not perform physical calibration validation.

## Launchers

Set these variables in the private launch environment; repository scripts have no machine-specific path defaults:

| Launcher | Required environment variables |
| --- | --- |
| `run_i2rt_panel.sh` | `I2RT_RUNTIME`, `I2RT_PANEL_CONFIG` |
| `run_i2rt_station_guarded.sh` / `run_i2rt_station.sh` | `I2RT_RUNTIME`, `I2RT_PEAR_PYTHON`, `I2RT_CONTROLLER_CONFIG`, `I2RT_STATION_CONFIG`, `I2RT_TASK_FILE` |

Wrappers use `panel-current/source` for source, runtime `.venv/bin/python` for the panel and `panel-current/python` for the CLI. Prepare runtime `config`; both entries share `station-owner.lock` there. No first-install packager is included. Do not launch wrappers before arranging this layout.

Credentials normally come from exported environment variables. Both wrappers optionally source a trusted private shell file explicitly selected by `I2RT_MODEL_ENV_FILE`; this must be an absolute, readable path. That file may export credentials for multiple providers. No credential-file location is guessed, and no secret is printed. When updating an existing wrapper that previously loaded credentials implicitly, set this variable or export credentials in the service environment before restarting. See [Panel Operations](operations.md).

## Sandbox paths and offline tests

`/app`, `/runtime`, `/output`, `/bridge` and `/home/agent` are bubblewrap virtual paths. `/proc`, `/sys` and `/dev` are Linux interfaces. These are not developer workspace paths and must not be blanked out. Explicit arguments map actual host directories into the sandbox.

Default tests generate temporary URDF, TCP and calibration fixtures without reading private `configs/stations`. Actual-asset offline validation uses `I2RT_OFFLINE_STATION_CONFIG` and `I2RT_OFFLINE_CONTROLLER_CONFIG`; never commit their values or files. These tests do not drive hardware.

## Preflight and startup boundaries

After setup, run `sh scripts/deployment/run_i2rt_panel.sh` from server source. Startup checks profile, TCP/controller provenance and contract, then initializes the OFF bridge. Operator actions open devices and execute motion; see [Panel Operations](operations.md).

For CLI software preflight, use `sh scripts/deployment/run_i2rt_station_guarded.sh`, which defaults to no motor enable. `--enable-hardware` enters hardware execution. `--no-model` disables model calls only; it is not a no-hardware switch. The CLI is an alternative entry, not another control owner while the panel is online.

Before upgrades, end tasks/recording and have the operator release control and confirm OFF. Update small changes in place; keep at most one complete previous deployment for major changes. Do not mix new source with mismatched contract/calibration pins. Record new-station or geometry-change acceptance separately using [Troubleshooting & Validation](troubleshooting.md).
