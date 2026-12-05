# i2rt Station Console

Server-side operator panel for the i2rt YAM dual-arm integration. It owns the controller bridge, cameras, model task lifecycle and recording, and reuses the shared Trace viewer. Local browsers connect through SSH port forwarding.

| Goal | Documentation |
| --- | --- |
| Understand the integration | [i2rt overview](../../docs/i2rt/index.md) · [Architecture and control contracts](../../docs/i2rt/architecture.md) |
| Prepare private configuration and start the server | [Station setup](../../docs/i2rt/station-setup.md) |
| Operate, pause, replay and export | [Panel operations and records](../../docs/i2rt/operations.md) |
| Diagnose issues and run offline tests | [Troubleshooting and validation](../../docs/i2rt/troubleshooting.md) |

The runtime and configuration paths must be supplied explicitly. This directory does not include a station's calibration, controller configuration or credentials.
