# pi-rua-runtime

Native service runtime for [`pi-rua`](https://pypi.org/project/pi-rua/).
For the episode CLI and Python SDK, install `pi-rua` instead.

Environment preparation (`./exp env install` or `pi_rua.setup()`) installs this
package at the matching version in a separate native environment alongside
simulator or perception dependencies. This distribution excludes planner SDK
dependencies so native runtimes can retain their own compatible versions of
shared libraries.

Both packages are built from the same source and contain the same `pi_rua`
modules. **Never install both in the same Python environment.** Neither package
depends on the other. Simulators, assets, checkpoints, and GPU drivers are
separate prerequisites.

See the [Pi-RUA documentation](https://pi-rua.com/docs/) for setup and usage.
