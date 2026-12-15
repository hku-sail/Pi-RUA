"""Generate the independent native distribution from the same public source tree."""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import tomli_w

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
from release_contents import public_files


def stage_runtime(root: Path, destination: Path, *, files: dict[str, bytes] | None = None) -> None:
    source_files = files if files is not None else public_files(root, include_exp_runner=False)
    pyproject_text = (
        source_files['pyproject.toml'].decode('utf-8')
        if 'pyproject.toml' in source_files
        else (root / 'pyproject.toml').read_text()
    )
    metadata = tomllib.loads(pyproject_text)
    project = metadata['project']
    excluded = metadata['tool']['pi-rua']['runtime']['exclude-dependencies']
    project['name'] = 'pi-rua-runtime'
    project['readme'] = 'docs/packaging/pypi-runtime.md'
    project['description'] = 'Native service runtime for pi-rua; install in a separate environment'
    project['dependencies'] = [requirement for requirement in project['dependencies']
                               if re.split(r'[<>=!~\[; ]', requirement)[0] not in excluded]
    project.pop('scripts', None)
    # Native runtime wheel ships only pi_rua (never planner-only exp_runner or monorepo workspace).
    metadata['tool']['setuptools']['packages']['find']['include'] = ['pi_rua*']
    if 'uv' in metadata.get('tool', {}):
        metadata['tool'].pop('uv', None)
    # Manual benchmark services need the same lightweight adapter dependencies.
    # Planner, development and other deployment extras remain excluded.
    project['optional-dependencies'] = {
        'benchmarks': project['optional-dependencies']['benchmarks'],
    }
    # Both distributions own the same pi_rua modules, but are never dependencies of one
    # another. Keeping the main wheel intact preserves upgrades from 0.1.0.
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in source_files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (destination / 'pyproject.toml').write_text(tomli_w.dumps(metadata))
    manifest_text = (
        source_files['MANIFEST.in'].decode('utf-8')
        if 'MANIFEST.in' in source_files
        else (root / 'MANIFEST.in').read_text()
    )
    manifest_lines = [
        line for line in manifest_text.splitlines()
        if 'src/exp_runner' not in line
    ]
    (destination / 'MANIFEST.in').write_text('\n'.join(manifest_lines) + '\n')
