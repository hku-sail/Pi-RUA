"""Install a wheel with full dependencies and check SDK imports/configuration outside the checkout.

Usage: python scripts/validation/sdk_release.py WHEEL NEW_DIRECTORY [--installer uv]
An optional --wheelhouse supplies offline dependencies without skipping resolution.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import venv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--installer', choices=('pip', 'uv'), default='pip')
    parser.add_argument('--wheelhouse', type=Path)
    parser.add_argument('--upgrade-from', help='Install this published main-package version before upgrading')
    args = parser.parse_args()
    wheel, directory = args.wheel.resolve(), args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(('PI_RUA_', 'UNI_ROBOT_AGENT_'))
                   and key != 'ANTHROPIC_BASE_URL'}
    environment.update(PYTHONPATH='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    target = directory / 'venv'
    venv.create(target, with_pip=True)
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    def command(parts):
        subprocess.run([str(part) for part in parts], cwd=directory, env=environment, check=True)
    install = [python, '-m', 'pip', 'install'] if args.installer == 'pip' else [
        shutil.which('uv') or 'uv', 'pip', 'install', '--link-mode', 'copy', '--python', python]
    source = ['--no-index', '--find-links', args.wheelhouse.resolve()] if args.wheelhouse else []
    if args.upgrade_from:
        command([*install, *source, f'pi-rua=={args.upgrade_from}'])
    command([*install, *source, wheel])
    command([python, '-I', '-c', '''import pathlib,sys,pi_rua
for name in pi_rua.__all__:
    getattr(pi_rua, name)
assert pathlib.Path(pi_rua.__file__).is_relative_to(sys.prefix)
assert pathlib.Path(pi_rua.__file__).with_name('py.typed').is_file()
assert not any(n in sys.modules for n in ('isaacsim', 'mujoco', 'torch'))
print('Installed SDK:', pi_rua.__file__)
'''])
    executable = python.parent / ('pi-rua.exe' if os.name == 'nt' else 'pi-rua')
    command([executable, '--version'])
    command([executable, '--help'])
    command([python, '-m', 'pi_rua', '--version'])
    command([python, '-m', 'pi_rua.run', '--version'])
    command([python, '-I', '-c', f"""import json, subprocess, sys, tempfile
from pathlib import Path
from pi_rua.runtime.artifacts.assets import RESOLVED_HARNESS_FILENAME, freeze_assets
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import EpisodeRunSpec, ModelEndpointSpec

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    resolved = resolve_harness(
        {{
            'schema_version': 2,
            'name': 'sdk_release_smoke',
            'skills': {{'enabled': False}},
            'sensors': {{'cameras': ['agentview', 'robot0_eye_in_hand'], 'image_size': 320}},
        }},
        model={{'provider_profile': 'passthrough.responses'}},
    )
    freeze_assets(resolved, workspace_root=root, run_dir=root / 'bundle')
    bundle_path = str((root / 'bundle' / RESOLVED_HARNESS_FILENAME).resolve())
    for integration in ('robodojo', 'robouse'):
        spec = EpisodeRunSpec(
            harness_bundle_path=bundle_path,
            integration=integration,
            task='smoke_task',
            output_dir=str(root / 'out'),
            env_url='http://127.0.0.1:18760',
            model=ModelEndpointSpec(
                model='validation-model',
                provider_profile='tencent.responses',
                provider_url='https://tokenhub.tencentmaas.com/v1',
                reasoning_effort='high',
                agent_python={str(python)!r},
            ),
        )
        res = subprocess.run(
            [sys.executable, '-m', 'pi_rua.run', '--episode-spec', '-', '--validate-config'],
            input=spec.model_dump_json(),
            text=True,
            capture_output=True,
            check=True,
        )
        assert 'Configuration valid' in res.stdout
"""])
    command([python, '-I', '-c', """from pathlib import Path
from importlib.util import find_spec
import pi_rua
from pi_rua import Session, SessionConfig, SetupConfig, DeploymentConfig
from pi_rua.runtime.context.prompt import get_prompt_builder
from pi_rua.envs.adapters import load_integration
from pi_rua.runtime.provider.registry import build_provider_adapter
assert build_provider_adapter('tencent.responses', client_protocol='responses').profile_name == 'tencent.responses'
import sys
load_integration('robodojo')
load_integration('robouse')
assert not any(name in sys.modules for name in ('isaacsim', 'mujoco', 'torch', 'scipy'))
root = Path(pi_rua.__file__).parent
assert callable(get_prompt_builder('robodojo'))
assert get_prompt_builder('robodojo') is not get_prompt_builder('*')
assert callable(get_prompt_builder('robouse'))
assert get_prompt_builder('robouse') is not get_prompt_builder('*')
for resource in ('envs/adapters/robodojo/deployment.toml',
                 'envs/adapters/libero/recipes/libero.toml',
                 'envs/adapters/robolab/deployment.toml',
                 'envs/adapters/robouse/recipes/mujoco.toml'):
    assert (root / resource).is_file(), resource
session = Session(SessionConfig(integration='robouse',
    env_url='http://127.0.0.1:18760', no_sam3=True))
session.close()  # Validate configuration only; do not connect or finalize an episode.
SetupConfig(integration='robodojo')
DeploymentConfig(integration='robodojo', task='stack_bowls')
rgb = DeploymentConfig(integration='robodojo', task='stack_bowls',
                       depth=False, camera_calibration=False).resolve()
assert rgb.depth is False and rgb.camera_calibration is False
try:
    DeploymentConfig(integration='robodojo', task='stack_bowls',
                     camera_calibration=False).resolve()
except ValueError as error:
    assert 'requires --no-depth' in str(error)
else:
    raise AssertionError('Uncalibrated depth configuration accepted')
from pi_rua.envs.adapters.robodojo.prompt import load_task_requirements
assert load_task_requirements('make_kong') == ''
assert '2 cm' not in load_task_requirements('arrange_largest_number_random')
assert 'object itself more than 10 cm' in load_task_requirements('general_pickup')
for name in ('robodojo_internal', 'efe', 'franka_robotiq', 'franka_sharpa', '_franka', 'dexterous_hand'):
    assert find_spec(f'pi_rua.envs.adapters.{name}') is None, name
    assert not (root / 'envs' / 'adapters' / name).exists(), name
for name in ('gripper', 'nonexistent_integration_probe', 'robodojo_internal', 'efe', 'franka_robotiq', 'franka_sharpa'):
    try:
        Session(SessionConfig(integration=name, env_url='http://127.0.0.1:18760', no_sam3=True))
    except ValueError as error:
        assert 'not available' in str(error)
    else:
        raise AssertionError(f'Unavailable integration accepted: {name}')
assert find_spec('pi_rua.runtime.tools.dexterous_hand') is None
assert not (root / 'runtime' / 'tools' / 'dexterous_hand').exists()
print('Offline SDK configuration, unavailable-entry errors and packaged resources: OK')
"""])
    command([python, '-m', 'pip', 'check'])
    if args.upgrade_from:
        # Detect module ownership left behind by an upgrade or another distribution.
        command([python, '-m', 'pip', 'uninstall', '-y', 'pi-rua'])
        command([python, '-I', '-c', "import importlib.util; assert importlib.util.find_spec('pi_rua') is None"])


if __name__ == '__main__':
    main()
