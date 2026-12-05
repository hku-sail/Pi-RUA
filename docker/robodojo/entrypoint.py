"""Prepare container-local asset configs and run the bundled environment service or its six-step doctor."""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'assets':
        os.execv(sys.executable, [sys.executable, '/usr/local/lib/robodojo-assets.py', *sys.argv[2:]])
    if len(sys.argv) > 1 and sys.argv[1] not in ('serve', 'doctor'):
        os.execvp(sys.argv[1], sys.argv[1:])
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--run-id', default='smoke')
    parser.add_argument('--startup-timeout', type=float, default=600)
    parser.add_argument('--port', type=int, default=18760)
    parser.add_argument('--no-depth', action='store_true')
    args = parser.parse_args(sys.argv[2:])
    for value in (args.task, args.run_id):
        if not value or Path(value).name != value or value in ('.', '..'):
            parser.error('task and run-id must be single path components')
    if os.environ.get('OMNI_KIT_ACCEPT_EULA') != 'YES':
        parser.error('Set OMNI_KIT_ACCEPT_EULA=YES after accepting the NVIDIA Omniverse EULA')
    if not 1 <= args.port <= 65535 or args.startup_timeout <= 0:
        parser.error('port must be 1..65535 and startup-timeout must be positive')
    Path(os.environ.get('TMPDIR', '/outputs/tmp')).mkdir(parents=True, exist_ok=True)
    native = Path('/opt/native/RoboDojo')
    assets = Path('/opt/assets')
    layout = assets / 'Eval_Layout/RoboDojo/arx_x5/0' / f'{args.task}_0.json'
    if not layout.is_file():
        parser.error(f'Missing frozen layout: {layout}; mount the pinned Assets directory')
    if not (native / 'task/RoboDojo/config' / f'{args.task}.yml').is_file():
        parser.error(f'Unknown task: {args.task}')
    from pi_rua.envs.adapters.robodojo.assets import asset_overlay, verify_robot_configs
    prepared = asset_overlay(assets, Path('/tmp/robodojo-assets/Assets'))
    subprocess.run([sys.executable, str(native / 'utils/update_embodiment_config_path.py')],
                   cwd=prepared.parent, check=True)
    verify_robot_configs(prepared)
    runtime = Path(os.environ['XDG_RUNTIME_DIR'])
    runtime.mkdir(parents=True, exist_ok=True)
    runtime.chmod(0o700)
    # Kit requires explicit root opt-in in a root-owned container.
    if os.geteuid() == 0:
        os.environ['OMNI_KIT_ALLOW_ROOT'] = '1'
    if sys.argv[1] == 'doctor':
        from pi_rua.envs.deployment.doctor import run_doctor
        report = run_doctor('robodojo', runtime_python=sys.executable, native_root=native,
                            assets_dir=prepared, task=args.task, gpu=0,
                            startup_timeout_s=args.startup_timeout, keep_artifacts=True,
                            report_path=Path('/outputs') / f'{args.run_id}-doctor.json')
        import json
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report['passed'] else 1)
    command = [sys.executable, '-m', 'pi_rua.envs.adapters.robodojo.environment.server',
               '--native-root', str(native), '--task', args.task,
               '--layout', str(layout), '--layout-sha256', hashlib.sha256(layout.read_bytes()).hexdigest(),
               '--output-dir', f'/outputs/{args.run_id}', '--run-id', args.run_id,
               '--host', '0.0.0.0', '--port', str(args.port)]
    if args.no_depth:
        command.append('--no-depth')
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
