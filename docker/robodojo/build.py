"""Build pinned simulator dependencies; executed only during docker build."""
import json
import subprocess
import tomllib
from pathlib import Path

from build_compat import isaaclab_source


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def main():
    config = tomllib.loads(Path('/tmp/recipe/deployment.toml').read_text())
    native = Path('/opt/native/RoboDojo')
    run('git', 'clone', '--no-checkout', config['repository'], native)
    run('git', '-C', native, 'checkout', '--detach', config['revision'])
    run('git', '-C', native, 'submodule', 'update', '--init', '--recursive')
    constraints = Path('/tmp/recipe/constraints.txt')
    # Exact CUDA wheel local versions prevent a later dependency install replacing them.
    constraints.write_text('\n'.join(config['constraints'] + [
        'torch==2.7.0+cu126', 'torchvision==0.22.0+cu126', 'torchaudio==2.7.0+cu126']))

    def pip(*args):
        run('uv', 'pip', 'install', '--python', '/opt/env/bin/python',
            '--constraint', constraints, *args)

    pip('torch==2.7.0+cu126', 'torchvision==0.22.0+cu126', 'torchaudio==2.7.0+cu126',
        '--index-url', 'https://download.pytorch.org/whl/cu126')
    pip('isaacsim[all,extscache]==5.1.0', '--extra-index-url', 'https://pypi.nvidia.com',
        '--index-strategy', 'unsafe-best-match')
    pip('-r', native / 'scripts/requirements.txt', *config['packages'])
    pip(*config['build_tools'])
    lab = isaaclab_source(native, Path('/opt/native/IsaacLab'))
    # Match the bundled Isaac Sim 5.1 importer; leave driver validation enabled.
    kit = lab / 'apps/isaaclab.python.kit'
    original = kit.read_text()
    old = '"isaacsim.asset.importer.urdf" = {version = "2.4.31", exact = true}'
    if old not in original:
        raise ValueError('Pinned importer declaration changed; review compatibility')
    kit.write_text(original.replace(old, old.replace('2.4.31', '2.4.30')))
    packages = [arg for name in config['isaaclab_extensions']
                for arg in ('--editable', lab / 'source' / name)]
    pip(*packages, '--no-build-isolation')
    pip(str(native / 'third_party/curobo') + '[cu12]', '--no-build-isolation')
    pip('rich>=13', 'huggingface-hub>=0.28,<2', 'pillow>=10', 'PyYAML>=6,<7',
        'jsonschema>=4.18', 'httpx>=0.28,<1', 'fastapi==0.115.7',
        'uvicorn==0.29.0', 'pydantic==2.11.7')
    (native / 'Assets').symlink_to('/tmp/robodojo-assets/Assets')
    Path('/opt/robodojo-build.json').write_text(json.dumps({
        'recipe': config, 'torch_index_used': 'https://download.pytorch.org/whl/cu126',
        'urdf_importer': '2.4.30', 'driver_check_disabled': False,
    }, indent=2))
    with open('/opt/robodojo-packages.txt', 'w') as output:
        subprocess.run(['uv', 'pip', 'freeze', '--python', '/opt/env/bin/python'],
                       stdout=output, check=True)
    run('/opt/env/bin/python', '-c',
        'import torch, importlib.util; assert torch.__version__ == "2.7.0+cu126"; '
        'assert all(importlib.util.find_spec(n) for n in ("isaacsim", "isaaclab", "curobo"))')


if __name__ == '__main__':
    main()
