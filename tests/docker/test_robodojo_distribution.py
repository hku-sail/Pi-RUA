"""Distribution checks that do not need Docker, downloads, or a GPU."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'docker/robodojo' / f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_export_has_all_local_copy_inputs_and_valid_hashes(tmp_path):
    target = tmp_path / 'distribution'
    manifest = module('export').export(target, ROOT)
    for name, sha in manifest.items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == sha
    for line in (target / 'Dockerfile').read_text().splitlines():
        if line.startswith('COPY ') and '--from=' not in line:
            assert (target / line.split()[1]).exists(), line
    assert (target / 'runtime/pi_rua/envs/deployment/doctor.py').is_file()
    assert (target / 'runtime/pi_rua/envs/adapters/robodojo/deployment.toml').is_file()
    assert not any('.git' in p.parts or '__pycache__' in p.parts for p in target.rglob('*'))
    assert json.loads((target / 'bundle.json').read_text())['sha256'] == manifest
    with pytest.raises(FileExistsError):
        module('export').export(target, ROOT)


def asset_fixture(root):
    path = root / 'Assets/example.bin'
    path.parent.mkdir()
    path.write_bytes(b'robot')
    config = {'asset_repository': 'example/repo', 'asset_revision': 'abc'}
    manifest = {'repository': 'example/repo', 'revision': 'abc', 'files': [
        {'path': 'Assets/example.bin', 'size': 5, 'algorithm': 'sha256',
         'digest': hashlib.sha256(b'robot').hexdigest()}]}
    return path, config, manifest


def test_asset_digest_and_corruption(tmp_path):
    path, config, manifest = asset_fixture(tmp_path)
    assets = module('assets')
    assert assets.verify(tmp_path, manifest, config) == 1
    assert assets.digest(path, 'git-sha1') == hashlib.sha1(b'blob 5\0robot').hexdigest()
    path.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='corrupt'):
        assets.verify(tmp_path, manifest, config)


@pytest.mark.parametrize('change', ['revision', 'empty', 'traversal', 'missing'])
def test_asset_manifest_rejects_invalid_input(tmp_path, change):
    path, config, manifest = asset_fixture(tmp_path)
    if change == 'revision':
        manifest['revision'] = 'other'
    elif change == 'empty':
        manifest['files'] = []
    elif change == 'traversal':
        manifest['files'][0]['path'] = 'Assets/../../secret'
    else:
        path.unlink()
    with pytest.raises(ValueError):
        module('assets').verify(tmp_path, manifest, config)


def test_entrypoint_rejects_path_escape_before_startup():
    result = subprocess.run([sys.executable, str(ROOT / 'docker/robodojo/entrypoint.py'),
                             'serve', '--task', '../bad'], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'single path components' in result.stderr


def test_doctor_requires_license_opt_in():
    env = dict(os.environ)
    env.pop('OMNI_KIT_ACCEPT_EULA', None)
    result = subprocess.run([sys.executable, str(ROOT / 'docker/robodojo/entrypoint.py'),
                             'doctor', '--task', 'push_T'], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'OMNI_KIT_ACCEPT_EULA' in result.stderr
