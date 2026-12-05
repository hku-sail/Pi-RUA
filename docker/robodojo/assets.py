"""Download pinned HF assets and verify every file against upstream blob metadata."""
import argparse
import hashlib
import json
import tomllib
from pathlib import Path, PurePosixPath


def digest(path, algorithm):
    size = path.stat().st_size
    h = hashlib.sha256() if algorithm == 'sha256' else hashlib.sha1()
    if algorithm == 'git-sha1':
        h.update(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(root, manifest, config):
    if manifest['repository'] != config['asset_repository'] or manifest['revision'] != config['asset_revision']:
        raise ValueError('Asset manifest does not match the pinned recipe')
    if not manifest['files']:
        raise ValueError('Empty asset manifest')
    for entry in manifest['files']:
        relative = PurePosixPath(entry['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'Assets':
            raise ValueError(f'Unsafe asset path: {relative}')
        if entry['algorithm'] not in ('sha256', 'git-sha1'):
            raise ValueError('Unknown digest algorithm')
        path = root / str(relative)
        if not path.is_file() or path.stat().st_size != entry['size'] or digest(path, entry['algorithm']) != entry['digest']:
            raise ValueError(f'Missing or corrupt asset: {path}')
    return len(manifest['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download', 'verify'])
    parser.add_argument('--directory', type=Path, default=Path('/data'))
    args = parser.parse_args()
    config = tomllib.loads(Path('/opt/robodojo-recipe.toml').read_text())
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    record = root / 'asset-manifest.json'
    if args.command == 'download':
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().dataset_info(config['asset_repository'], revision=config['asset_revision'], files_metadata=True)
        entries = []
        for item in info.siblings:
            if not item.rfilename.startswith('Assets/'):
                continue
            entries.append({'path': item.rfilename, 'size': item.size,
                            'algorithm': 'sha256' if item.lfs else 'git-sha1',
                            'digest': item.lfs.sha256 if item.lfs else item.blob_id})
        manifest = {'repository': config['asset_repository'], 'revision': config['asset_revision'], 'files': entries}
        snapshot_download(repo_id=config['asset_repository'], repo_type='dataset',
                          revision=config['asset_revision'], allow_patterns=['Assets/**'], local_dir=root)
        count = verify(root, manifest, config)
        temporary = record.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(record)
    else:
        count = verify(root, json.loads(record.read_text()), config)
    print(json.dumps({'verified_files': count, 'revision': config['asset_revision']}))


if __name__ == '__main__':
    main()
