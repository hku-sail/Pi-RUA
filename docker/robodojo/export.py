"""Export a self-contained, checksummed Docker context without Git or credentials."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def export(destination, repository):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    scripts = repository / 'docker/robodojo'
    for name in ('build.py', 'entrypoint.py', 'assets.py', 'README.md', 'compose.yaml'):
        shutil.copy2(scripts / name, destination / name)
    dockerfile = (repository / 'docker/robodojo.Dockerfile').read_text()
    dockerfile = dockerfile.replace('src/pi_rua/', 'runtime/pi_rua/').replace('docker/robodojo/', '')
    (destination / 'Dockerfile').write_text(dockerfile)
    (destination / '.dockerignore').write_text('**\n!Dockerfile\n!*.py\n!bundle.json\n!LICENSE\n!runtime/\n!runtime/**\n')
    shutil.copy2(repository / 'LICENSE', destination / 'LICENSE')
    source = repository / 'src/pi_rua'
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Source symlinks are not distributable: {path}')
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        if path.suffix not in {'.py', '.toml', '.json', '.md', '.urdf', '.typed'} and path.name != 'UPSTREAM_LICENSE':
            continue
        target = destination / 'runtime/pi_rua' / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    manifest = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(destination.rglob('*')) if p.is_file()}
    (destination / 'bundle.json').write_text(json.dumps({'schema_version': 1, 'sha256': manifest}, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New directory; existing destinations are refused')
    args = parser.parse_args()
    files = export(args.destination, Path(__file__).resolve().parents[2])
    print(f'Exported {len(files)} files to {args.destination}; build with docker build -t robodojo:local {args.destination}')
