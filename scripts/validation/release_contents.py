"""Compare release archives with the public files in the source checkout.

Run after `python -m build`, which builds the wheel from the sdist by default.
This check uses only the Python standard library and never extracts archives.
"""
from __future__ import annotations

import argparse
import os
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

PUBLIC_DIRECTORIES = ('src/pi_rua', 'docs/packaging', 'docs/concepts')
PUBLIC_FILES: tuple[str, ...] = ()
EXCLUDED_INTEGRATIONS = {'robodojo_internal', 'efe', 'franka_robotiq',
                         'franka_sharpa', '_franka', 'dexterous_hand', 'dexterous_hand.py'}
ROOT_FILES = ('README.md', 'LICENSE', 'MANIFEST.in', 'pyproject.toml')
SOURCE_SUFFIXES = {'.py', '.md', '.toml', '.json', '.sh', '.txt', '.png', '.pdf',
                   '.html', '.css', '.js', '.mjs', '.ts', '.urdf', '.npz', '.npy', '.typed', '.yml'}
_IO_WORKERS = 32


def _parallel_walk_files(roots: list[Path]) -> list[Path]:
    """Walk directory trees concurrently via os.scandir (much faster on network filesystems)."""
    pending = [d for d in roots if d.is_dir()]
    if not pending:
        return []
    found: list[Path] = []

    def _scan_dir(directory: Path) -> tuple[list[Path], list[Path]]:
        sub_dirs: list[Path] = []
        sub_files: list[Path] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name == '__pycache__':
                    continue
                if entry.is_dir(follow_symlinks=False):
                    sub_dirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    sub_files.append(Path(entry.path))
        return sub_dirs, sub_files

    with ThreadPoolExecutor(max_workers=_IO_WORKERS) as pool:
        while pending:
            batch = pending
            pending = []
            for sub_dirs, sub_files in pool.map(_scan_dir, batch):
                pending.extend(sub_dirs)
                found.extend(sub_files)
    return found


def public_files(root: Path, *, include_exp_runner: bool = False) -> dict[str, bytes]:
    candidates: dict[str, Path] = {}
    for name in ROOT_FILES:
        fp = root / name
        if fp.is_file():
            candidates[name] = fp
    for rel_file in PUBLIC_FILES:
        fp = root / rel_file
        if fp.is_file():
            candidates[rel_file] = fp
    dirs = PUBLIC_DIRECTORIES + (('src/exp_runner',) if include_exp_runner else ())
    walked = _parallel_walk_files([root / directory for directory in dirs])
    for path in walked:
        if '__pycache__' in path.parts:
            continue
        if path.suffix in SOURCE_SUFFIXES or path.name in {'UPSTREAM_LICENSE', 'LICENSE', 'NOTICE'}:
            candidates[path.relative_to(root).as_posix()] = path

    ordered_keys = sorted(candidates)
    if len(ordered_keys) <= 8:
        return {key: candidates[key].read_bytes() for key in ordered_keys}
    with ThreadPoolExecutor(max_workers=_IO_WORKERS) as pool:
        contents = list(pool.map(lambda key: candidates[key].read_bytes(), ordered_keys))
    return dict(zip(ordered_keys, contents, strict=True))


def read_sdist(path: Path) -> dict[str, bytes]:
    files = {}
    with tarfile.open(path, 'r:*') as archive:
        roots = {PurePosixPath(member.name).parts[0] for member in archive.getmembers()}
        if len(roots) != 1:
            raise ValueError('sdist must contain one distribution root')
        for member in archive.getmembers():
            if member.isdir():
                continue
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 2 or '..' in parts or parts[0] == '/':
                raise ValueError(f'Unsupported sdist member: {member.name}')
            name = '/'.join(parts[1:])
            if name in files:
                raise ValueError(f'Duplicate sdist member: {name}')
            with archive.extractfile(member) as stream:
                files[name] = stream.read()
    return files


def read_wheel(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate wheel members')
        return {name: archive.read(name) for name in names}


def compare(label: str, expected: dict[str, bytes], actual: dict[str, bytes]) -> list[str]:
    errors = []
    for name, content in expected.items():
        if name not in actual:
            errors.append(f'{label}: missing {name}')
        elif actual[name] != content:
            errors.append(f'{label}: content differs for {name}')
    # Reject stale source files retained by a reused build directory or file manifest.
    public_prefixes = tuple(f'{d}/' for d in PUBLIC_DIRECTORIES) + ('scripts/', 'pi_rua/', 'exp_runner/')
    for name in actual:
        if EXCLUDED_INTEGRATIONS.intersection(PurePosixPath(name).parts):
            errors.append(f'{label}: excluded integration content {name}')
        if any(name.startswith(p) for p in public_prefixes) and name not in expected:
            errors.append(f'{label}: unexpected public file {name}')
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--sdist', type=Path, required=True)
    parser.add_argument('--wheel', type=Path, required=True)
    args = parser.parse_args()
    try:
        source_root = args.source_root.resolve()
        include_exp_runner = (source_root / 'src' / 'exp_runner').is_dir()
        expected = public_files(source_root, include_exp_runner=include_exp_runner)
        package = {
            name.removeprefix('src/'): content
            for name, content in expected.items()
            if name.startswith('src/pi_rua/') or (include_exp_runner and name.startswith('src/exp_runner/'))
        }
        errors = compare('sdist', expected, read_sdist(args.sdist))
        errors.extend(compare('wheel', package, read_wheel(args.wheel)))
        if errors:
            parser.exit(1, '\n'.join(errors) + '\n')
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f'{error}\n')
    print(f'Release contents valid: {len(expected)} source files; {len(package)} package files.')


if __name__ == '__main__':
    main()
