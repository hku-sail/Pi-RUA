"""Build planner, native runtime, and exp_runner wheels from the local workspace."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_IO_WORKERS = 32
_SKIP_DIRS = frozenset({'__pycache__', 'build', 'dist'})


def _write_staged_files(destination: Path, files: dict[str, bytes]) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    for rel, content in files.items():
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _stage_tree(src_root: Path, destination: Path) -> None:
    """Concurrently read a package directory tree and stage it onto local temp storage."""
    pending = [src_root]
    found: list[Path] = []

    def _scan_dir(directory: Path) -> tuple[list[Path], list[Path]]:
        sub_dirs: list[Path] = []
        sub_files: list[Path] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name in _SKIP_DIRS or entry.name.endswith('.egg-info'):
                        continue
                    sub_dirs.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    if entry.name.endswith(('.pyc', '.pyo')):
                        continue
                    sub_files.append(Path(entry.path))
        return sub_dirs, sub_files

    with ThreadPoolExecutor(max_workers=_IO_WORKERS) as pool:
        while pending:
            batch = pending
            pending = []
            for sub_dirs, sub_files in pool.map(_scan_dir, batch):
                pending.extend(sub_dirs)
                found.extend(sub_files)
        found.sort()
        contents = list(pool.map(lambda p: p.read_bytes(), found))

    files = {path.relative_to(src_root).as_posix(): data for path, data in zip(found, contents, strict=True)}
    _write_staged_files(destination, files)


def _build_wheel(source_dir: Path, out_dir: Path) -> tuple[str, list[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [sys.executable, '-m', 'build', '--wheel', '--no-isolation', '--outdir', str(out_dir), str(source_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise subprocess.CalledProcessError(res.returncode, res.args, output=res.stdout)
    return res.stdout, sorted(out_dir.glob('*.whl'))


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=ROOT / 'dist',
        help='Output directory for built wheel archives (default: <repo>/dist)',
    )
    args = parser.parse_args(argv)
    for rel_dir in ('scripts/release', 'scripts/validation'):
        dir_str = str(ROOT / rel_dir)
        if dir_str not in sys.path:
            sys.path.insert(0, dir_str)
    from release_contents import public_files
    from runtime_source import stage_runtime

    output = args.out_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Stage all builds on local temp storage so network filesystems (e.g. NFS/FUSE)
    # never suffer in-place setuptools build/ and *.egg-info write/delete churn.
    with tempfile.TemporaryDirectory(prefix='robot-gpt-build-') as temporary:
        tmp_root = Path(temporary)
        exp_runner_dir = ROOT / 'tools' / 'exp_runner'
        has_exp_runner = (exp_runner_dir / 'pyproject.toml').is_file()

        pi_rua_stage = tmp_root / 'pi-rua-source'
        runtime_stage = tmp_root / 'pi-rua-runtime-source'
        exp_runner_stage = tmp_root / 'exp-runner-source'

        # Read pi-rua source once (shared between pi-rua and pi-rua-runtime)
        # concurrently with staging robot-exp-runner.
        with ThreadPoolExecutor(max_workers=2) as stage_pool:
            pi_future = stage_pool.submit(public_files, ROOT, include_exp_runner=False)
            exp_future = (
                stage_pool.submit(_stage_tree, exp_runner_dir, exp_runner_stage)
                if has_exp_runner
                else None
            )
            shared_files = pi_future.result()
            _write_staged_files(pi_rua_stage, shared_files)
            stage_runtime(ROOT, runtime_stage, files=shared_files)
            if exp_future is not None:
                exp_future.result()

        jobs: list[tuple[Path, Path]] = [
            (pi_rua_stage, tmp_root / 'out_pi_rua'),
            (runtime_stage, tmp_root / 'out_pi_rua_runtime'),
        ]
        if has_exp_runner:
            jobs.append((exp_runner_stage, tmp_root / 'out_exp_runner'))

        with ThreadPoolExecutor(max_workers=len(jobs)) as build_pool:
            futures = [build_pool.submit(_build_wheel, src_dir, job_out) for src_dir, job_out in jobs]
            for fut in futures:
                try:
                    log_text, wheels = fut.result()
                except subprocess.CalledProcessError as exc:
                    if exc.output:
                        sys.stdout.write(exc.output)
                    raise
                if log_text:
                    sys.stdout.write(log_text)
                for whl in wheels:
                    shutil.move(str(whl), str(output / whl.name))


if __name__ == '__main__':
    main()
