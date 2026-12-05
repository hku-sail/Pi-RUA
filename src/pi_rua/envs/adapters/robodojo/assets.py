"""Keep generated robot configuration separate from shared downloaded assets."""
import shutil
from pathlib import Path

AUDITED_ASSETS = {
    # The pinned Hub snapshot uses CRLF; the original audit used LF. Replacing
    # only CRLF with LF yields byte-identical URDFs, including all joint limits.
    "X5A.urdf": (
        "a31a0d3a957196ea42d216036db2fffdf7678f4f36f65f90a0b69c58daa8d7d0",
        "7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423",
    ),
    "meshes/link7.STL": ("ec3d40b39cccde0075ca3d16603f14f180fce41a46b446473d384def7a1b0be0",),
    "meshes/link8.STL": ("29f7a8379cad81797e82e4ba099455cc275ac6ac5bb9e264ce46719fd7d2bb60",),
}


def asset_overlay(source: Path, destination: Path) -> Path:
    templates = list((source / 'Robots').rglob('*_tmp.yml'))
    if not templates:
        raise ValueError(f'Missing RoboDojo robot configuration templates: {source}')
    generated = {p.with_name(p.name.replace('_tmp.yml', '.yml')) for p in templates}
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for item in source.iterdir():
        if item.name != 'Robots':
            (destination / item.name).symlink_to(item, target_is_directory=item.is_dir())
    # Only robot directories need writable overlays. Geometry and templates stay
    # linked; generated YAML must never overwrite another runtime's shared files.
    (destination / 'Robots').mkdir()
    for item in (source / 'Robots').rglob('*'):
        target = destination / item.relative_to(source)
        if item.is_dir():
            target.mkdir(exist_ok=True)
        elif item not in generated:
            target.symlink_to(item)
    return destination


def verify_robot_configs(assets: Path) -> None:
    for robot in ('x5', 'franka'):
        config = assets / 'Robots' / robot / 'curobo.yml'
        if not config.is_file() or '$ASSETS_PATH' in config.read_text() or '${ASSETS_PATH}' in config.read_text():
            raise ValueError(f'RoboDojo robot configuration is not initialized: {config}')
