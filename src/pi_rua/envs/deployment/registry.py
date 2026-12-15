"""Single-source registry auto-discovering all integration environment recipes and short aliases."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from .config import Recipe
from .runtime import cache_root, list_runtimes, runtime_root


@dataclass(frozen=True)
class EnvRecipeSpec:
    """Authoritative descriptor linking a short environment alias to its TOML recipe & integration."""

    alias: str
    recipe_name: str
    integration: str
    runtime_profile: str | None
    package: str
    resource: str
    recipe: Recipe
    aliases: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias": self.alias,
            "recipe_name": self.recipe_name,
            "integration": self.integration,
            "runtime_profile": self.runtime_profile,
            "package": self.package,
            "resource": self.resource,
            "recipe_digest": self.recipe.digest,
            "recipe_digest_short": self.recipe.digest[:16],
            "aliases": list(self.aliases),
        }


def _iter_integration_recipe_resources() -> list[tuple[str, str, str]]:
    """Discover ``(integration_name, package, resource_relpath)`` for all integration recipes."""
    found: list[tuple[str, str, str]] = []
    integrations_pkg = "pi_rua.envs.adapters"
    root_traversable = resources.files(integrations_pkg)
    entries = sorted(root_traversable.iterdir(), key=lambda p: p.name)
    for child in entries:
        if not child.is_dir() or child.name.startswith(("_", ".")):
            continue
        integration = child.name
        package = f"{integrations_pkg}.{integration}"

        recipes_dir = child.joinpath("recipes")
        if recipes_dir.is_dir():
            for toml_file in sorted(recipes_dir.iterdir(), key=lambda p: p.name):
                if toml_file.is_file() and toml_file.name.endswith(".toml"):
                    found.append((integration, package, f"recipes/{toml_file.name}"))

        dep_toml = child.joinpath("deployment.toml")
        if dep_toml.is_file():
            found.append((integration, package, "deployment.toml"))

    return found


def discover_recipes() -> dict[str, EnvRecipeSpec]:
    """Return canonical ``alias -> EnvRecipeSpec`` mapping auto-discovered from ``integrations/``."""
    specs: dict[str, EnvRecipeSpec] = {}
    for integration, package, resource in _iter_integration_recipe_resources():
        raw = resources.files(package).joinpath(resource).read_bytes()
        parsed = tomllib.loads(raw.decode("utf-8"))
        # Skip shared base fragments (e.g. robouse/recipes/base.toml) that do not define a named recipe.
        if "name" not in parsed:
            continue
        recipe = Recipe.load(package, resource)
        settings = recipe.settings
        profile = settings.get("profile")
        if profile is not None:
            profile = str(profile)

        canonical_alias = str(
            settings.get("alias")
            or profile
            or recipe.name.replace("-", "_")
        )
        alias_candidates = [
            canonical_alias,
            recipe.name,
            recipe.name.replace("-", "_"),
            f"{integration}:{profile}" if profile else integration,
        ]
        if resource.startswith("recipes/"):
            stem = Path(resource).stem
            explicit_alias = settings.get("alias")
            if not explicit_alias or str(explicit_alias) == stem:
                alias_candidates.append(stem)
        aliases = tuple(dict.fromkeys(a for a in alias_candidates if a))

        spec = EnvRecipeSpec(
            alias=canonical_alias,
            recipe_name=recipe.name,
            integration=integration,
            runtime_profile=profile,
            package=package,
            resource=resource,
            recipe=recipe,
            aliases=aliases,
        )
        if canonical_alias in specs:
            raise ValueError(
                f"Duplicate environment recipe alias {canonical_alias!r} between "
                f"{specs[canonical_alias].package}:{specs[canonical_alias].resource} and {package}:{resource}"
            )
        specs[canonical_alias] = spec
    return specs


def list_env_specs() -> list[EnvRecipeSpec]:
    """Return all discovered environment recipes sorted by canonical alias."""
    discovered = discover_recipes()
    return [discovered[k] for k in sorted(discovered)]


def resolve_env_spec(name: str) -> EnvRecipeSpec:
    """Resolve a short alias, full recipe name, or ``integration:profile`` to its ``EnvRecipeSpec``."""
    key = str(name or "").strip()
    if not key:
        raise ValueError("Environment name must be a non-empty string")
    discovered = discover_recipes()
    if key in discovered:
        return discovered[key]
    matches = [spec for spec in discovered.values() if key in spec.aliases]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(sorted(m.alias for m in matches))
        raise ValueError(f"Ambiguous environment name {key!r}; matches: {names}")
    avail = ", ".join(sorted(discovered))
    raise KeyError(f"Unknown environment {key!r}; available environments: {avail}")


def discover_service_recipe_digests() -> set[str]:
    """Return recipe digests for non-env services (perception) sharing the same cache_dir."""
    digests: set[str] = set()
    for pkg in ("pi_rua.envs.services.perception",):
        try:
            recipes_dir = resources.files(pkg).joinpath("recipes")
            if not recipes_dir.is_dir():
                continue
            for toml_file in sorted(recipes_dir.iterdir(), key=lambda p: p.name):
                if toml_file.is_file() and toml_file.name.endswith(".toml"):
                    parsed = tomllib.loads(toml_file.read_bytes().decode("utf-8"))
                    if "name" in parsed:
                        digests.add(Recipe.load(pkg, f"recipes/{toml_file.name}").digest)
        except Exception:
            continue
    return digests


def list_env_statuses(cache_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return installed/ready status for every discovered recipe under ``cache_dir``."""
    from types import SimpleNamespace

    from pi_rua.core.version import __version__

    args = SimpleNamespace(cache_dir=Path(cache_dir) if cache_dir is not None else None)
    croot = cache_root(args)
    installed_by_root = {Path(item["root"]).resolve(): item for item in list_runtimes(croot)}

    rows: list[dict[str, Any]] = []
    for spec in list_env_specs():
        target_root = runtime_root(args, spec.recipe).resolve()
        rt_entry = installed_by_root.get(target_root)
        schema_v = rt_entry.get("schema_version") if rt_entry else None
        version_ok = (schema_v == 2) or (
            schema_v == 1 and rt_entry is not None and rt_entry.get("package_version") == __version__
        )
        installed = bool(
            rt_entry
            and rt_entry.get("python_exists")
            and rt_entry.get("recipe_digest") == spec.recipe.digest
            and version_ok
        )
        rows.append(
            {
                **spec.to_dict(),
                "installed": installed,
                "runtime_root": str(target_root),
                "python": rt_entry.get("python") if rt_entry else None,
                "schema_version": schema_v,
                "base_venv_only": rt_entry.get("base_venv_only") if rt_entry else None,
                "validation_ok": bool(rt_entry.get("validation_exists")) if rt_entry else False,
            }
        )
    return rows
