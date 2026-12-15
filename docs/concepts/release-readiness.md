# Release Readiness

Use this checklist before presenting a release as independently reproducible. Documentation builds and CPU tests check structure and configuration; they do not establish hardware compatibility, task success, or model availability.

## First Public Trial

- [ ] Start from a clean checkout on a separate Linux/NVIDIA host, initialize the public runtime template, and follow Installation and First Evaluation without private setup instructions.
- [ ] Record OS, GPU/VRAM, driver, Python, simulator, model identifier, run date, disk use, and first-install time. Publish measured prerequisites with their scope rather than universal resource estimates.
- [ ] Have someone unfamiliar with the project complete the guide and locate the result. Record and fix every undocumented prerequisite.
- [ ] Review tracked host configuration and model profiles before distribution. `configs/runtime.example.yaml` is the tracked portable template, while `configs/runtime.local.yaml` is gitignored for host-specific overrides; confirm no host-specific paths or credentials are tracked in public configs.
- [ ] Supply a licensed, sanitized sample trajectory bundle with a checksum and replay instructions, so users can inspect a real trace without a GPU or provider account. Screenshots alone are not a replay bundle.

## Reproducible Evaluation Release

- [ ] Publish baseline recipes and provenance using [Reproducibility](../guides/reproducibility.md).
- [ ] Record planned, valid, invalid, unresolved, and successful counts; check paired seed/init/repeat coverage before comparing models.
- [ ] Disclose retry policy, exclusions, model revision availability, and statistical methodology. Keep smoke-test results separate from benchmark scores.
- [ ] Validate each advertised benchmark on the stated hardware/runtime combination. Mark unvalidated integrations explicitly in the support matrix.
- [ ] Check asset licenses and redistribution permissions separately from the repository's MIT license.

## Maintainable Releases

- [ ] Keep PR CPU gates for doc integrity, the canonical onboarding recipe, generated references, and strict site builds.
- [ ] Provision a dedicated GPU validation runner with explicit resource and provider budgets before adding scheduled native smoke tests. No scheduled GPU or paid-model validation is currently established by the docs workflow.
- [ ] Verify a clean install and one native smoke task before each release, recording commands and results as release evidence.
- [ ] Document changed defaults, renamed fields, removed commands, and migration instructions in the changelog. Validate old examples against the release they claim to support.
- [ ] Verify that release documentation and package versions agree. The docs workflow publishes `dev` from the main branch and updates `stable` for non-prerelease version tags; use the documentation for the installed release when reporting a bug.
- [ ] Confirm contribution templates, issue triage ownership, and a usable private security-reporting channel before promising maintenance or response times.

These items are acceptance criteria, not claims that the checks have already been completed. Record evidence in a release issue or PR; leave unavailable checks explicitly pending.
