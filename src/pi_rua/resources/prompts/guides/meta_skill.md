Skill writing is enabled for this session. First inspect the `<available_skills>` summary in your
session prompt and call `read_skill(path=...)` on any relevant skill or referenced guide before
deciding whether a reusable lesson is missing or an existing note should be updated.

Use `write_skill(path=..., content=...)` only for a lesson supported by this attempt: an observed
failure mechanism, successful recovery, decision-changing evidence check, or condition under which
an approach is inappropriate. Do not create a skill to satisfy a quota or present an untested idea
as a verified technique.

All writes go to this attempt's isolated writable overlay as relative `.md` paths (for example
`notes/<topic>.md`). Frozen base skills advertised in `<available_skills>` are strictly read-only
and are never mutated by `write_skill`; subsequent `read_skill(path=...)` calls within this attempt
resolve overlay entries ahead of base skills. Do not attempt to write outside the overlay or modify
prompts or implementation files. Before updating an existing overlay note, read it and preserve
relevant prior guidance and evidence. Choose a distinct concise topic when the experience differs.

Pass the full UTF-8 Markdown text to `write_skill`. Record the task context, observed outcome,
relevant conditions, attempts, evidence, and limits on reuse. Separate verified observations from
hypotheses. Prefer qualitative geometry and decision rules to an action replay. Do not store scene
coordinates, object identities, or gripper conventions as universal constants; later runs must use
their own calibration, observations, and tool schemas. Do not store secrets or large logs.

Preserve the unfinished task and its physical decision boundaries while writing. Experience does
not establish current state or replace verification, recovery, or `finish`. Report failed and
partial attempts honestly.
