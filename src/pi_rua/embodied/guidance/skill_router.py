"""Thread-safe, one-shot declarative event-driven skill routing.

Maps structured execution feedback (kinematic stall causes and repeated empty
grasps) to at-most-once ``suggested_skill`` pointers gated on the active
session's skill catalog and suppressed once the agent reads a skill.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pi_rua.embodied.manipulation.working_state.extractors import extract_arm_cause_hints

PredicateOutcome = Literal["match", "reset", "ignore"]
RulePredicate = Callable[[Mapping[str, Any]], PredicateOutcome | bool | None]

_UNAVAILABLE_OPENING_STATUSES = frozenset({"unavailable", "unknown", "not_requested"})
_GRASP_IGNORED_STOP_REASONS = frozenset({"planning_rejected", "opening_unavailable"})


def _canonicalize_skill_name(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip().replace("\\", "/").lstrip("/")
    if not text:
        return None
    head = text.split("/", 1)[0].strip()
    return head or None


def extract_skill_name_from_read_output(output: Any) -> str | None:
    """Extract canonical skill name from a successful ``read_skill`` ToolOutput."""
    if output is None or not getattr(output, "success", False) or getattr(output, "error", None):
        return None
    extra = getattr(output, "extra", None)
    if not isinstance(extra, Mapping):
        return None
    raw_path = extra.get("path")
    if not isinstance(raw_path, str):
        return None
    return _canonicalize_skill_name(raw_path)


def _extract_cause_hints(feedback: Mapping[str, Any]) -> set[str]:
    """Collect all ``cause_hint`` strings across single-arm and multi-arm move feedback."""
    return {
        hint
        for hints in extract_arm_cause_hints(feedback).values()
        for hint in hints
    }


def _eval_empty_grasp(feedback: Mapping[str, Any]) -> PredicateOutcome:
    """Evaluate Rule 4: executed grasp where all targeted arms ended ``opening_status == 'reached'``."""
    if bool(feedback.get("no_execution")):
        return "ignore"
    steps_executed = feedback.get("steps_executed")
    if isinstance(steps_executed, int) and not isinstance(steps_executed, bool) and steps_executed <= 0:
        return "ignore"
    if feedback.get("stop_reason") in _GRASP_IGNORED_STOP_REASONS:
        return "ignore"

    statuses: list[str] = []
    if "arms" in feedback:
        arms = feedback.get("arms")
        if not isinstance(arms, Mapping) or not arms:
            return "ignore"
        for arm_data in arms.values():
            if not isinstance(arm_data, Mapping):
                return "ignore"
            raw_status = arm_data.get("opening_status")
            if not isinstance(raw_status, str) or not raw_status.strip():
                return "ignore"
            status = raw_status.strip()
            if status in _UNAVAILABLE_OPENING_STATUSES:
                return "ignore"
            statuses.append(status)
    else:
        raw_status = feedback.get("opening_status")
        if not isinstance(raw_status, str) or not raw_status.strip():
            return "ignore"
        status = raw_status.strip()
        if status in _UNAVAILABLE_OPENING_STATUSES:
            return "ignore"
        statuses.append(status)

    if not statuses:
        return "ignore"
    if all(status == "reached" for status in statuses):
        return "match"
    return "reset"


@dataclass(frozen=True)
class SkillRule:
    """Declarative rule mapping a tool feedback condition to a target skill."""

    tool_name: str
    skill: str
    min_streak: int = 1
    predicate_name: str = ""
    predicate: RulePredicate | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("SkillRule.tool_name must be a non-empty string")
        if not isinstance(self.skill, str) or not self.skill.strip():
            raise ValueError("SkillRule.skill must be a non-empty string")
        if isinstance(self.min_streak, bool) or not isinstance(self.min_streak, int) or self.min_streak < 1:
            raise ValueError("SkillRule.min_streak must be an integer >= 1")


def _validate_rule_predicate(rule: SkillRule) -> None:
    if rule.predicate is not None:
        return
    if rule.predicate_name == "grasp:all_arms_reached":
        return
    if rule.predicate_name.startswith("cause_hint:") and rule.predicate_name.split(":", 1)[1].strip():
        return
    raise ValueError(f"Unknown skill rule predicate: {rule.predicate_name!r}")


def _evaluate_rule(rule: SkillRule, feedback: Mapping[str, Any]) -> PredicateOutcome:
    if rule.predicate is not None:
        result = rule.predicate(feedback)
        if result is None:
            return "ignore"
        if isinstance(result, bool):
            return "match" if result else "reset"
        if result in ("match", "reset", "ignore"):
            return result
        raise ValueError(f"Invalid predicate outcome from custom rule {rule!r}: {result!r}")

    if rule.predicate_name.startswith("cause_hint:"):
        if bool(feedback.get("no_execution")) or feedback.get("stop_reason") == "planning_rejected":
            return "ignore"
        expected = rule.predicate_name.split(":", 1)[1].strip()
        return "match" if expected in _extract_cause_hints(feedback) else "reset"

    if rule.predicate_name == "grasp:all_arms_reached":
        return _eval_empty_grasp(feedback)

    raise ValueError(f"Unknown skill rule predicate: {rule.predicate_name!r}")


DEFAULT_SKILL_RULES: tuple[SkillRule, ...] = (
    SkillRule(
        tool_name="move",
        skill="motion-recovery",
        min_streak=1,
        predicate_name="cause_hint:joint_limit_pinned",
    ),
    SkillRule(
        tool_name="move",
        skill="motion-recovery",
        min_streak=1,
        predicate_name="cause_hint:external_collision_check_housing_overhang",
    ),
    SkillRule(
        tool_name="move",
        skill="contact-effect",
        min_streak=1,
        predicate_name="cause_hint:lateral_contact_check_stop_or_wrist_clearance",
    ),
    SkillRule(
        tool_name="grasp",
        skill="grasp-geometry",
        min_streak=2,
        predicate_name="grasp:all_arms_reached",
    ),
)


class SkillRouter:
    """Thread-safe, per-episode one-shot skill suggestion router."""

    def __init__(
        self,
        available_skills: Iterable[str],
        *,
        rules: Sequence[SkillRule] | None = None,
    ) -> None:
        self._available_skills: frozenset[str] = frozenset(
            name
            for raw in available_skills
            if (name := _canonicalize_skill_name(raw)) is not None
        )
        self._rules: tuple[SkillRule, ...] = tuple(
            DEFAULT_SKILL_RULES if rules is None else rules
        )
        for rule in self._rules:
            _validate_rule_predicate(rule)
        self._lock = threading.Lock()
        self._read_skills: set[str] = set()
        self._suggested_skills: set[str] = set()
        self._streaks: dict[str, int] = {}

    def mark_read(self, skill_name: str) -> None:
        canonical = _canonicalize_skill_name(skill_name)
        if canonical is None:
            return
        with self._lock:
            self._read_skills.add(canonical)

    def has_read(self, skill_name: str) -> bool:
        canonical = _canonicalize_skill_name(skill_name)
        if canonical is None:
            return False
        with self._lock:
            return canonical in self._read_skills

    def has_suggested(self, skill_name: str) -> bool:
        canonical = _canonicalize_skill_name(skill_name)
        if canonical is None:
            return False
        with self._lock:
            return canonical in self._suggested_skills

    def evaluate(self, tool_name: str, feedback: Mapping[str, Any] | None) -> str | None:
        if not isinstance(tool_name, str) or feedback is None or not isinstance(feedback, Mapping):
            return None
        with self._lock:
            suggestion: str | None = None
            for idx, rule in enumerate(self._rules):
                if rule.tool_name != tool_name:
                    continue
                rule_key = f"{idx}:{rule.tool_name}:{rule.skill}:{rule.predicate_name}"
                outcome = _evaluate_rule(rule, feedback)
                if outcome == "ignore":
                    continue
                if outcome == "reset":
                    self._streaks[rule_key] = 0
                    continue
                streak = self._streaks.get(rule_key, 0) + 1
                self._streaks[rule_key] = streak
                if suggestion is not None or streak < rule.min_streak:
                    continue
                canonical_skill = _canonicalize_skill_name(rule.skill)
                if (
                    canonical_skill is not None
                    and canonical_skill in self._available_skills
                    and canonical_skill not in self._read_skills
                    and canonical_skill not in self._suggested_skills
                ):
                    self._suggested_skills.add(canonical_skill)
                    suggestion = canonical_skill
            return suggestion


__all__ = [
    "DEFAULT_SKILL_RULES",
    "PredicateOutcome",
    "RulePredicate",
    "SkillRouter",
    "SkillRule",
    "extract_skill_name_from_read_output",
]
