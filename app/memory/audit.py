from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Literal

from app.memory.schema import MemoryEntry
from app.memory.store import MemoryStore


@dataclass
class AuditIssue:
    check: Literal["duplicate", "conflict", "low_confidence", "stale", "quarantine"]
    memory_ids: list[str]
    description: str
    severity: Literal["high", "medium", "low"]


@dataclass
class AuditReport:
    user_id: str
    project_id: str | None
    checks_run: list[str]
    issues: list[AuditIssue] = field(default_factory=list)

    def by_check(self, check: str) -> list[AuditIssue]:
        return [issue for issue in self.issues if issue.check == check]

    def summary(self) -> dict[str, int]:
        all_checks = ["duplicate", "conflict", "low_confidence", "stale", "quarantine"]
        counts: dict[str, int] = {c: 0 for c in all_checks}
        for issue in self.issues:
            counts[issue.check] += 1
        return counts


def _tokenize(text: str) -> set[str]:
    tokens = re.split(r'\W+', text.lower())
    return {t for t in tokens if len(t) >= 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _check_duplicates(entries: list[MemoryEntry]) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    token_cache: dict[str, set[str]] = {e.id: _tokenize(e.content) for e in entries}
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            ei, ej = entries[i], entries[j]
            sim = _jaccard(token_cache[ei.id], token_cache[ej.id])
            if sim > 0.70:
                issues.append(AuditIssue(
                    check="duplicate",
                    memory_ids=[ei.id, ej.id],
                    description=f"Jaccard similarity={sim:.2f} exceeds 0.70",
                    severity="medium",
                ))
    return issues


NEGATION_WORDS = {"not", "never", "avoid", "don't", "不", "不要"}


def _has_negation(content: str) -> bool:
    lower = content.lower()
    for word in NEGATION_WORDS:
        if word in lower:
            return True
    return False


def _check_conflicts(entries: list[MemoryEntry]) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    by_kind: dict[str, list[MemoryEntry]] = {}
    for e in entries:
        by_kind.setdefault(e.kind, []).append(e)

    for kind_entries in by_kind.values():
        token_cache = {e.id: _tokenize(e.content) for e in kind_entries}
        for i in range(len(kind_entries)):
            for j in range(i + 1, len(kind_entries)):
                ei, ej = kind_entries[i], kind_entries[j]
                overlap = _jaccard(token_cache[ei.id], token_cache[ej.id])
                if overlap <= 0.40:
                    continue
                neg_i = _has_negation(ei.content)
                neg_j = _has_negation(ej.content)
                negation_conflict = neg_i != neg_j
                confidence_conflict = abs(ei.confidence - ej.confidence) > 0.4
                if negation_conflict or confidence_conflict:
                    reason_parts: list[str] = []
                    if negation_conflict:
                        reason_parts.append("negation asymmetry")
                    if confidence_conflict:
                        reason_parts.append(
                            f"confidence diff={abs(ei.confidence - ej.confidence):.2f}"
                        )
                    issues.append(AuditIssue(
                        check="conflict",
                        memory_ids=[ei.id, ej.id],
                        description=f"overlap={overlap:.2f}, {', '.join(reason_parts)}",
                        severity="high",
                    ))
    return issues


def _check_low_confidence(
    entries: list[MemoryEntry], threshold: float = 0.5
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for entry in entries:
        if entry.status == "active" and entry.confidence < threshold:
            issues.append(AuditIssue(
                check="low_confidence",
                memory_ids=[entry.id],
                description=f"confidence={entry.confidence:.2f}",
                severity="low",
            ))
    return issues


def _check_stale(entries: list[MemoryEntry], days: int = 90) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    for entry in entries:
        if entry.last_accessed_at is not None or entry.access_count != 0:
            continue
        created = entry.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if created < cutoff:
            age_days = (now - created).days
            issues.append(AuditIssue(
                check="stale",
                memory_ids=[entry.id],
                description=f"never accessed, age={age_days} days",
                severity="medium",
            ))
    return issues


def _check_quarantine(
    entries: list[MemoryEntry], threshold: float = 0.3
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for entry in entries:
        if entry.status == "active" and entry.confidence < threshold:
            issues.append(AuditIssue(
                check="quarantine",
                memory_ids=[entry.id],
                description=f"confidence={entry.confidence:.2f} below quarantine threshold {threshold}",
                severity="high",
            ))
    return issues


class MemoryAuditor:
    VALID_CHECKS: frozenset[str] = frozenset(
        {"duplicate", "conflict", "low_confidence", "stale", "quarantine"}
    )

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def audit(
        self,
        user_id: str,
        project_id: str | None = None,
        checks: list[str] | None = None,
        low_confidence_threshold: float = 0.5,
        stale_days: int = 90,
        quarantine_threshold: float = 0.3,
    ) -> AuditReport:
        if checks is None:
            checks = list(self.VALID_CHECKS)
        for check in checks:
            if check not in self.VALID_CHECKS:
                raise ValueError(
                    f"Unknown check type: {check!r}. Valid checks: {self.VALID_CHECKS}"
                )

        entries = self._fetch_all_active(user_id, project_id)
        all_issues: list[AuditIssue] = []

        if "duplicate" in checks:
            all_issues.extend(_check_duplicates(entries))
        if "conflict" in checks:
            active = [e for e in entries if e.status == "active"]
            all_issues.extend(_check_conflicts(active))
        if "low_confidence" in checks:
            all_issues.extend(_check_low_confidence(entries, low_confidence_threshold))
        if "stale" in checks:
            active = [e for e in entries if e.status == "active"]
            all_issues.extend(_check_stale(active, stale_days))
        if "quarantine" in checks:
            all_issues.extend(_check_quarantine(entries, quarantine_threshold))

        return AuditReport(
            user_id=user_id,
            project_id=project_id,
            checks_run=list(checks),
            issues=all_issues,
        )

    def _fetch_all_active(
        self, user_id: str, project_id: str | None
    ) -> list[MemoryEntry]:
        return self._store.list_all(user_id, project_id=project_id, top_k=10000)
