"""Separate exact micro/core counts from censored landscape diagnostics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LandscapeResult:
    micro_families: int | None
    core_families: int | None
    complete: bool
    censor_reason: str | None
    context_status: str

    @classmethod
    def from_counts(cls, micro_families: int | None,
                    core_families: int | None, *, complete: bool,
                    censor_reason: str | None,
                    context_status: str) -> "LandscapeResult":
        if context_status not in {"known", "unknown", "partial_unknown"}:
            raise ValueError("landscape context status must be explicit")
        if type(complete) is not bool:
            raise ValueError("landscape completeness must be a boolean")
        if complete:
            if (type(micro_families) is not int
                    or type(core_families) is not int
                    or micro_families < 0 or core_families < 0
                    or core_families > micro_families
                    or censor_reason is not None):
                raise ValueError("complete landscape requires exact micro/core counts")
        elif (micro_families is not None or core_families is not None
              or not isinstance(censor_reason, str) or not censor_reason):
            raise ValueError("censored landscape cannot publish exact counts")
        return cls(micro_families, core_families, complete,
                   censor_reason, context_status)
