"""Prometheus text format 0.0.4 parser — the read side of C2 §metrics.

Pure stdlib: qualifies for C5 LV1-a verification. The gateway's own export
path uses prometheus_client (phase-2 serving layer), but parsing engine
/metrics needs no dependency: C2's schema is 7 flat `nano_*` families.
"""

from __future__ import annotations

import re

# sample line:  name{label="v",...} value   (labels optional)
_SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)$"
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

Labels = tuple[tuple[str, str], ...]  # sorted (key, value) pairs, hashable


def _parse_value(raw: str) -> float:
    # Prometheus text format spells non-finite values NaN / +Inf / -Inf,
    # which float() already understands.
    return float(raw)


def parse_prometheus_text(text: str) -> dict[str, dict[Labels, float]]:
    """Parse into {metric_name: {sorted_labels: value}}.

    HELP/TYPE lines and blank lines are skipped; malformed sample lines are
    skipped rather than raised — a scrape must not crash the router.
    """
    out: dict[str, dict[Labels, float]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE_RE.match(line)
        if not m:
            continue
        name, raw_labels, raw_value = m.group(1), m.group(2), m.group(3)
        try:
            value = _parse_value(raw_value)
        except ValueError:
            continue
        labels: Labels = tuple(sorted(_LABEL_RE.findall(raw_labels or "")))
        out.setdefault(name, {})[labels] = value
    return out


def _label_dict(labels: Labels) -> dict[str, str]:
    return dict(labels)


def metric_value_for(
    snapshot: dict[str, dict[Labels, float]], metric: str, **match: str
) -> float | None:
    """First value of `metric` whose labels contain all key=value pairs."""
    for labels, value in snapshot.get(metric, {}).items():
        d = _label_dict(labels)
        if all(d.get(k) == v for k, v in match.items()):
            return value
    return None


def queue_depth_of(snapshot: dict[str, dict[Labels, float]], engine: str) -> float | None:
    return metric_value_for(snapshot, "nano_queue_depth", engine=engine)
