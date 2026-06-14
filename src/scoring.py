from __future__ import annotations

from dataclasses import dataclass
from typing import Any


UNIFIED_OBSERVER_METRIC = "unified_score"


@dataclass(frozen=True)
class UnifiedCriterion:
    name: str
    display_name: str
    observer_metric: str
    b: int
    alpha: float
    paper_beta: float


PAPER_CRITERIA: dict[str, UnifiedCriterion] = {
    "man": UnifiedCriterion(
        name="man",
        display_name="MAN",
        observer_metric=UNIFIED_OBSERVER_METRIC,
        b=1,
        alpha=0.0,
        paper_beta=1.0,
    ),
    "msan": UnifiedCriterion(
        name="msan",
        display_name="MSAN",
        observer_metric=UNIFIED_OBSERVER_METRIC,
        b=1,
        alpha=0.0,
        paper_beta=2.0,
    ),
}

UNIFIED_METHOD_ALIASES = {
    "unified": UNIFIED_OBSERVER_METRIC,
    UNIFIED_OBSERVER_METRIC: UNIFIED_OBSERVER_METRIC,
}

PUBLIC_PRUNING_METHODS = (
    "man",
    "msan",
    "unified",
    UNIFIED_OBSERVER_METRIC,
)


def normalize_prune_method(method: str) -> str:
    return str(method).strip().lower().replace("-", "_")


def observer_metric_for_method(method: str) -> str:
    normalized = normalize_prune_method(method)
    if normalized in PAPER_CRITERIA:
        return PAPER_CRITERIA[normalized].observer_metric
    return UNIFIED_METHOD_ALIASES.get(normalized, method)


def saliency_key_for_method(method: str) -> str:
    observer_metric = observer_metric_for_method(method)
    if observer_metric == UNIFIED_OBSERVER_METRIC:
        return observer_metric
    if observer_metric == "frequency":
        return "expert_frequency"
    return observer_metric


def _format_metric_hparam(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return format(float(value), "g")


def is_unified_method(method: str) -> bool:
    normalized = normalize_prune_method(method)
    return normalized in PAPER_CRITERIA or normalized in UNIFIED_METHOD_ALIASES


def paper_criterion_for_method(method: str) -> UnifiedCriterion | None:
    return PAPER_CRITERIA.get(normalize_prune_method(method))


def apply_paper_criterion_defaults(args: Any) -> None:
    criterion = paper_criterion_for_method(args.prune_method)
    if criterion is None:
        return
    args.unified_b = criterion.b
    args.unified_alpha = criterion.alpha
    args.unified_beta = criterion.paper_beta
    args.unified_router_weight_source = "fixed"


def paper_score_hparams(args: Any) -> dict[str, Any]:
    criterion = paper_criterion_for_method(args.prune_method)
    if criterion is not None:
        return {
            "criterion": criterion.display_name,
            "S": {
                "b": criterion.b,
                "alpha": criterion.alpha,
                "beta": criterion.paper_beta,
            },
            "gate_weights": "none",
        }
    return {
        "criterion": normalize_prune_method(args.prune_method),
        "S": {
            "b": int(args.unified_b),
            "alpha": float(args.unified_alpha),
            "beta": float(args.unified_beta),
        },
        "gate_weights": args.unified_router_weight_source,
    }


def prune_method_slug(args: Any) -> str:
    method = normalize_prune_method(args.prune_method)
    criterion = paper_criterion_for_method(method)
    if criterion is not None:
        return criterion.name
    observer_metric = observer_metric_for_method(method)
    if observer_metric != UNIFIED_OBSERVER_METRIC:
        return method

    parts = ["unified"]
    parts.extend(
        [
            f"b{int(args.unified_b)}",
            f"a{_format_metric_hparam(args.unified_alpha)}",
            f"be{_format_metric_hparam(args.unified_beta)}",
            "gfixed",
        ]
    )
    return "-".join(parts)
