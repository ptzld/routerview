from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

from .core import Model, ModelStore
from .paths import default_data_dir

__all__ = [
    "get_agent_model",
    "get_coding_model",
    "get_efficient_model",
    "get_elo_model",
    "get_intelligent_model",
]


def _load_models(*, use_api_key: bool = True) -> list[Model]:
    return ModelStore(default_data_dir(), use_api_key=use_api_key).load().snapshot.models


def _best_model_id(models: Iterable[Model], attribute: str) -> str:
    candidates = [
        (value, model.router_id)
        for model in models
        if (value := getattr(model, attribute)) is not None and value.is_finite()
    ]
    if not candidates:
        raise LookupError(f"No model has a {attribute.replace('_', ' ')}")
    return max(candidates, key=lambda candidate: candidate[0])[1]


def _nonnegative_ratio(value: float, label: str) -> Decimal:
    try:
        ratio = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a non-negative finite float") from exc
    if not ratio.is_finite() or ratio < 0:
        raise ValueError(f"{label} must be a non-negative finite float")
    return ratio


def get_efficient_model(
    cost_in_out_ratio: float = 1 / 3,
    cost_intelligence_ratio: float = 1 / 10,
    *,
    use_api_key: bool = True,
) -> str:
    """Return the OpenRouter ID of the model with the highest cost efficiency."""
    input_weight = _nonnegative_ratio(cost_in_out_ratio, "Input/output cost ratio")
    cost_weight = _nonnegative_ratio(cost_intelligence_ratio, "Cost/intelligence ratio")
    unit_weight = Decimal(1)
    candidates = [
        (score, model.router_id)
        for model in _load_models(use_api_key=use_api_key)
        if (
            score := model.cost_efficiency(
                input_weight,
                unit_weight,
                unit_weight,
                cost_weight,
            )
        )
        is not None
    ]
    if not candidates:
        raise LookupError("No model has the pricing and intelligence data required for efficiency")
    return max(candidates, key=lambda candidate: candidate[0])[1]


def get_intelligent_model(*, use_api_key: bool = True) -> str:
    """Return the OpenRouter ID of the model with the highest intelligence score."""
    return _best_model_id(_load_models(use_api_key=use_api_key), "intelligence_score")


def get_agent_model(*, use_api_key: bool = True) -> str:
    """Return the OpenRouter ID of the model with the highest agentic score."""
    return _best_model_id(_load_models(use_api_key=use_api_key), "agentic_score")


def get_coding_model(*, use_api_key: bool = True) -> str:
    """Return the OpenRouter ID of the model with the highest coding score."""
    return _best_model_id(_load_models(use_api_key=use_api_key), "coding_score")


def get_elo_model(*, use_api_key: bool = True) -> str:
    """Return the OpenRouter ID of the model with the highest Design Arena Elo."""
    return _best_model_id(_load_models(use_api_key=use_api_key), "design_code_elo")
