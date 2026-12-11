from __future__ import annotations

import math
from collections.abc import Mapping


ENGINE_RULE_IDS = ("ER-003", "ER-004", "ER-027", "ER-028")


def _require_nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def _require_unit_interval(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1].")


def disposable_income(
    employed: bool,
    wage_rate: float,
    labor_capacity: float,
    non_labor_income: float,
) -> float:
    _require_nonnegative("wage_rate", wage_rate)
    _require_nonnegative("labor_capacity", labor_capacity)
    _require_nonnegative("non_labor_income", non_labor_income)
    return (float(employed) * wage_rate * labor_capacity) + non_labor_income


def update_permanent_income(
    current_income: float,
    previous_permanent_income: float,
    adjustment_weight: float,
) -> float:
    _require_nonnegative("current_income", current_income)
    _require_nonnegative("previous_permanent_income", previous_permanent_income)
    _require_unit_interval("adjustment_weight", adjustment_weight)
    return (
        adjustment_weight * current_income
        + (1 - adjustment_weight) * previous_permanent_income
    )


def update_income_uncertainty(
    current_income: float,
    previous_permanent_income: float,
    previous_uncertainty: float,
    uncertainty_weight: float,
) -> float:
    _require_nonnegative("current_income", current_income)
    _require_nonnegative("previous_permanent_income", previous_permanent_income)
    _require_nonnegative("previous_uncertainty", previous_uncertainty)
    _require_unit_interval("uncertainty_weight", uncertainty_weight)
    variance = (
        (1 - uncertainty_weight) * previous_uncertainty**2
        + uncertainty_weight * (current_income - previous_permanent_income) ** 2
    )
    return math.sqrt(variance)


def target_buffer_wealth(
    permanent_income: float,
    buffer_ratio: float,
) -> float:
    _require_nonnegative("permanent_income", permanent_income)
    _require_nonnegative("buffer_ratio", buffer_ratio)
    return buffer_ratio * permanent_income


def planned_expenditure(
    permanent_income: float,
    liquid_wealth: float,
    target_wealth: float,
    income_uncertainty: float,
    current_income: float,
    income_propensity: float,
    wealth_adjustment: float,
    uncertainty_sensitivity: float,
) -> float:
    for name, value in {
        "permanent_income": permanent_income,
        "liquid_wealth": liquid_wealth,
        "target_wealth": target_wealth,
        "income_uncertainty": income_uncertainty,
        "current_income": current_income,
        "income_propensity": income_propensity,
        "wealth_adjustment": wealth_adjustment,
        "uncertainty_sensitivity": uncertainty_sensitivity,
    }.items():
        _require_nonnegative(name, value)

    unconstrained = (
        income_propensity * permanent_income
        + wealth_adjustment * (liquid_wealth - target_wealth)
        - uncertainty_sensitivity * income_uncertainty
    )
    available_resources = liquid_wealth + current_income
    return min(max(unconstrained, 0.0), available_resources)


def requested_good_quantities(
    planned_spending: float,
    taste_weights: Mapping[str, float],
    signals: Mapping[str, float],
    substitution_elasticity: float,
) -> dict[str, float]:
    _require_nonnegative("planned_spending", planned_spending)
    if substitution_elasticity <= 0:
        raise ValueError("substitution_elasticity must be strictly positive.")
    if not taste_weights:
        raise ValueError("taste_weights cannot be empty.")
    if set(taste_weights) != set(signals):
        raise ValueError("taste_weights and signals must contain the same goods.")
    if any(weight <= 0 for weight in taste_weights.values()):
        raise ValueError("All taste weights must be strictly positive.")
    if not math.isclose(
        sum(taste_weights.values()),
        1.0,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("Taste weights must sum to one.")
    if any(signal <= 0 for signal in signals.values()):
        raise ValueError("All accounting signals must be strictly positive.")

    denominator = sum(
        taste_weights[good] ** substitution_elasticity
        * signals[good] ** (1 - substitution_elasticity)
        for good in taste_weights
    )
    return {
        good: (
            planned_spending
            * taste_weights[good] ** substitution_elasticity
            * signals[good] ** (-substitution_elasticity)
            / denominator
        )
        for good in taste_weights
    }


def closing_liquid_wealth(
    opening_wealth: float,
    current_income: float,
    realized_expenditure: float,
    tolerance: float = 1e-12,
) -> float:
    _require_nonnegative("opening_wealth", opening_wealth)
    _require_nonnegative("current_income", current_income)
    _require_nonnegative("realized_expenditure", realized_expenditure)
    available_resources = opening_wealth + current_income
    if realized_expenditure > available_resources + tolerance:
        raise ValueError(
            "Realized expenditure cannot exceed opening wealth plus current income."
        )
    closing = available_resources - realized_expenditure
    return 0.0 if abs(closing) <= tolerance else closing
