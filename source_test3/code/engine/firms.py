from __future__ import annotations

import math
from collections.abc import Mapping


ENGINE_RULE_IDS = ("ER-005", "ER-006", "ER-029", "ER-030")


def _require_nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def _require_unit_interval(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1].")


def update_expected_demand(
    previous_requests: float,
    previous_expected_demand: float,
    demand_weight: float,
) -> float:
    _require_nonnegative("previous_requests", previous_requests)
    _require_nonnegative("previous_expected_demand", previous_expected_demand)
    _require_unit_interval("demand_weight", demand_weight)
    return (
        demand_weight * previous_requests
        + (1 - demand_weight) * previous_expected_demand
    )


def desired_finished_inventory(
    expected_demand: float,
    inventory_coverage: float,
) -> float:
    _require_nonnegative("expected_demand", expected_demand)
    _require_nonnegative("inventory_coverage", inventory_coverage)
    return inventory_coverage * expected_demand


def desired_production(
    expected_demand: float,
    desired_inventory: float,
    current_inventory: float,
    inventory_adjustment: float,
) -> float:
    for name, value in {
        "expected_demand": expected_demand,
        "desired_inventory": desired_inventory,
        "current_inventory": current_inventory,
        "inventory_adjustment": inventory_adjustment,
    }.items():
        _require_nonnegative(name, value)
    return max(
        expected_demand
        + inventory_adjustment * (desired_inventory - current_inventory),
        0.0,
    )


def value_added_capacity(
    productivity: float,
    fixed_capital: float,
    realized_labor: float,
    capital_elasticity: float,
    labor_elasticity: float,
) -> float:
    for name, value in {
        "productivity": productivity,
        "fixed_capital": fixed_capital,
        "realized_labor": realized_labor,
    }.items():
        _require_nonnegative(name, value)
    if capital_elasticity < 0:
        raise ValueError("capital_elasticity must be non-negative.")
    if labor_elasticity <= 0:
        raise ValueError("labor_elasticity must be strictly positive.")
    return (
        productivity
        * fixed_capital**capital_elasticity
        * realized_labor**labor_elasticity
    )


def intermediate_input_capacity(
    input_requirements: Mapping[str, float],
    input_stocks: Mapping[str, float],
) -> float:
    positive_requirements = {
        good: coefficient
        for good, coefficient in input_requirements.items()
        if coefficient > 0
    }
    if any(value < 0 for value in input_requirements.values()):
        raise ValueError("Intermediate-input coefficients must be non-negative.")
    if not positive_requirements:
        return math.inf
    missing = set(positive_requirements).difference(input_stocks)
    if missing:
        raise ValueError(
            "Missing stocks for required inputs: " + ", ".join(sorted(missing))
        )
    if any(input_stocks[good] < 0 for good in positive_requirements):
        raise ValueError("Intermediate-input stocks must be non-negative.")
    return min(
        input_stocks[good] / coefficient
        for good, coefficient in positive_requirements.items()
    )


def realized_production(
    desired_output: float,
    value_added_limit: float,
    intermediate_input_limit: float,
) -> float:
    for name, value in {
        "desired_output": desired_output,
        "value_added_limit": value_added_limit,
        "intermediate_input_limit": intermediate_input_limit,
    }.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative.")
    return min(desired_output, value_added_limit, intermediate_input_limit)


def intermediate_stocks_after_production(
    input_requirements: Mapping[str, float],
    input_stocks: Mapping[str, float],
    realized_output: float,
    tolerance: float = 1e-12,
) -> dict[str, float]:
    _require_nonnegative("realized_output", realized_output)
    updated = dict(input_stocks)
    for good, coefficient in input_requirements.items():
        _require_nonnegative(f"input requirement {good}", coefficient)
        if coefficient == 0:
            continue
        if good not in input_stocks:
            raise ValueError(f"Missing stock for required input {good}.")
        remaining = input_stocks[good] - coefficient * realized_output
        if remaining < -tolerance:
            raise ValueError(
                f"Production would consume more {good} than is available."
            )
        updated[good] = 0.0 if abs(remaining) <= tolerance else remaining
    return updated


def desired_input_buffer(
    desired_output: float,
    input_coefficient: float,
    buffer_coverage: float,
) -> float:
    for name, value in {
        "desired_output": desired_output,
        "input_coefficient": input_coefficient,
        "buffer_coverage": buffer_coverage,
    }.items():
        _require_nonnegative(name, value)
    return buffer_coverage * input_coefficient * desired_output


def input_order_quantity(
    desired_output: float,
    input_coefficient: float,
    desired_buffer: float,
    on_hand_stock: float,
    pipeline_quantity: float,
) -> float:
    for name, value in {
        "desired_output": desired_output,
        "input_coefficient": input_coefficient,
        "desired_buffer": desired_buffer,
        "on_hand_stock": on_hand_stock,
        "pipeline_quantity": pipeline_quantity,
    }.items():
        _require_nonnegative(name, value)
    return max(
        input_coefficient * desired_output
        + desired_buffer
        - on_hand_stock
        - pipeline_quantity,
        0.0,
    )


def closing_finished_inventory(
    opening_inventory: float,
    realized_output: float,
    sold_quantity: float,
    losses: float,
    tolerance: float = 1e-12,
) -> float:
    for name, value in {
        "opening_inventory": opening_inventory,
        "realized_output": realized_output,
        "sold_quantity": sold_quantity,
        "losses": losses,
    }.items():
        _require_nonnegative(name, value)
    closing = opening_inventory + realized_output - sold_quantity - losses
    if closing < -tolerance:
        raise ValueError("Finished-goods inventory cannot become negative.")
    return 0.0 if abs(closing) <= tolerance else closing
