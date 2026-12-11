from __future__ import annotations

import math


ENGINE_RULE_IDS = ("ER-007",)


def scarcity_pressure(
    requested_quantity: float,
    deliverable_quantity: float,
    stabilizer: float,
) -> float:
    if requested_quantity < 0 or deliverable_quantity < 0:
        raise ValueError("Requested and deliverable quantities must be non-negative.")
    if stabilizer <= 0:
        raise ValueError("stabilizer must be strictly positive.")
    return (
        (requested_quantity - deliverable_quantity)
        / (requested_quantity + deliverable_quantity + stabilizer)
    )


def update_accounting_signal(
    current_signal: float,
    adjustment_speed: float,
    pressure: float,
) -> float:
    if current_signal <= 0:
        raise ValueError("current_signal must be strictly positive.")
    if adjustment_speed < 0:
        raise ValueError("adjustment_speed must be non-negative.")
    if not -1 < pressure < 1:
        raise ValueError("pressure must lie strictly between -1 and 1.")
    return current_signal * math.exp(adjustment_speed * pressure)
