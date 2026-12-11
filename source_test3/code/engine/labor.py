from __future__ import annotations


ENGINE_RULE_IDS = ("ER-031", "ER-032")


def _require_nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def desired_labor(
    desired_output: float,
    productivity: float,
    fixed_capital: float,
    capital_elasticity: float,
    labor_elasticity: float,
) -> float:
    _require_nonnegative("desired_output", desired_output)
    if desired_output == 0:
        return 0.0
    if productivity <= 0:
        raise ValueError("productivity must be strictly positive.")
    if fixed_capital <= 0:
        raise ValueError("fixed_capital must be strictly positive.")
    if capital_elasticity < 0:
        raise ValueError("capital_elasticity must be non-negative.")
    if labor_elasticity <= 0:
        raise ValueError("labor_elasticity must be strictly positive.")

    denominator = productivity * fixed_capital**capital_elasticity
    return (desired_output / denominator) ** (1 / labor_elasticity)


def matching_flow(
    unemployment: float,
    vacancies: float,
    matching_efficiency: float,
    unemployment_elasticity: float,
) -> float:
    for name, value in {
        "unemployment": unemployment,
        "vacancies": vacancies,
        "matching_efficiency": matching_efficiency,
    }.items():
        _require_nonnegative(name, value)
    if not 0 < unemployment_elasticity < 1:
        raise ValueError("unemployment_elasticity must lie strictly between 0 and 1.")
    if unemployment == 0 or vacancies == 0:
        return 0.0
    matching_term = (
        matching_efficiency
        * unemployment**unemployment_elasticity
        * vacancies ** (1 - unemployment_elasticity)
    )
    return min(unemployment, vacancies, matching_term)


def wage_rate(
    initial_wage: float,
    current_mean_productivity: float,
    initial_mean_productivity: float,
) -> float:
    _require_nonnegative("initial_wage", initial_wage)
    _require_nonnegative("current_mean_productivity", current_mean_productivity)
    if initial_mean_productivity <= 0:
        raise ValueError("initial_mean_productivity must be strictly positive.")
    return initial_wage * current_mean_productivity / initial_mean_productivity
