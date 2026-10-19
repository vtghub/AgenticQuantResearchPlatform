from __future__ import annotations

from datetime import date

from aqp.core.schemas import AccountSnapshot, Position, RiskCheckResult, TargetPortfolio

NAV = 1_000_000.0
PRICES = {"AAA": 100.0, "BBB": 50.0, "CCC": 20.0}
ADV = {"AAA": 1e9, "BBB": 1e9, "CCC": 1e9}


def make_target(
    weights: dict[str, float], nav: float = NAV, passed: bool = True
) -> TargetPortfolio:
    return TargetPortfolio(
        strategy="t",
        as_of=date(2024, 1, 2),
        nav=nav,
        weights=weights,
        risk_check=RiskCheckResult(passed=passed),
    )


def acct(positions: dict[str, int] | None = None) -> AccountSnapshot:
    pos = {
        s: Position(symbol=s, quantity=q, avg_cost=PRICES[s]) for s, q in (positions or {}).items()
    }
    return AccountSnapshot(cash=NAV, equity=NAV, positions=pos)
