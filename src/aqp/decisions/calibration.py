"""Calibration metrics and an isotonic calibrator fitted from stored decisions + outcomes.

Predicate: calibrate P(true). Choice: calibrate the top-option probability (isotonic on
"top option was right"), rescaling the remaining mass proportionally. Reliability bins and Brier /
log loss for choices are computed one-vs-rest. SCORE decisions are not calibrated.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionResult

Arr = np.ndarray[Any, Any]
Vec = Sequence[float] | Arr

_EPS = 1e-6
_CLIP = (0.01, 0.99)  # never emit hard 0/1 from a finite sample


class ReliabilityBin(BaseModel):
    lo: float
    hi: float
    n: int
    mean_pred: float
    frac_pos: float


class CalibrationReport(BaseModel):
    decision_type: str
    provider: str | None
    kind: DecisionKind
    n: int
    brier: float | None = None
    log_loss: float | None = None
    bins: list[ReliabilityBin] = []
    calibrator_fitted: bool = False
    brier_calibrated: float | None = None  # in-sample, if a calibrator exists


def brier_score(p: Vec, y: Vec) -> float:
    pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if pa.size == 0 or pa.shape != ya.shape:
        raise DecisionError("brier_score: empty or mismatched inputs")
    return float(np.mean((pa - ya) ** 2))


def log_loss(p: Vec, y: Vec) -> float:
    pa = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    ya = np.asarray(y, dtype=float)
    if pa.size == 0 or pa.shape != ya.shape:
        raise DecisionError("log_loss: empty or mismatched inputs")
    return float(-np.mean(ya * np.log(pa) + (1 - ya) * np.log(1 - pa)))


def reliability_bins(
    p: Vec,
    y: Vec,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    """Equal-width bins on [0, 1]; empty bins are omitted."""
    pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum(np.digitize(pa, edges[1:-1]), n_bins - 1)
    out: list[ReliabilityBin] = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append(
                ReliabilityBin(
                    lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()),
                    mean_pred=float(pa[m].mean()), frac_pos=float(ya[m].mean()),
                )
            )
    return out


def ovr_pairs(
    probs: Sequence[dict[str, float]], labels: Sequence[str]
) -> tuple[Arr, Arr]:
    """One-vs-rest (probability, hit) pairs pooled over all options."""
    ps: list[float] = []
    ys: list[float] = []
    for cp, lab in zip(probs, labels, strict=True):
        for opt, pr in cp.items():
            ps.append(pr)
            ys.append(1.0 if opt == lab else 0.0)
    return np.asarray(ps), np.asarray(ys)


def top_pairs(
    probs: Sequence[dict[str, float]], labels: Sequence[str]
) -> tuple[Arr, Arr]:
    """(top-option probability, top option was correct) pairs."""
    ps, ys = [], []
    for cp, lab in zip(probs, labels, strict=True):
        top = max(cp.items(), key=lambda kv: kv[1])
        ps.append(top[1])
        ys.append(1.0 if top[0] == lab else 0.0)
    return np.asarray(ps), np.asarray(ys)


class IsotonicCalibrator:
    """Monotone map raw probability -> calibrated probability (piecewise-linear interpolation)."""

    def __init__(self, kind: DecisionKind, x: list[float], y: list[float], n_samples: int) -> None:
        self.kind = kind
        self.x, self.y, self.n_samples = x, y, n_samples

    @classmethod
    def fit(
        cls,
        kind: DecisionKind,
        p: Vec,
        y: Vec,
        min_samples: int = 30,
    ) -> IsotonicCalibrator:
        if kind == DecisionKind.SCORE:
            raise DecisionError("score decisions are not calibrated")
        pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
        if pa.size < min_samples:
            raise DecisionError(f"need >= {min_samples} samples to calibrate, got {pa.size}")
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(pa, ya)
        return cls(
            kind,
            [float(v) for v in iso.X_thresholds_],
            [float(v) for v in iso.y_thresholds_],
            int(pa.size),
        )

    def transform(self, p: float | Vec) -> Arr:
        out: Arr = np.interp(np.asarray(p, dtype=float), self.x, self.y)
        clipped: Arr = np.clip(out, *_CLIP)
        return clipped

    def apply(self, result: DecisionResult) -> DecisionResult:
        """Return a calibrated copy (calibrated=True)."""
        if result.kind == DecisionKind.PREDICATE and result.probability is not None:
            p = float(self.transform(result.probability))
            return result.model_copy(
                update={"probability": p, "confidence": max(p, 1 - p), "calibrated": True}
            )
        if result.kind == DecisionKind.CHOICE and result.choice_probs:
            top = result.top_choice
            assert top is not None
            old = result.choice_probs[top]
            new = float(self.transform(old))
            rest = 1.0 - old
            n_other = max(1, len(result.choice_probs) - 1)
            probs = {
                k: new if k == top else (v * (1 - new) / rest if rest > 0 else (1 - new) / n_other)
                for k, v in result.choice_probs.items()
            }
            conf = max(probs.values())
            return result.model_copy(
                update={"choice_probs": probs, "confidence": conf, "calibrated": True}
            )
        return result

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "x": self.x, "y": self.y, "n_samples": self.n_samples}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> IsotonicCalibrator:
        return cls(
            DecisionKind(data["kind"]),
            [float(v) for v in data["x"]],
            [float(v) for v in data["y"]],
            int(data["n_samples"]),
        )


def fit_from_labeled(
    kind: DecisionKind,
    labeled: Sequence[tuple[DecisionResult, Any]],
    min_samples: int = 30,
) -> IsotonicCalibrator:
    p, y = _pairs_for_calibration(kind, labeled)
    return IsotonicCalibrator.fit(kind, p, y, min_samples)


def _pairs_for_calibration(
    kind: DecisionKind, labeled: Sequence[tuple[DecisionResult, Any]]
) -> tuple[Arr, Arr]:
    if kind == DecisionKind.PREDICATE:
        rows = [(r.probability, bool(lab)) for r, lab in labeled if r.probability is not None]
        return np.asarray([a for a, _ in rows]), np.asarray([float(b) for _, b in rows])
    if kind == DecisionKind.CHOICE:
        pairs = [(r.choice_probs, str(lab)) for r, lab in labeled if r.choice_probs]
        return top_pairs([c for c, _ in pairs if c], [lab for _, lab in pairs])
    raise DecisionError("score decisions are not calibrated")


def build_report(
    decision_type: str,
    provider: str | None,
    kind: DecisionKind,
    labeled: Sequence[tuple[DecisionResult, Any]],
    calibrator: IsotonicCalibrator | None = None,
) -> CalibrationReport:
    """Metrics from raw (pre-calibration) results vs outcomes."""
    rep = CalibrationReport(
        decision_type=decision_type, provider=provider, kind=kind, n=len(labeled),
        calibrator_fitted=calibrator is not None,
    )
    if kind == DecisionKind.SCORE or not labeled:
        return rep
    if kind == DecisionKind.PREDICATE:
        p, y = _pairs_for_calibration(kind, labeled)
    else:
        probs = [r.choice_probs for r, _ in labeled if r.choice_probs]
        labels = [str(lab) for r, lab in labeled if r.choice_probs]
        p, y = ovr_pairs([c for c in probs if c], labels)
    if p.size == 0:
        return rep
    rep.brier = brier_score(p, y)
    rep.log_loss = log_loss(p, y)
    rep.bins = reliability_bins(p, y)
    if calibrator is not None and kind == DecisionKind.PREDICATE:
        rep.brier_calibrated = brier_score(calibrator.transform(p), y)
    return rep
