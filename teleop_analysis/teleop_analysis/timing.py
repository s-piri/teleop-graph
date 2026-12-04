"""Timing and lag measures. Pure numpy; no ROS."""

from dataclasses import dataclass

import numpy as np

FLAT_NORM = 1e-9  # norm of a mean-removed part below which the part counts as flat
# Correlation peaks scoring within PEAK_MARGIN of the best are taken as equally good, and the
# one nearest zero lag wins. A periodic motion repeats its peak once per period; measured on
# sines at 1 to 3 Hz, clean or noisy, through a first-order arm, over 3 to 20 s, the peak
# nearest zero scored within 1.3e-3 of the best, while the edge of the search range or an
# unrelated peak scored at least about 0.1 lower.
PEAK_MARGIN = 0.01


class LagOutOfRangeError(ValueError):
    """The best match is at the edge of the search range, so the lag is not a number."""


@dataclass(frozen=True)
class PeriodStats:
    count: int
    mean_s: float
    std_s: float
    p99_s: float
    max_s: float


def period_stats(stamps_s: np.ndarray) -> PeriodStats:
    """Statistics of the gaps between consecutive stamps (count is the number of gaps)."""
    stamps = np.asarray(stamps_s, dtype=float)
    if stamps.size < 2:
        raise ValueError("need at least two stamps to measure a period")
    gaps = np.diff(stamps)
    return PeriodStats(
        count=int(gaps.size),
        mean_s=float(gaps.mean()),
        std_s=float(gaps.std()),
        p99_s=float(np.percentile(gaps, 99)),
        max_s=float(gaps.max()),
    )


@dataclass(frozen=True)
class LagEstimate:
    lag_s: float
    # The motion's period when it repeats within the search range: another peak, apart
    # from the chosen one, scored within PEAK_MARGIN of the best. None if it does not.
    repeats_every_s: float | None


def estimate_lag_s(
    t_ref: np.ndarray,
    x_ref: np.ndarray,
    t_resp: np.ndarray,
    x_resp: np.ndarray,
    *,
    max_lag_s: float = 1.0,
    resolution_s: float = 0.001,
    ref_name: str = "reference",
    resp_name: str = "response",
) -> float:
    """Seconds by which the response trails the reference: ``estimate_lag(...).lag_s``."""
    return estimate_lag(
        t_ref,
        x_ref,
        t_resp,
        x_resp,
        max_lag_s=max_lag_s,
        resolution_s=resolution_s,
        ref_name=ref_name,
        resp_name=resp_name,
    ).lag_s


def estimate_lag(
    t_ref: np.ndarray,
    x_ref: np.ndarray,
    t_resp: np.ndarray,
    x_resp: np.ndarray,
    *,
    max_lag_s: float = 1.0,
    resolution_s: float = 0.001,
    ref_name: str = "reference",
    resp_name: str = "response",
) -> LagEstimate:
    """Seconds by which the response trails the reference (negative if it leads).

    Both signals are resampled onto one grid over their overlap, the parts
    that overlap at each shift have their means removed, and each shift within +-max_lag_s
    is scored by their normalised correlation. Of the score's peaks within PEAK_MARGIN of
    the best, the one nearest zero lag is returned: a periodic motion matches itself once
    per period, and a lag longer than half its period cannot be told from a shorter one.
    When that happens within the search range the estimate also gives the period.

    Raises ValueError when the stamps are not strictly increasing (naming the signal by
    ``ref_name`` or ``resp_name``), the overlap is shorter than 2 * max_lag_s, or a signal
    does not vary; LagOutOfRangeError (a ValueError) when the chosen peak is at
    +-max_lag_s, where the true lag is that or more.
    """
    t_ref, x_ref = np.asarray(t_ref, float), np.asarray(x_ref, float)
    t_resp, x_resp = np.asarray(t_resp, float), np.asarray(x_resp, float)
    if t_ref.size < 2 or t_resp.size < 2:
        raise ValueError("each signal needs at least two samples")
    _require_increasing(t_ref, ref_name)
    _require_increasing(t_resp, resp_name)
    start = max(t_ref[0], t_resp[0])
    stop = min(t_ref[-1], t_resp[-1])
    if stop - start < 2 * max_lag_s:
        raise ValueError(
            f"signals overlap for {max(stop - start, 0.0):.3f} s; need at least {2 * max_lag_s} s"
        )
    grid = np.arange(start, stop, resolution_s)
    ref = np.interp(grid, t_ref, x_ref)
    resp = np.interp(grid, t_resp, x_resp)
    max_k = round(max_lag_s / resolution_s)
    n = grid.size
    ks = np.arange(-max_k, max_k + 1)
    scores = np.empty(ks.size)
    for i, k in enumerate(ks):
        # resp[j + k] against ref[j]: a response that trails has its match at j + k, k > 0.
        if k >= 0:
            a, b = ref[: n - k], resp[k:]
        else:
            a, b = ref[-k:], resp[: n + k]
        # Correlate the overlapping part on its own, so the unmatched ends cannot bias the peak.
        a, b = a - a.mean(), b - b.mean()
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        # A flat part has no correlation to speak of; it must not win by default.
        scores[i] = np.dot(a, b) / (na * nb) if na > FLAT_NORM and nb > FLAT_NORM else -np.inf
    finite = np.isfinite(scores)
    if not finite.any():
        raise ValueError("a signal does not vary within the overlap; no lag can be measured")
    left = np.concatenate(([-np.inf], scores[:-1]))
    right = np.concatenate((scores[1:], [-np.inf]))
    near_best = scores >= scores[finite].max() - PEAK_MARGIN
    peaks = np.flatnonzero(finite & (scores >= left) & (scores >= right) & near_best)
    # nearest zero first; of two equally near, the higher score
    chosen = peaks[np.lexsort((-scores[peaks], np.abs(ks[peaks])))[0]]
    k = int(ks[chosen])
    if k == max_k:
        raise LagOutOfRangeError(
            f"the lag is at least {max_lag_s:g} s, the edge of the search range"
        )
    if k == -max_k:
        raise LagOutOfRangeError(
            f"the response leads by at least {max_lag_s:g} s, the edge of the search range"
        )
    # A stretch where the score stays within the margin is one peak, however it ripples;
    # a peak in another stretch is the motion matching itself again. The ends of the range
    # are left out: there the score is cut off, so its maximum is not where a peak is.
    stretch = np.cumsum(near_best & ~np.concatenate(([False], near_best[:-1])))
    interior = np.abs(ks[peaks]) < max_k
    others = peaks[(stretch[peaks] != stretch[chosen]) & interior]
    repeats = float(np.abs(ks[others] - k).min() * resolution_s) if others.size else None
    return LagEstimate(lag_s=float(k * resolution_s), repeats_every_s=repeats)


def _require_increasing(stamps: np.ndarray, name: str) -> None:
    backward = np.flatnonzero(np.diff(stamps) <= 0.0)
    if backward.size:
        i = int(backward[0]) + 1
        raise ValueError(
            f"the {name} stamps are not strictly increasing: sample {i} is not later than"
            f" sample {i - 1}"
        )


def still_noise_rms(x: np.ndarray) -> float:
    """RMS of a signal about its own mean."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))
