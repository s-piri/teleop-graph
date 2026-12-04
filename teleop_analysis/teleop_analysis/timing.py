"""Timing and lag measures. Pure numpy; no ROS."""

from dataclasses import dataclass

import numpy as np

FLAT_NORM = 1e-9  # norm of a mean-removed part below which the part counts as flat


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


def estimate_lag_s(
    t_ref: np.ndarray,
    x_ref: np.ndarray,
    t_resp: np.ndarray,
    x_resp: np.ndarray,
    *,
    max_lag_s: float = 1.0,
    resolution_s: float = 0.001,
) -> float:
    """Seconds by which the response trails the reference (negative if it leads).

    Both signals are resampled onto one grid over their overlap, the parts
    that overlap at each shift have their means removed, and the shift within +-max_lag_s
    that maximises their normalised correlation is returned.
    """
    t_ref, x_ref = np.asarray(t_ref, float), np.asarray(x_ref, float)
    t_resp, x_resp = np.asarray(t_resp, float), np.asarray(x_resp, float)
    if t_ref.size < 2 or t_resp.size < 2:
        raise ValueError("each signal needs at least two samples")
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
    if not np.isfinite(scores).any():
        raise ValueError("a signal does not vary within the overlap; no lag can be measured")
    return float(ks[int(np.argmax(scores))] * resolution_s)


def still_noise_rms(x: np.ndarray) -> float:
    """RMS of a signal about its own mean."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))
