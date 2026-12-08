"""Log-space readout of native alias logits.

- Choice / categorical Score: per view ``log_softmax`` over legal aliases,
  mapped back to original order and averaged in log space:
  ``z_bar = mean_g(log_softmax(z_g)[inv_map_g])``; probabilities are
  ``softmax(z_bar / T)``. An additive per-position bias that every option
  meets equally often across views cancels exactly.
- Noul: ``d = z_yes - z_no`` per polarity; ``s = 0.5 * (d_pos - d_neg)``
  cancels an additive acquiescence ("Yes") bias; ``P(true) = sigmoid(s / T)``.
- Score: categorical expectation ``sum(i * p_i)``; independent supports
  ``sigmoid(d_i / T)`` per level, deliberately left unnormalized.
- ``m_legal = logsumexp(z_aliases) - logZ``: log of the full-vocabulary mass
  that falls on legal aliases (diagnostic; 0 means all mass is legal).
"""

import math

import numpy as np

from .views import View, to_original


def log_softmax(values) -> np.ndarray:
    z = np.asarray(values, dtype=np.float64)
    if z.ndim != 1 or not z.size or not np.all(np.isfinite(z)):
        raise ValueError("log_softmax needs a nonempty finite vector")
    peak = z.max()
    return z - (peak + math.log(np.exp(z - peak).sum()))


def logsumexp(values) -> float:
    z = np.asarray(values, dtype=np.float64)
    peak = z.max()
    return float(peak + math.log(np.exp(z - peak).sum()))


def softmax(values, temperature=1.0) -> np.ndarray:
    _check_temperature(temperature)
    return np.exp(log_softmax(np.asarray(values, dtype=np.float64) / temperature))


def sigmoid(value) -> float:
    value = float(value)
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def pool_views(view_logits, views: list[View]) -> np.ndarray:
    """Equivariant log-space pooling of per-view alias logits (display order)."""
    if len(view_logits) != len(views) or not views:
        raise ValueError("Need one logit vector per view")
    mapped = [to_original(log_softmax(z), view) for z, view in zip(view_logits, views, strict=True)]
    return np.mean(np.asarray(mapped, dtype=np.float64), axis=0)


def choice_probabilities(view_logits, views, temperature=1.0) -> np.ndarray:
    return softmax(pool_views(view_logits, views), temperature)


def noul_margin(d_pos, d_neg=None) -> float:
    """Dual-polarity margin; with a single polarity it is just ``d_pos``."""
    return float(d_pos) if d_neg is None else 0.5 * (float(d_pos) - float(d_neg))


def noul_probability(d_pos, d_neg=None, temperature=1.0) -> float:
    _check_temperature(temperature)
    return sigmoid(noul_margin(d_pos, d_neg) / temperature)


def score_expectation(probabilities) -> float:
    return math.fsum(index * float(p) for index, p in enumerate(probabilities))


def independent_supports(differences, temperature=1.0) -> list[float]:
    """Per-level P(supported) = sigmoid(d_i / T); not a distribution over levels."""
    _check_temperature(temperature)
    return [sigmoid(float(d) / temperature) for d in differences]


def m_legal(alias_logits, log_z) -> float:
    """log P(any legal alias) under the full-vocabulary distribution (<= 0)."""
    return logsumexp(alias_logits) - float(log_z)


def _check_temperature(temperature):
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0):
        raise ValueError("Temperature must be a positive finite number")
