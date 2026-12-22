# SPDX-License-Identifier: Apache-2.0
"""Discrete Laplace (two-sided geometric) mechanism for integer counts.

For alpha = numerator / denominator in (0, 1), each count gets noise Z with P(Z = z) proportional to
alpha^|z|. If one privacy unit changes the count vector by at most ``sensitivity`` in L1, one release is
epsilon-differentially private with epsilon = sensitivity * ln(1 / alpha) and delta = 0.

Sampling uses integer arithmetic on operating-system randomness (``secrets``), so the output distribution
is exact. The guarantee covers the released numbers only: not timing, logs, or repeated releases.
"""
from __future__ import annotations

import math
import secrets
from fractions import Fraction


def noisy_counts(counts: dict, sensitivity: int, numerator: int = 1, denominator: int = 2) -> tuple[dict, float]:
    if type(sensitivity) is not int or sensitivity < 1:
        raise ValueError('sensitivity must be a positive integer')
    if type(numerator) is not int or type(denominator) is not int or not 0 < numerator < denominator:
        raise ValueError('Require integers with 0 < numerator < denominator')
    if any(type(v) is not int for v in counts.values()):
        raise ValueError('Integer counts required')

    def geometric() -> int:
        n = 0
        while secrets.randbelow(denominator) < numerator:
            n += 1
        return n

    return {k: v + geometric() - geometric() for k, v in counts.items()}, sensitivity * math.log(denominator / numerator)


def alpha_for(epsilon: float, sensitivity: int, max_denominator: int = 10000) -> Fraction:
    """Smallest rational alpha >= exp(-epsilon / sensitivity) with a bounded denominator, so the realised
    epsilon never exceeds the requested one."""
    if not epsilon > 0:
        raise ValueError('epsilon must be positive')
    target = math.exp(-epsilon / sensitivity)
    alpha = Fraction(target).limit_denominator(max_denominator)
    while alpha < target or alpha.numerator == 0:
        alpha = Fraction(alpha.numerator + 1, alpha.denominator)
    if alpha >= 1:
        raise ValueError('epsilon is too small for exact sampling at this precision')
    return alpha
