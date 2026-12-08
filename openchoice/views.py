"""Symmetry views of one decision and their inverse maps.

A view presents the same decision differently: Choice options in another
order, or Noul with flipped polarity. Readout maps every view back to the
original option order before pooling (see ``readout.py``), so a bias that
depends on display position or on answering "Yes" cancels.

Modes:
- ``none``: the identity view only.
- ``fast2``: Choice gets identity plus reversed order; Noul gets the original
  statement plus its validated complement; Score is never permuted (1 view).
- ``cyclic``: Choice gets all K cyclic rotations when K <= 6, else 4 rotations
  spread evenly; Noul as ``fast2``; Score still 1 view.
"""

from dataclasses import dataclass

from .inference import UnsupportedDecision

SYMMETRY_MODES = ("none", "fast2", "cyclic")
CYCLIC_FULL_MAX = 6
CYCLIC_SAMPLED = 4


@dataclass(frozen=True)
class View:
    name: str
    # order[j] is the original option index displayed at position j.
    order: tuple[int, ...]
    # Noul only: +1 asks the original statement, -1 asks its complement.
    polarity: int = 1

    @property
    def inverse(self) -> tuple[int, ...]:
        return inverse_order(self.order)


def inverse_order(order) -> tuple[int, ...]:
    """inverse[i] is the display position of original option i."""
    order = tuple(order)
    if sorted(order) != list(range(len(order))):
        raise ValueError("View order is not a permutation")
    inverse = [0] * len(order)
    for position, original in enumerate(order):
        inverse[original] = position
    return tuple(inverse)


def to_original(values, view: View) -> list:
    """Reorder display-position values so result[i] belongs to original option i."""
    values = list(values)
    if len(values) != len(view.order):
        raise ValueError("Value count does not match the view")
    return [values[position] for position in view.inverse]


def apply_view(options, view: View) -> list:
    """The options as displayed in ``view``."""
    options = list(options)
    if len(options) != len(view.order):
        raise ValueError("Option count does not match the view")
    return [options[original] for original in view.order]


def _rotations(k, count):
    shifts = []
    for index in range(count):
        shift = round(index * k / count) % k
        if shift not in shifts:
            shifts.append(shift)
    return [tuple((position + shift) % k for position in range(k)) for shift in shifts]


def make_views(primitive: str, k: int, sym: str = "none") -> list[View]:
    """Views for one decision with ``k`` options (Noul: k is ignored)."""
    if sym not in SYMMETRY_MODES:
        raise ValueError(f"symmetry must be one of {SYMMETRY_MODES}")
    if primitive == "noul":
        identity = View("identity", (), 1)
        return [identity] if sym == "none" else [identity, View("complement", (), -1)]
    if k < 1:
        raise ValueError("A decision needs at least one option")
    identity = View("identity", tuple(range(k)))
    if primitive == "score" or sym == "none" or k == 1:
        # Score levels are ordinal: permuting them changes the question.
        return [identity]
    if primitive != "choice":
        raise ValueError("Unknown primitive")
    if sym == "fast2":
        return [identity, View("reversed", tuple(reversed(range(k))))]
    count = k if k <= CYCLIC_FULL_MAX else CYCLIC_SAMPLED
    return [View(f"rotate{order[0]}", order) for order in _rotations(k, count)]


def noul_complement(statement: str, true_criterion=None, false_criterion=None):
    """The opposite-polarity Noul question, validated as an involution.

    With explicit criteria the complement swaps them (asking whether the
    false criterion holds); otherwise the statement is negated. Returns
    ``(statement, true_criterion, false_criterion)``.
    """
    if not statement or not statement.strip():
        raise UnsupportedDecision("Noul complement requires a nonblank statement")
    if true_criterion is not None or false_criterion is not None:
        complement = (statement, false_criterion, true_criterion)
        if true_criterion == false_criterion:
            raise UnsupportedDecision("Noul criteria must differ to form a complement")
        back = (complement[0], complement[2], complement[1])
    else:
        complement = (_negate(statement), None, None)
        back = (_negate(complement[0]), None, None)
    if back != (statement, true_criterion, false_criterion) or complement == back:
        raise UnsupportedDecision("Noul complement is not a valid involution")
    return complement


_NEGATION = "It is not true that: "


def _negate(statement: str) -> str:
    if statement.startswith(_NEGATION):
        return statement[len(_NEGATION):]
    return _NEGATION + statement
