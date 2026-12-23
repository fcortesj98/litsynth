"""Combine several rankings into one (reciprocal rank fusion, ADR 0021).

Only the places in each ranking count, not the scores: a vector distance and a keyword score
have no common scale.
"""

from collections.abc import Hashable, Iterable, Mapping


def places[T: Hashable](scored: Iterable[tuple[T, float]]) -> dict[T, int]:
    """The place of each item, from 1 for the highest score. Equal scores share a place."""
    found: dict[T, int] = {}
    place, previous = 0, None
    for item, score in sorted(scored, key=lambda pair: -pair[1]):
        if score != previous:
            place, previous = place + 1, score
        found[item] = place
    return found


def fuse[N: Hashable, T: Hashable](
    rankings: Mapping[N, Mapping[T, int]], weights: Mapping[N, float], *, k: int = 60
) -> list[tuple[T, float]]:
    """Items by score, best first: the sum of ``weight / (k + place)`` over the rankings.

    ``rankings`` gives the place of each item, by the name of the ranking. A larger ``k`` makes
    the first places count less compared with the later ones. At the same score, the item of the
    earlier ranking comes first.
    """
    scores: dict[T, float] = {}
    for name, ranking in rankings.items():
        for item, place in ranking.items():
            scores[item] = scores.get(item, 0.0) + weights[name] / (k + place)
    return sorted(scores.items(), key=lambda pair: -pair[1])
