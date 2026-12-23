import pytest

from litsynth.retrieval.fusion import fuse, places


def test_equal_scores_share_a_place() -> None:
    assert places([("a", 1.0), ("b", 3.0), ("c", 1.0), ("d", 0.5)]) == {
        "b": 1,
        "a": 2,
        "c": 2,
        "d": 3,
    }
    assert places([]) == {}


def test_an_item_in_two_rankings_beats_the_first_of_one() -> None:
    rankings = {"meaning": {"a": 1, "b": 2}, "keywords": {"c": 1, "b": 2}}
    fused = fuse(rankings, {"meaning": 1, "keywords": 1})
    assert [item for item, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(2 / 62)


def test_weights_count() -> None:
    rankings = {"meaning": {"a": 1}, "keywords": {"c": 1}}
    assert next(iter(fuse(rankings, {"meaning": 1, "keywords": 2})))[0] == "c"
