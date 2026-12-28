import pytest
from elo import predict, step_size, update, select_next


def test_predict_equal_match():
    assert predict(0, 0, 4) == pytest.approx(0.625)

def test_step_size():
    assert step_size(0) == pytest.approx(1.0)
    assert step_size(20) == pytest.approx(0.5)

def test_update():
    assert update(0, 0.5, 1, 4, 0, 10) == pytest.approx((0.4668, 0.1888), abs=1e-4)
    assert update(0, 0.5, 0, 4, 0, 10) == pytest.approx((-0.5332, 0.8554), abs=1e-4)

def test_select_next():
    bank = [(1, -1, 4), (2, 0, 4), (3, 1.5, 4)]
    assert select_next(0, bank) == (1, -1, 4)
    assert select_next(0, []) is None

def test_predict_never_below_guessing():
    assert predict(-10, 10, 4) >= 0.25

def test_select_next_uses_target():
    bank = [(1, -0.7, 4), (2, -1.4, 4)]
    assert select_next(0, bank) == (1, -0.7, 4)
    assert select_next(0, bank, target=0.85) == (2, -1.4, 4)