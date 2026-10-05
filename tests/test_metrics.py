import math

from jpt.metrics import integrate_power, rel_diff, time_weighted_concurrency, update_period


def test_constant_power_integrates_exactly():
    t = [i * 0.1 for i in range(101)]
    assert math.isclose(integrate_power(t, [50.0] * 101, 1.0, 9.0), 400.0, rel_tol=1e-9)


def test_window_edges_are_interpolated():
    # ramp p = 10 t; energy over [0.05, 0.95] = 5 (0.95^2 - 0.05^2)
    t = [0.0, 0.5, 1.0]
    p = [0.0, 5.0, 10.0]
    assert math.isclose(integrate_power(t, p, 0.05, 0.95), 5 * (0.95**2 - 0.05**2), rel_tol=1e-9)


def test_rel_diff():
    assert math.isclose(rel_diff(105, 100), 0.05)
    assert math.isnan(rel_diff(1, 0))


def test_concurrency():
    assert math.isclose(time_weighted_concurrency([(0, 10), (0, 10), (5, 10)], 0, 10), 2.5)


def test_update_period():
    t = [i * 0.001 for i in range(1000)]
    v = [int(x / 0.1) for x in t]  # changes every 100 ms
    assert math.isclose(update_period(t, v), 0.1, rel_tol=0.05)
