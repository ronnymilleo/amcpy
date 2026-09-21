import numpy as np
import pytest

from amcpy.features import InstantaneousValues, MomentValues, _FEATURE_FUNCTIONS, calculate_features


def _test_signal() -> np.ndarray:
    """Deterministic test signal used across all feature tests."""
    return np.array(
        [
            0 + 0j,
            -1 + 1j,
            2 - 2j,
            -3 + 3j,
            4 - 4j,
            -5 + 5j,
            6 - 6j,
            -7 + 7j,
            8 - 8j,
            -9 + 9j,
        ]
    )


def test_instantaneous_values():
    sig = _test_signal()
    iv = InstantaneousValues(sig)

    assert len(iv.abs) == 10
    assert len(iv.phase) == 10
    assert len(iv.unwrapped_phase) == 10
    assert len(iv.frequency) == 9
    assert len(iv.cn_amplitude) == 10

    # Spot checks
    assert np.isclose(iv.abs[1], np.sqrt(2), atol=1e-10)
    assert np.isclose(iv.cn_amplitude[0], -1.0, atol=1e-10)
    assert np.isclose(iv.cn_amplitude[-1], 1.0, atol=1e-10)


def test_moment_values():
    sig = _test_signal()
    m = MomentValues(sig)

    assert np.isclose(m.m21, 57.0, atol=1e-10)
    assert np.isclose(m.m42, 6133.2, atol=1e-6)
    assert np.isclose(m.m63, 782724.0, atol=1e-6)


def test_all_features():
    sig = _test_signal()

    expected = {
        1: 405.0,
        2: 0.940293603578649,
        3: 1.5903100728408748,
        4: 0.3312693299999689,
        5: 0.5153882032022075,
        6: 6.363961030678928,
        7: 0.7977443845417482,
        8: 1.7757575757575754,
        9: 1.0627162629757787,
        10: 57.0,
        11: 57.0,
        12: 3613.8,
        13: 3613.8,
        14: 3613.8,
        15: 3905583.0,
        16: 1094628.0,
        17: 311904.0,
        18: 1094628.0,
    }

    for fid, exp in expected.items():
        result = _FEATURE_FUNCTIONS[fid](sig)
        assert np.isclose(result, exp, rtol=1e-5), (
            f"Feature {fid}: expected {exp}, got {result}"
        )


def test_batch_matches_individual_features():
    signal = _test_signal()
    ids = list(range(1, 19))
    np.testing.assert_allclose(calculate_features(ids, signal), [_FEATURE_FUNCTIONS[i](signal) for i in ids])
    assert calculate_features([18, 1, 18], signal)[0] == calculate_features([18], signal)[0]


@pytest.mark.parametrize("signal", [[], [1, 2], [[1, 2, 3]], [1, np.nan, 2], [0, 0, 0]])
def test_invalid_frames(signal):
    with pytest.raises(ValueError):
        calculate_features([1], signal)


def test_unknown_feature():
    with pytest.raises(ValueError, match="Unknown feature"):
        calculate_features([0], _test_signal())


def test_undefined_feature_reports_id():
    with pytest.raises(ValueError, match="Feature 8"):
        calculate_features([8], np.ones(8))


def test_shared_intermediates_computed_once(monkeypatch):
    from unittest.mock import Mock
    from amcpy import features

    instantaneous = Mock(wraps=InstantaneousValues)
    moments = Mock(wraps=MomentValues)
    monkeypatch.setattr(features, "InstantaneousValues", instantaneous)
    monkeypatch.setattr(features, "MomentValues", moments)
    calculate_features(list(range(1, 19)), _test_signal())
    instantaneous.assert_called_once()
    moments.assert_called_once()
