"""Signal feature extraction for Automatic Modulation Classification.

Implements 18 statistical features based on instantaneous signal properties
(amplitude, phase, frequency) and higher-order cumulants.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Instantaneous signal values
# ---------------------------------------------------------------------------


class InstantaneousValues:
    """Compute instantaneous amplitude, phase, frequency and CN amplitude."""

    def __init__(self, signal: np.ndarray) -> None:
        """
        Parameters
        ----------
        signal : np.ndarray
            Complex-valued input signal.
        """
        self.abs: np.ndarray = np.abs(signal)
        self.phase: np.ndarray = np.angle(signal)
        self.unwrapped_phase: np.ndarray = np.unwrap(self.phase)
        self.frequency: np.ndarray = np.diff(self.unwrapped_phase) / (2 * np.pi)
        self.cn_amplitude: np.ndarray = self.abs / np.mean(self.abs) - 1


# ---------------------------------------------------------------------------
# Higher-order moments
# ---------------------------------------------------------------------------


class MomentValues:
    """Compute mixed moments M_{pq} = E[x^{p-q} · (x*)^{q}] of a signal."""

    def __init__(self, signal: np.ndarray) -> None:
        x = signal
        xc = np.conj(x)

        self.m20: complex = np.mean(x**2)
        self.m21: float = np.mean(x * xc).real
        self.m22: complex = np.mean(xc**2)

        self.m40: complex = np.mean(x**4)
        self.m41: complex = np.mean(x**3 * xc)
        self.m42: float = np.mean(x**2 * xc**2).real
        self.m43: complex = np.mean(x * xc**3)

        self.m60: complex = np.mean(x**6)
        self.m61: complex = np.mean(x**5 * xc)
        self.m62: float = np.mean(x**4 * xc**2).real
        self.m63: complex = np.mean(x**3 * xc**3)


# ---------------------------------------------------------------------------
# Individual feature functions (1–18)
# ---------------------------------------------------------------------------


def _gmax(signal: np.ndarray) -> float:
    """Feature 1: maximum of the squared spectral power density."""
    fft_abs = np.abs(np.fft.fft(signal))
    return float(np.max(fft_abs**2 / len(signal)))


def _std_abs_phase(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 2: standard deviation of absolute instantaneous phase."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(np.std(np.abs(iv.phase), ddof=1))


def _std_direct_phase(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 3: standard deviation of direct (non-absolute) instantaneous phase."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(np.std(iv.phase, ddof=1))


def _std_abs_cna(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 4: standard deviation of absolute centred-normalised amplitude."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(np.std(np.abs(iv.cn_amplitude), ddof=1))


def _std_cnf(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 5: standard deviation of instantaneous frequency."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(np.std(iv.frequency, ddof=1))


def _mean_magnitude(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 6: mean of the signal magnitude."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(np.mean(iv.abs))


def _norm_sqrt_sum_amp(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 7: normalised square root of the sum of amplitudes."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(np.sqrt(np.sum(iv.abs)) / len(signal))


def _kurtosis_cna(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 8: kurtosis of the centred-normalised amplitude."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(stats.kurtosis(iv.cn_amplitude, fisher=False))


def _kurtosis_cnf(signal: np.ndarray, iv: InstantaneousValues | None = None) -> float:
    """Feature 9: kurtosis of the instantaneous frequency."""
    iv = iv if iv is not None else InstantaneousValues(signal)
    return float(stats.kurtosis(iv.frequency, fisher=False))


def _cumulant_20(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 10: |C₂₀|."""
    m = m if m is not None else MomentValues(signal)
    return float(np.abs(m.m20))


def _cumulant_21(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 11: |C₂₁|."""
    m = m if m is not None else MomentValues(signal)
    return float(np.abs(m.m21))


def _cumulant_40(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 12: |C₄₀| = |m₄₀ − 3·m₂₀²|."""
    m = m if m is not None else MomentValues(signal)
    return float(np.abs(m.m40 - 3 * m.m20**2))


def _cumulant_41(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 13: |C₄₁| = |m₄₁ − 3·m₂₀·m₂₁|."""
    m = m if m is not None else MomentValues(signal)
    return float(np.abs(m.m41 - 3 * m.m20 * m.m21))


def _cumulant_42(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 14: |C₄₂| = |m₄₂ − |m₂₀|² − 2·m₂₁²|."""
    m = m if m is not None else MomentValues(signal)
    return float(np.abs(m.m42 - np.abs(m.m20) ** 2 - 2 * m.m21**2))


def _cumulant_60(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 15: |C₆₀| = |m₆₀ − 15·m₂₀·m₄₀ + 3·m₂₀³|."""
    m = m if m is not None else MomentValues(signal)
    return float(np.abs(m.m60 - 15 * m.m20 * m.m40 + 3 * m.m20**3))


def _cumulant_61(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 16: |C₆₁|."""
    m = m if m is not None else MomentValues(signal)
    return float(
        np.abs(m.m61 - 5 * m.m21 * m.m40 - 10 * m.m20 * m.m41 + 30 * m.m20**2 * m.m21)
    )


def _cumulant_62(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 17: |C₆₂|."""
    m = m if m is not None else MomentValues(signal)
    return float(
        np.abs(
            m.m62
            - 6 * m.m20 * m.m42
            - 8 * m.m21 * m.m41
            - m.m22 * m.m40
            + 6 * m.m20**2 * m.m22
            + 24 * m.m21**2 * m.m20
        )
    )


def _cumulant_63(signal: np.ndarray, m: MomentValues | None = None) -> float:
    """Feature 18: |C₆₃|."""
    m = m if m is not None else MomentValues(signal)
    return float(
        np.abs(
            m.m63
            - 9 * m.m21 * m.m42
            + 12 * m.m21**3
            - 3 * m.m20 * m.m43
            - 3 * m.m22 * m.m41
            + 18 * m.m20 * m.m21 * m.m22
        )
    )


# ---------------------------------------------------------------------------
# Feature dispatch table
# ---------------------------------------------------------------------------

_FEATURE_FUNCTIONS: dict[int, callable] = {
    1: _gmax,
    2: _std_abs_phase,
    3: _std_direct_phase,
    4: _std_abs_cna,
    5: _std_cnf,
    6: _mean_magnitude,
    7: _norm_sqrt_sum_amp,
    8: _kurtosis_cna,
    9: _kurtosis_cnf,
    10: _cumulant_20,
    11: _cumulant_21,
    12: _cumulant_40,
    13: _cumulant_41,
    14: _cumulant_42,
    15: _cumulant_60,
    16: _cumulant_61,
    17: _cumulant_62,
    18: _cumulant_63,
}


def calculate_features(
    feature_ids: list[int],
    signal: np.ndarray,
) -> list[float]:
    """Compute a list of features for a given complex signal.

    Parameters
    ----------
    feature_ids : list[int]
        Which features to compute (1–18).
    signal : np.ndarray
        Complex-valued input signal.

    Returns
    -------
    list[float]
        Computed feature values, in the same order as *feature_ids*.
    """
    unknown = [fid for fid in feature_ids if fid not in _FEATURE_FUNCTIONS]
    if unknown:
        raise ValueError(f"Unknown feature IDs: {unknown}; expected integers 1 through 18")
    signal = np.asarray(signal, dtype=np.complex128)
    if signal.ndim != 1 or signal.size < 3:
        raise ValueError("A signal frame must be one-dimensional with at least three samples")
    if not np.isfinite(signal).all():
        raise ValueError("A signal frame must contain only finite samples")
    if not np.any(signal):
        raise ValueError("Cannot extract features from a zero-amplitude frame")
    iv = InstantaneousValues(signal) if any(2 <= fid <= 9 for fid in feature_ids) else None
    moments = MomentValues(signal) if any(fid >= 10 for fid in feature_ids) else None
    values = []
    for fid in feature_ids:
        if 2 <= fid <= 9:
            value = _FEATURE_FUNCTIONS[fid](signal, iv)
        elif fid >= 10:
            value = _FEATURE_FUNCTIONS[fid](signal, moments)
        else:
            value = _FEATURE_FUNCTIONS[fid](signal)
        if not np.isfinite(value):
            raise ValueError(f"Feature {fid} is undefined or non-finite for this signal frame")
        values.append(value)
    return values
