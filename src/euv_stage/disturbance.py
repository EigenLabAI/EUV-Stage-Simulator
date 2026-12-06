"""Disturbance forces and sensor noise with declared spectra and logged seeds.

A disturbance is specified by its one-sided power spectral density ``S(f)`` [N^2/Hz]
as a sum of terms:

* ``white``: constant level;
* ``lowpass``: ``level / (1 + (f / corner)^2)`` (slow force drift, cable forces);
* ``peak``: a resonance, ``level / ((1 - (f/f0)^2)^2 + (f / (Q f0))^2)`` (floor
  vibration through an isolator, a pump line).

:func:`synthesize` draws a time series with exactly this spectrum on the FFT grid
(Gaussian amplitudes, the signal is periodic over the record), so that the variance
is ``int S df`` and a Welch estimate recovers ``S``. The random generator is always
passed in explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Term:
    kind: str  # white | lowpass | peak
    level: float  # PSD level [unit^2/Hz] (at f -> 0)
    f0: float = 0.0  # corner or centre frequency [Hz]
    q: float = 5.0

    def psd(self, f) -> np.ndarray:
        f = np.asarray(f, float)
        if self.kind == "white":
            return np.full(f.shape, self.level)
        if self.kind == "lowpass":
            return self.level / (1 + (f / self.f0) ** 2)
        if self.kind == "peak":
            x = f / self.f0
            return self.level / ((1 - x**2) ** 2 + (x / self.q) ** 2)
        raise ValueError(f"unknown spectrum term {self.kind!r}")


@dataclass(frozen=True)
class Spectrum:
    terms: tuple[Term, ...] = field(default_factory=tuple)

    def psd(self, f) -> np.ndarray:
        f = np.asarray(f, float)
        out = np.zeros(f.shape)
        for t in self.terms:
            out = out + t.psd(f)
        return out

    def rms(self, f_max: float, n: int = 200001) -> float:
        """``sqrt(int_0^f_max S df)``."""
        f = np.linspace(0, f_max, n)
        return float(np.sqrt(np.trapezoid(self.psd(f), f)))

    def scaled(self, factor: float) -> Spectrum:
        """Amplitude scaled by ``factor`` (PSD by its square)."""
        return Spectrum(tuple(Term(t.kind, t.level * factor**2, t.f0, t.q) for t in self.terms))


# illustrative force spectrum on a 20 kg stage: about 30 mN rms
DEFAULT_FORCE = Spectrum(
    (Term("white", 2e-8), Term("lowpass", 4e-5, 5.0), Term("peak", 4e-7, 60.0, 8.0))
)


def synthesize(spectrum: Spectrum, n: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean Gaussian series of ``n`` samples with one-sided PSD ``spectrum``."""
    f = np.fft.rfftfreq(n, dt)
    S = spectrum.psd(f)
    # E|X_k|^2 = S(f_k) * n / (2 dt) for the one-sided PSD of numpy's unnormalised FFT
    amp = np.sqrt(S * n / (2 * dt))
    X = amp * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) / np.sqrt(2)
    X[0] = 0
    if n % 2 == 0:
        X[-1] = amp[-1] * rng.standard_normal()
    return np.fft.irfft(X, n)


def white(sigma: float, n: int, rng: np.random.Generator, shape=()) -> np.ndarray:
    return sigma * rng.standard_normal((n, *shape))


def quantize(y, step: float):
    """Round to the sensor resolution (``step = 0`` leaves the signal unchanged)."""
    return np.round(np.asarray(y) / step) * step if step > 0 else y
