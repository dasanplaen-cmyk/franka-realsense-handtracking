"""
One Euro filter: an adaptive low-pass filter for noisy, interactive signals.

At low speed the cutoff frequency is low, which removes jitter; when the signal
moves fast the cutoff is raised, which removes lag. It is the standard filter for
hand / pointer tracking (Casiez, Roussel and Vogel, CHI 2012).

    cutoff = min_cutoff + beta * |filtered speed|

Tuning recipe (from the paper):
  1. Set beta = 0 and move the hand slowly: lower `min_cutoff` until the jitter is
     acceptable.
  2. Move the hand fast: raise `beta` until the lag is acceptable.
"""
import math

import numpy as np


def smoothing_factor(cutoff, dt):
    """Return the coefficient of a first order low-pass filter (0 < alpha <= 1)."""
    if cutoff <= 0.0 or dt <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return dt / (dt + tau)


class OneEuroFilter:
    """
    One Euro filter for scalars or small vectors.

    For vectors the cutoff is driven by the norm of the velocity, so all the axes
    are smoothed by the same amount and the direction of motion is not distorted.
    """

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        """
        Create the filter.

        Args:
        ----
        min_cutoff (float): Cutoff frequency at rest [Hz]. Lower = less jitter, more lag.
        beta (float): Cutoff increase per unit of speed [Hz / (unit/s)]. Higher = less lag.
        d_cutoff (float): Cutoff frequency of the speed estimate [Hz].

        """
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self):
        """Forget the past: the next sample is taken as it is."""
        self._t = None
        self._x_raw = None
        self._x = None
        self._dx = None

    @property
    def initialized(self):
        """Return True once a sample was filtered since the last reset."""
        return self._x is not None

    @property
    def value(self):
        """Return the last filtered sample (None before the first sample)."""
        return self._x

    @property
    def velocity(self):
        """Return the filtered derivative of the signal (None before the first sample)."""
        return self._dx

    def __call__(self, x, t):
        """
        Filter one sample.

        Args:
        ----
        x (float or array): The raw sample.
        t (float): Its time stamp in seconds. Samples that are not newer than the
            previous one are ignored.

        Returns
        -------
        The filtered sample (same shape as the input).

        """
        x = np.asarray(x, dtype=float)
        if self._x is None:
            self._t = float(t)
            self._x_raw = x.copy()
            self._x = x.copy()
            self._dx = np.zeros_like(x)
            return self._x.copy()

        dt = float(t) - self._t
        if dt <= 0.0:
            return self._x.copy()

        # Speed of the raw signal, low-pass filtered with a fixed cutoff.
        dx = (x - self._x_raw) / dt
        self._dx = self._dx + smoothing_factor(self.d_cutoff, dt) * (dx - self._dx)

        # The faster the signal moves, the less it is smoothed.
        speed = float(np.linalg.norm(self._dx))
        cutoff = self.min_cutoff + self.beta * speed
        self._x = self._x + smoothing_factor(cutoff, dt) * (x - self._x)

        self._t = float(t)
        self._x_raw = x.copy()
        return self._x.copy()
