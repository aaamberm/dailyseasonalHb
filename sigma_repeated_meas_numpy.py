"""
Calculate sigma for repeated measurement likelihood
Can be used as weights anywhere
"""

import numpy as np
import os

from math import erf

try:
    from numba import njit, vectorize

    vectorize1 = vectorize
    vectorize2 = vectorize
    # raise ImportError
except ImportError:
    print(
        "WARNING: Could not find numba, creating grids will be much slower!. consider doing pip install numba"
    )
    from scipy.special import erf

    vectorize1 = lambda x: x
    vectorize2 = np.vectorize
    njit = lambda x: x

from scipy.interpolate import RegularGridInterpolator


@njit
def norm_pdf(x, mu, sig):
    return 1 / (np.sqrt(2 * np.pi) * sig) * np.exp(-0.5 * (x - mu) ** 2 / sig**2)


@vectorize1
def norm_cdf(x, mu, sig):
    return 0.5 * (1 + erf((x - mu) / (2**0.5 * sig)))


@vectorize1
def norm_cdf(x, mu, sig):
    return 0.5 * (1 + erf((x - mu) / (2**0.5 * sig)))


@njit
def pdf_max(x, mu, sig):
    # max of 3 measurements
    return 3 * norm_pdf(x, mu, sig) * norm_cdf(x, mu, sig) ** 2


@vectorize2
def pdf_repeated_meas(x, mu, sig, cut):
    """For only 1 donor not distr of donor hbs"""
    dr = 0.05  # for rounding
    p1 = norm_cdf(cut - dr, mu, sig)
    f1 = norm_pdf(x, mu, sig)
    if x >= cut - dr:
        return f1 * (1 + p1 + p1**2)
    fmax = pdf_max(x, mu, sig)
    return fmax


dx = 0.01
xspace = np.arange(0, 20, dx)


@np.vectorize #numba does not know trapezoid
def calculate_sigma(mu, sig, cut):
    y = pdf_repeated_meas(xspace, mu, sig, cut)
    mean = np.trapezoid(xspace * y, dx=dx)
    return np.trapezoid((xspace - mean) ** 2 * y, dx=dx) ** 0.5


def create_grids():
    if os.path.exists("./__pycache__/cached_grid_numba.npz"):
        fl = np.load("./__pycache__/cached_grid_numba.npz")
        return fl["out_78"], fl["out_84"], fl["mus"], fl["sigs"]
    # print("calculating grids")
    n = 50
    mus = np.linspace(5, 13, n)
    out_84 = []
    out_78 = []
    sigs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    for sig in sigs:
        out_84.append(np.array(calculate_sigma(mus, sig, 8.4)))
        out_78.append(np.array(calculate_sigma(mus, sig, 7.8)))

    out_78 = np.array(out_78)
    out_84 = np.array(out_84)
    os.makedirs("./__pycache__", exist_ok=True)
    np.savez(
        "./__pycache__/cached_grid_numba.npz",
        out_78=out_78,
        out_84=out_84,
        mus=mus,
        sigs=sigs,
    )
    return out_78, out_84, mus, sigs


out_78, out_84, mus, sigs = create_grids()


interp_84 = RegularGridInterpolator(
    (mus, sigs), out_84.T, bounds_error=False, fill_value=None
)
interp_78 = RegularGridInterpolator(
    (mus, sigs), out_78.T, bounds_error=False, fill_value=None
)


def compute_sigma_males(mu, sig_meas):
    return interp_84((mu, sig_meas))


def compute_sigma_females(mu, sig_meas):
    return interp_78((mu, sig_meas))


def test():
    x = 8.5
    sig = 0.4
    true = calculate_sigma(x, sig, 8.4)
    interp = compute_sigma_males(x, sig)
    # print(true, interp)
    assert np.isclose(true, interp, atol=0.01, rtol=0.01)
    true = calculate_sigma(x, sig, 7.8)
    interp = compute_sigma_females(x, sig)
    # print(true, interp)
    assert np.isclose(true, interp, atol=0.01, rtol=0.01)


if __name__ == "__main__":
    test()
