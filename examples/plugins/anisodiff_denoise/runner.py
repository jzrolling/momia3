"""Perona-Malik anisotropic diffusion external plugin."""

from __future__ import annotations

import numpy as np


def _anisodiff_2d(
    img: np.ndarray,
    n_iter: int,
    kappa: float,
    gamma: float,
    option: str,
) -> np.ndarray:
    u = np.asarray(img, dtype=np.float32).copy()
    span = float(np.percentile(u, 99.5) - np.percentile(u, 0.5))
    k_eff = max(float(kappa) * (span if span > 1e-6 else 1.0), 1e-6)

    for _ in range(int(n_iter)):
        dn = np.zeros_like(u)
        ds = np.zeros_like(u)
        de = np.zeros_like(u)
        dw = np.zeros_like(u)

        dn[1:, :] = u[:-1, :] - u[1:, :]
        ds[:-1, :] = u[1:, :] - u[:-1, :]
        de[:, :-1] = u[:, 1:] - u[:, :-1]
        dw[:, 1:] = u[:, :-1] - u[:, 1:]

        if option == "exponential":
            cn = np.exp(-((dn / k_eff) ** 2))
            cs = np.exp(-((ds / k_eff) ** 2))
            ce = np.exp(-((de / k_eff) ** 2))
            cw = np.exp(-((dw / k_eff) ** 2))
        else:
            cn = 1.0 / (1.0 + (dn / k_eff) ** 2)
            cs = 1.0 / (1.0 + (ds / k_eff) ** 2)
            ce = 1.0 / (1.0 + (de / k_eff) ** 2)
            cw = 1.0 / (1.0 + (dw / k_eff) ** 2)

        u += float(gamma) * (cn * dn + cs * ds + ce * de + cw * dw)
    return u


def run(inputs, params, _ctx):
    arr = np.asarray(inputs["image"], dtype=np.float32)
    if arr.ndim == 2:
        out = _anisodiff_2d(arr, params.n_iter, params.kappa, params.gamma, params.option)
    elif arr.ndim == 3:
        out = np.stack(
            [_anisodiff_2d(arr[i], params.n_iter, params.kappa, params.gamma, params.option) for i in range(arr.shape[0])],
            axis=0,
        )
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")
    return {"image": out}
