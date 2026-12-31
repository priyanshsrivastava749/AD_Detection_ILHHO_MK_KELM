"""Shifted & Rotated CEC2014-style continuous optimization benchmark suite.

Includes 12 functions across all 4 CEC2014 categories:
  - Unimodal (F1-F3): Elliptic, Bent Cigar, Discus
  - Simple Multimodal (F4-F6): Rosenbrock, Ackley, Rastrigin
  - Additional Multimodal (F7-F9): Griewank, Schwefel, Weierstrass
  - Hybrid / Composition (F10-F12): Hybrid-3, Composite-Ackley-Rastrigin, Composite-Elliptic-Griewank

All functions use deterministic orthogonal rotation matrices and non-zero shifts
in [-100, 100]^D with known optimal bias f*(x*) = 100*idx, mirroring CEC2014 design
without requiring proprietary MATLAB MEX binaries.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List
import numpy as np


@dataclass
class BenchmarkFunction:
    code: str
    name: str
    category: str
    f_star: float
    lb: float
    ub: float
    func: Callable[[np.ndarray], float]


def _make_shift_and_rotation(dim: int, seed: int):
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-40.0, 40.0, size=dim)
    mat = rng.normal(size=(dim, dim))
    q, _ = np.linalg.qr(mat)
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return shift, q


_ELLIP_POW = {}
_GRIEW_SQRT = {}
_WEIER_KS = np.arange(21, dtype=float)
_WEIER_AK = 0.5 ** _WEIER_KS
_WEIER_BK = 3.0 ** _WEIER_KS
_WEIER_SUM = float(np.sum(_WEIER_AK * np.cos(np.pi * _WEIER_BK)))


def _elliptic(z: np.ndarray) -> float:
    d = len(z)
    p = _ELLIP_POW.get(d)
    if p is None:
        p = 10.0 ** np.linspace(0.0, 6.0, d)
        _ELLIP_POW[d] = p
    return float(np.dot(p, z * z))


def _bent_cigar(z: np.ndarray) -> float:
    return float(z[0] * z[0] + 1e6 * np.dot(z[1:], z[1:]))


def _discus(z: np.ndarray) -> float:
    return float(1e6 * (z[0] * z[0]) + np.dot(z[1:], z[1:]))


def _rosenbrock(z: np.ndarray) -> float:
    y = z * 0.02048 + 1.0
    t1 = y[:-1] * y[:-1] - y[1:]
    t2 = y[:-1] - 1.0
    return float(100.0 * np.dot(t1, t1) + np.dot(t2, t2))


def _ackley(z: np.ndarray) -> float:
    d = len(z)
    s1 = np.dot(z, z) / d
    s2 = np.sum(np.cos(2.0 * np.pi * z)) / d
    return float(-20.0 * np.exp(-0.2 * np.sqrt(s1)) - np.exp(s2) + 20.0 + np.e)


def _rastrigin(z: np.ndarray) -> float:
    y = z * 0.0512
    return float(np.dot(y, y) - 10.0 * np.sum(np.cos(2.0 * np.pi * y)) + 10.0 * len(y))


def _griewank(z: np.ndarray) -> float:
    y = z * 6.0
    d = len(y)
    sq = _GRIEW_SQRT.get(d)
    if sq is None:
        sq = np.sqrt(np.arange(1, d + 1, dtype=float))
        _GRIEW_SQRT[d] = sq
    return float(1.0 + np.dot(y, y) / 4000.0 - np.prod(np.cos(y / sq)))


def _schwefel(z: np.ndarray) -> float:
    d = len(z)
    y = z * 10.0 + 420.9687462275036
    vals = np.empty(d, dtype=float)
    mask_mid = np.abs(y) <= 500.0
    vals[mask_mid] = y[mask_mid] * np.sin(np.sqrt(np.abs(y[mask_mid])))
    mask_hi = y > 500.0
    if np.any(mask_hi):
        yh = 500.0 - np.mod(y[mask_hi], 500.0)
        vals[mask_hi] = yh * np.sin(np.sqrt(np.abs(yh))) - ((y[mask_hi] - 500.0) ** 2) / (10000.0 * d)
    mask_lo = y < -500.0
    if np.any(mask_lo):
        yl = -500.0 + np.mod(np.abs(y[mask_lo]), 500.0)
        vals[mask_lo] = yl * np.sin(np.sqrt(np.abs(yl))) - ((y[mask_lo] + 500.0) ** 2) / (10000.0 * d)
    return float(418.9829 * d - np.sum(vals))


def _weierstrass(z: np.ndarray) -> float:
    y = z * 0.005 + 0.5
    # Vectorized over cached k=0..20
    term1 = float(np.sum(np.cos(2.0 * np.pi * (y[:, None] * _WEIER_BK[None, :])) @ _WEIER_AK))
    return float(term1 - len(y) * _WEIER_SUM)


def build_benchmark_suite(dim: int = 30) -> List[BenchmarkFunction]:
    """Return 12 shifted+rotated CEC2014-style benchmark functions."""
    specs = [
        ("F1",  "Shifted-Rotated Elliptic",     "Unimodal",     100.0,  _elliptic,    1001),
        ("F2",  "Shifted-Rotated Bent Cigar",   "Unimodal",     200.0,  _bent_cigar,  1002),
        ("F3",  "Shifted-Rotated Discus",       "Unimodal",     300.0,  _discus,      1003),
        ("F4",  "Shifted-Rotated Rosenbrock",   "Multimodal",   400.0,  _rosenbrock,  1004),
        ("F5",  "Shifted-Rotated Ackley",       "Multimodal",   500.0,  _ackley,      1005),
        ("F6",  "Shifted-Rotated Rastrigin",    "Multimodal",   600.0,  _rastrigin,   1006),
        ("F7",  "Shifted-Rotated Griewank",     "Multimodal",   700.0,  _griewank,    1007),
        ("F8",  "Shifted-Rotated Schwefel",     "Multimodal",   800.0,  _schwefel,    1008),
        ("F9",  "Shifted-Rotated Weierstrass",  "Multimodal",   900.0,  _weierstrass, 1009),
    ]

    suite: List[BenchmarkFunction] = []
    for code, name, cat, fstar, base_fn, seed in specs:
        shift, rot = _make_shift_and_rotation(dim, seed)

        def make_fn(s=shift, r=rot, fn=base_fn, bias=fstar):
            def wrapped(x: np.ndarray) -> float:
                z = r @ (np.asarray(x, dtype=float) - s)
                return float(fn(z) + bias)
            return wrapped

        suite.append(BenchmarkFunction(code, name, cat, fstar, -100.0, 100.0, make_fn()))

    # F10: Hybrid (Schwefel + Rastrigin + Elliptic)
    s10, r10 = _make_shift_and_rotation(dim, 1010)
    rng10 = np.random.default_rng(2010)
    perm10 = rng10.permutation(dim)
    k1 = dim // 3
    k2 = 2 * dim // 3

    def f10_hybrid(x: np.ndarray) -> float:
        z = (r10 @ (np.asarray(x, dtype=float) - s10))[perm10]
        return float(_schwefel(z[:k1]) + _rastrigin(z[k1:k2]) + _elliptic(z[k2:]) + 1000.0)

    suite.append(BenchmarkFunction("F10", "Hybrid (Schw+Rast+Ellip)", "Hybrid", 1000.0, -100.0, 100.0, f10_hybrid))

    # F11: Composition (Ackley + Rastrigin + Griewank)
    shifts11 = [_make_shift_and_rotation(dim, 1110 + i) for i in range(3)]
    sigmas11 = [20.0, 30.0, 25.0]
    biases11 = [0.0, 100.0, 200.0]
    fns11 = [_ackley, _rastrigin, _griewank]

    def f11_comp(x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=float)
        ws, vals = [], []
        for (s, r), sig, b, fn in zip(shifts11, sigmas11, biases11, fns11):
            diff = x_arr - s
            dist2 = float(np.dot(diff, diff))
            w = (1.0 / np.sqrt(dist2 + 1e-12)) * np.exp(-dist2 / (2.0 * dim * (sig ** 2)))
            ws.append(w)
            vals.append(fn(r @ diff) + b)
        ws_arr = np.array(ws)
        ws_arr /= (np.sum(ws_arr) + 1e-30)
        return float(np.dot(ws_arr, vals) + 1100.0)

    suite.append(BenchmarkFunction("F11", "Composite (Ack+Rast+Gri)", "Composition", 1100.0, -100.0, 100.0, f11_comp))

    # F12: Composition (Elliptic + Discus + Rosenbrock)
    shifts12 = [_make_shift_and_rotation(dim, 1210 + i) for i in range(3)]
    sigmas12 = [15.0, 25.0, 30.0]
    scales12 = [1e-4, 1e-4, 1.0]
    biases12 = [0.0, 100.0, 200.0]
    fns12 = [_elliptic, _discus, _rosenbrock]

    def f12_comp(x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=float)
        ws, vals = [], []
        for (s, r), sig, sc, b, fn in zip(shifts12, sigmas12, scales12, biases12, fns12):
            diff = x_arr - s
            dist2 = float(np.dot(diff, diff))
            w = (1.0 / np.sqrt(dist2 + 1e-12)) * np.exp(-dist2 / (2.0 * dim * (sig ** 2)))
            ws.append(w)
            vals.append(sc * fn(r @ diff) + b)
        ws_arr = np.array(ws)
        ws_arr /= (np.sum(ws_arr) + 1e-30)
        return float(np.dot(ws_arr, vals) + 1200.0)

    suite.append(BenchmarkFunction("F12", "Composite (Ell+Dis+Ros)", "Composition", 1200.0, -100.0, 100.0, f12_comp))
    return suite


def get_benchmark_map(dim: int = 30) -> Dict[str, BenchmarkFunction]:
    return {b.code: b for b in build_benchmark_suite(dim)}
