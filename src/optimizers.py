"""Meta-heuristic optimization algorithms.

Implemented algorithms (strict shared FE budget):
  - HHO      : Original Harris Hawks Optimization (Heidari et al., 2019; Eqs. 6-18)
  - IHHO     : HHO + Iterative Mapping (IM) (ablation: IM=1, LEO=0)
  - LHHO     : HHO + Local Escaping Operator (LEO) (ablation: IM=0, LEO=1)
  - ILHHO    : Proposed base algorithm from Sheng et al. (2024) (IM=1, LEO=1)
  - ILHHO_PP : Improved Adaptive ILHHO++ (IM + Cosine Escape Energy + Stagnation-Aware
               LEO + Elite-Guided Quasi-Opposition-Based Learning)
  - PSO      : Particle Swarm Optimization (classical)
  - GWO      : Grey Wolf Optimizer (classical)
  - WOA      : Whale Optimization Algorithm (classical)
  - SCA      : Sine Cosine Algorithm (classical)
  - MFO      : Moth-Flame Optimization (classical)
"""

from dataclasses import dataclass, field
from typing import Callable, List, Tuple
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import gamma as sp_gamma


@dataclass
class OptResult:
    best_x: np.ndarray
    best_f: float
    convergence: List[float] = field(default_factory=list)
    diversity: List[float] = field(default_factory=list)
    exploration_pct: List[float] = field(default_factory=list)
    exploitation_pct: List[float] = field(default_factory=list)
    fes_used: int = 0


_LEVY_BETA_DEFAULT = 1.5
_LEVY_SIGMA_DEFAULT = (
    (sp_gamma(1.0 + _LEVY_BETA_DEFAULT) * np.sin(np.pi * _LEVY_BETA_DEFAULT / 2.0))
    / (sp_gamma((1.0 + _LEVY_BETA_DEFAULT) / 2.0) * _LEVY_BETA_DEFAULT * (2.0 ** ((_LEVY_BETA_DEFAULT - 1.0) / 2.0)))
) ** (1.0 / _LEVY_BETA_DEFAULT)


def _levy_flight(dim: int, rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    if beta == _LEVY_BETA_DEFAULT:
        sigma = _LEVY_SIGMA_DEFAULT
    else:
        num = sp_gamma(1.0 + beta) * np.sin(np.pi * beta / 2.0)
        den = sp_gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
        sigma = (num / den) ** (1.0 / beta)
    u = rng.normal(0.0, 1.0, size=dim)
    v = rng.normal(0.0, 1.0, size=dim)
    return 0.01 * (u * sigma) / (np.abs(v) ** (1.0 / beta) + 1e-12)


def _iterative_map_init(pop_size: int, dim: int, lb: float, ub: float, rng: np.random.Generator) -> np.ndarray:
    """Eq. 19: X_{i+1} = sin(b * pi / X_i), scaled from [-1, 1] into [lb, ub]."""
    pop = np.empty((pop_size, dim), dtype=float)
    b = rng.uniform(0.2, 0.9, size=dim)
    x_curr = rng.uniform(0.1, 0.9, size=dim)
    for i in range(pop_size):
        safe = np.where(np.abs(x_curr) < 1e-6, 0.123456, x_curr)
        x_next = np.sin(b * np.pi / safe)
        pop[i] = lb + ((x_next + 1.0) * 0.5) * (ub - lb)
        x_curr = np.where(np.abs(x_next) < 1e-6, rng.uniform(0.1, 0.9, size=dim), x_next)
    return np.clip(pop, lb, ub)


def _pop_diversity(pop: np.ndarray) -> float:
    med = np.median(pop, axis=0)
    return float(np.mean(np.abs(pop - med)))


def _finalize_balance(result: OptResult) -> OptResult:
    if not result.diversity:
        return result
    d_arr = np.asarray(result.diversity, dtype=float)
    d_max = float(np.max(d_arr)) if np.max(d_arr) > 0 else 1.0
    exp_pct = (d_arr / d_max) * 100.0
    explt_pct = (np.abs(d_arr - d_max) / d_max) * 100.0
    result.exploration_pct = exp_pct.tolist()
    result.exploitation_pct = explt_pct.tolist()
    return result


def _leo_candidate(
    pop: np.ndarray,
    best_x: np.ndarray,
    lb: float,
    ub: float,
    fes: int,
    max_fes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Eqs. 20-28: Local Escaping Operator (LEO)."""
    n_pop, dim = pop.shape
    D = cdist(pop, pop, metric="euclidean")
    S = np.mean(D, axis=1)
    xd_b = pop[int(np.argmin(S))]
    xd_w = pop[int(np.argmax(S))]
    x_m = np.mean(pop, axis=0)

    scale = max(1.0 - fes / max(max_fes, 1), 1e-3)
    x_l1 = (best_x - x_m) * rng.normal(0.0, scale, size=dim) + best_x
    x_h1 = (best_x - xd_b) * rng.normal(0.0, scale, size=dim) + best_x
    x_h2 = (best_x - xd_w) * rng.normal(0.0, scale, size=dim) + best_x
    x_min = np.min(pop, axis=0)
    x_max = np.max(pop, axis=0)
    x_r = rng.random(dim) * (x_max - x_min) + x_min
    R = (x_h1 - x_h2) * rng.normal(0.0, scale, size=dim)
    r = float(rng.random())
    if r < 0.5:
        x_l = R + x_r * (1.0 - r) + x_l1 * r
    else:
        x_l = R + x_r * (1.0 - r) + best_x * r
    return np.clip(x_l, lb, ub)


def _run_hho_family(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    lb: float = -100.0,
    ub: float = 100.0,
    pop_size: int = 30,
    max_fes: int = 12000,
    use_im: bool = False,
    use_leo: bool = False,
    improved: bool = False,
    seed: int = 42,
) -> OptResult:
    """Unified runner for HHO, IHHO, LHHO, ILHHO, and ILHHO++."""
    rng = np.random.default_rng(seed)
    if use_im:
        pop = _iterative_map_init(pop_size, dim, lb, ub, rng)
    else:
        pop = rng.uniform(lb, ub, size=(pop_size, dim))

    fit = np.empty(pop_size, dtype=float)
    fes = 0
    for i in range(pop_size):
        fit[i] = float(obj_func(pop[i]))
        fes += 1

    best_idx = int(np.argmin(fit))
    best_x = pop[best_idx].copy()
    best_f = float(fit[best_idx])

    res = OptResult(best_x=best_x.copy(), best_f=best_f)
    res.convergence.append(best_f)
    res.diversity.append(_pop_diversity(pop))

    stall = 0
    midpoint = 0.5 * (lb + ub)

    while fes < max_fes:
        prev_best = best_f
        x_m = np.mean(pop, axis=0)
        progress = min(fes / max(max_fes, 1), 1.0)
        for i in range(pop_size):
            if fes >= max_fes:
                break
            e0 = 2.0 * rng.random() - 1.0
            if improved:
                # Nonlinear cosine-adaptive escape energy (stronger mid-search exploration)
                e = 2.0 * e0 * (np.cos(0.5 * np.pi * progress) ** 1.2)
            else:
                e = 2.0 * e0 * (1.0 - progress)

            abs_e = abs(e)
            if abs_e >= 1.0:
                q = rng.random()
                if q >= 0.5:
                    r_idx = int(rng.integers(0, pop_size))
                    x_rand = pop[r_idx]
                    x_new = x_rand - rng.random() * np.abs(x_rand - 2.0 * rng.random() * pop[i])
                else:
                    x_new = (best_x - x_m) - rng.random() * (lb + rng.random() * (ub - lb))
                x_new = np.clip(x_new, lb, ub)
                f_new = float(obj_func(x_new))
                fes += 1
                if f_new < fit[i] or not improved:
                    pop[i] = x_new
                    fit[i] = f_new
            else:
                r = rng.random()
                j_jump = 2.0 * (1.0 - rng.random())
                if r >= 0.5 and abs_e >= 0.5:
                    x_new = (best_x - pop[i]) - e * np.abs(j_jump * best_x - pop[i])
                    x_new = np.clip(x_new, lb, ub)
                    f_new = float(obj_func(x_new))
                    fes += 1
                    if f_new < fit[i] or not improved:
                        pop[i] = x_new
                        fit[i] = f_new
                elif r >= 0.5 and abs_e < 0.5:
                    x_new = best_x - e * np.abs(best_x - pop[i])
                    x_new = np.clip(x_new, lb, ub)
                    f_new = float(obj_func(x_new))
                    fes += 1
                    if f_new < fit[i] or not improved:
                        pop[i] = x_new
                        fit[i] = f_new
                else:
                    base_target = pop[i] if abs_e >= 0.5 else x_m
                    y_cand = np.clip(best_x - e * np.abs(j_jump * best_x - base_target), lb, ub)
                    f_y = float(obj_func(y_cand))
                    fes += 1
                    if f_y < fit[i]:
                        pop[i] = y_cand
                        fit[i] = f_y
                    elif fes < max_fes:
                        s_vec = rng.random(dim)
                        z_cand = np.clip(y_cand + s_vec * _levy_flight(dim, rng), lb, ub)
                        f_z = float(obj_func(z_cand))
                        fes += 1
                        if f_z < fit[i]:
                            pop[i] = z_cand
                            fit[i] = f_z

            if fit[i] < best_f:
                best_f = float(fit[i])
                best_x = pop[i].copy()

        # LEO phase (Fig. 1: rand < 0.66 in base ILHHO; stagnation-adaptive in ILHHO++)
        if use_leo and fes < max_fes:
            p_leo = min(0.85, 0.55 + 0.06 * stall) if improved else 0.66
            if rng.random() < p_leo:
                x_l = _leo_candidate(pop, best_x, lb, ub, fes, max_fes, rng)
                f_l = float(obj_func(x_l))
                fes += 1
                worst_idx = int(np.argmax(fit))
                if f_l < fit[worst_idx]:
                    pop[worst_idx] = x_l
                    fit[worst_idx] = f_l
                    if f_l < best_f:
                        best_f = f_l
                        best_x = x_l.copy()

        # Elite-guided Quasi-Opposition-Based Learning (ILHHO++ only, when stagnating)
        if improved and stall >= 2 and fes < max_fes:
            n_qobl = max(1, pop_size // 10)
            worst_order = np.argsort(fit)[-n_qobl:]
            for idx in worst_order:
                if fes >= max_fes:
                    break
                x_opp = (lb + ub) - pop[idx]
                lo = np.minimum(midpoint, x_opp)
                hi = np.maximum(midpoint, x_opp)
                x_qo = np.clip(rng.uniform(lo, hi), lb, ub)
                f_qo = float(obj_func(x_qo))
                fes += 1
                if f_qo < fit[idx]:
                    pop[idx] = x_qo
                    fit[idx] = f_qo
                    if f_qo < best_f:
                        best_f = f_qo
                        best_x = x_qo.copy()

        if best_f < prev_best - 1e-12:
            stall = 0
        else:
            stall += 1

        res.convergence.append(best_f)
        res.diversity.append(_pop_diversity(pop))

    res.best_x = best_x
    res.best_f = best_f
    res.fes_used = fes
    return _finalize_balance(res)


def optimize_hho(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    return _run_hho_family(obj, dim, lb, ub, pop_size, max_fes, use_im=False, use_leo=False, improved=False, seed=seed)


def optimize_ihho(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    return _run_hho_family(obj, dim, lb, ub, pop_size, max_fes, use_im=True, use_leo=False, improved=False, seed=seed)


def optimize_lhho(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    return _run_hho_family(obj, dim, lb, ub, pop_size, max_fes, use_im=False, use_leo=True, improved=False, seed=seed)


def optimize_ilhho(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    return _run_hho_family(obj, dim, lb, ub, pop_size, max_fes, use_im=True, use_leo=True, improved=False, seed=seed)


def optimize_ilhho_pp(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    return _run_hho_family(obj, dim, lb, ub, pop_size, max_fes, use_im=True, use_leo=True, improved=True, seed=seed)


def optimize_pso(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    vmax = 0.2 * (ub - lb)
    vel = rng.uniform(-vmax, vmax, size=(pop_size, dim))
    fit = np.array([float(obj(p)) for p in pos])
    fes = pop_size
    pbest = pos.copy()
    pbest_f = fit.copy()
    g_idx = int(np.argmin(fit))
    gbest = pos[g_idx].copy()
    gbest_f = float(fit[g_idx])
    res = OptResult(gbest.copy(), gbest_f, [gbest_f], [_pop_diversity(pos)])
    c1, c2 = 2.0, 2.0
    while fes < max_fes:
        w = 0.9 - 0.5 * min(fes / max(max_fes, 1), 1.0)
        for i in range(pop_size):
            if fes >= max_fes:
                break
            r1, r2 = rng.random(dim), rng.random(dim)
            vel[i] = np.clip(w * vel[i] + c1 * r1 * (pbest[i] - pos[i]) + c2 * r2 * (gbest - pos[i]), -vmax, vmax)
            pos[i] = np.clip(pos[i] + vel[i], lb, ub)
            f = float(obj(pos[i]))
            fes += 1
            if f < pbest_f[i]:
                pbest_f[i] = f
                pbest[i] = pos[i].copy()
                if f < gbest_f:
                    gbest_f = f
                    gbest = pos[i].copy()
        res.convergence.append(gbest_f)
        res.diversity.append(_pop_diversity(pos))
    res.best_x, res.best_f, res.fes_used = gbest, gbest_f, fes
    return _finalize_balance(res)


def optimize_gwo(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([float(obj(p)) for p in pos])
    fes = pop_size
    order = np.argsort(fit)
    alpha, beta, delta = pos[order[0]].copy(), pos[order[1]].copy(), pos[order[2]].copy()
    alpha_f = float(fit[order[0]])
    beta_f = float(fit[order[1]])
    delta_f = float(fit[order[2]])
    res = OptResult(alpha.copy(), alpha_f, [alpha_f], [_pop_diversity(pos)])
    while fes < max_fes:
        a = 2.0 * (1.0 - min(fes / max(max_fes, 1), 1.0))
        for i in range(pop_size):
            if fes >= max_fes:
                break
            A1, C1 = 2 * a * rng.random(dim) - a, 2 * rng.random(dim)
            A2, C2 = 2 * a * rng.random(dim) - a, 2 * rng.random(dim)
            A3, C3 = 2 * a * rng.random(dim) - a, 2 * rng.random(dim)
            X1 = alpha - A1 * np.abs(C1 * alpha - pos[i])
            X2 = beta - A2 * np.abs(C2 * beta - pos[i])
            X3 = delta - A3 * np.abs(C3 * delta - pos[i])
            pos[i] = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
            f = float(obj(pos[i]))
            fes += 1
            if f < alpha_f:
                delta_f, delta = beta_f, beta.copy()
                beta_f, beta = alpha_f, alpha.copy()
                alpha_f, alpha = f, pos[i].copy()
            elif f < beta_f:
                delta_f, delta = beta_f, beta.copy()
                beta_f, beta = f, pos[i].copy()
            elif f < delta_f:
                delta_f, delta = f, pos[i].copy()
        res.convergence.append(alpha_f)
        res.diversity.append(_pop_diversity(pos))
    res.best_x, res.best_f, res.fes_used = alpha, alpha_f, fes
    return _finalize_balance(res)


def optimize_woa(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([float(obj(p)) for p in pos])
    fes = pop_size
    g_idx = int(np.argmin(fit))
    best_x, best_f = pos[g_idx].copy(), float(fit[g_idx])
    res = OptResult(best_x.copy(), best_f, [best_f], [_pop_diversity(pos)])
    while fes < max_fes:
        progress = min(fes / max(max_fes, 1), 1.0)
        a = 2.0 * (1.0 - progress)
        a2 = -1.0 - progress
        for i in range(pop_size):
            if fes >= max_fes:
                break
            r1, r2 = rng.random(dim), rng.random(dim)
            A = 2.0 * a * r1 - a
            C = 2.0 * r2
            l = (a2 - 1.0) * rng.random() + 1.0
            p = rng.random()
            if p < 0.5:
                if np.linalg.norm(A) / np.sqrt(dim) < 1.0:
                    x_new = best_x - A * np.abs(C * best_x - pos[i])
                else:
                    x_rand = pos[int(rng.integers(0, pop_size))]
                    x_new = x_rand - A * np.abs(C * x_rand - pos[i])
            else:
                x_new = np.abs(best_x - pos[i]) * np.exp(l) * np.cos(2.0 * np.pi * l) + best_x
            pos[i] = np.clip(x_new, lb, ub)
            f = float(obj(pos[i]))
            fes += 1
            if f < best_f:
                best_f = f
                best_x = pos[i].copy()
        res.convergence.append(best_f)
        res.diversity.append(_pop_diversity(pos))
    res.best_x, res.best_f, res.fes_used = best_x, best_f, fes
    return _finalize_balance(res)


def optimize_sca(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([float(obj(p)) for p in pos])
    fes = pop_size
    g_idx = int(np.argmin(fit))
    best_x, best_f = pos[g_idx].copy(), float(fit[g_idx])
    res = OptResult(best_x.copy(), best_f, [best_f], [_pop_diversity(pos)])
    while fes < max_fes:
        r1 = 2.0 * (1.0 - min(fes / max(max_fes, 1), 1.0))
        for i in range(pop_size):
            if fes >= max_fes:
                break
            r2 = 2.0 * np.pi * rng.random(dim)
            r3 = 2.0 * rng.random(dim)
            r4 = rng.random(dim)
            sin_step = pos[i] + r1 * np.sin(r2) * np.abs(r3 * best_x - pos[i])
            cos_step = pos[i] + r1 * np.cos(r2) * np.abs(r3 * best_x - pos[i])
            pos[i] = np.clip(np.where(r4 < 0.5, sin_step, cos_step), lb, ub)
            f = float(obj(pos[i]))
            fes += 1
            if f < best_f:
                best_f = f
                best_x = pos[i].copy()
        res.convergence.append(best_f)
        res.diversity.append(_pop_diversity(pos))
    res.best_x, res.best_f, res.fes_used = best_x, best_f, fes
    return _finalize_balance(res)


def optimize_mfo(obj, dim, lb=-100.0, ub=100.0, pop_size=30, max_fes=12000, seed=42) -> OptResult:
    rng = np.random.default_rng(seed)
    moths = rng.uniform(lb, ub, size=(pop_size, dim))
    fit = np.array([float(obj(p)) for p in moths])
    fes = pop_size
    order = np.argsort(fit)
    flames = moths[order].copy()
    flames_f = fit[order].copy()
    best_x, best_f = flames[0].copy(), float(flames_f[0])
    res = OptResult(best_x.copy(), best_f, [best_f], [_pop_diversity(moths)])
    while fes < max_fes:
        progress = min(fes / max(max_fes, 1), 1.0)
        flame_no = max(1, int(round(pop_size - progress * (pop_size - 1))))
        a = -1.0 - progress
        for i in range(pop_size):
            if fes >= max_fes:
                break
            f_idx = i if i < flame_no else flame_no - 1
            t = (a - 1.0) * rng.random(dim) + 1.0
            dist = np.abs(flames[f_idx] - moths[i])
            moths[i] = np.clip(dist * np.exp(t) * np.cos(2.0 * np.pi * t) + flames[f_idx], lb, ub)
            fit[i] = float(obj(moths[i]))
            fes += 1
        comb_x = np.vstack([flames, moths])
        comb_f = np.concatenate([flames_f, fit])
        idx = np.argsort(comb_f)[:pop_size]
        flames, flames_f = comb_x[idx], comb_f[idx]
        if flames_f[0] < best_f:
            best_f = float(flames_f[0])
            best_x = flames[0].copy()
        res.convergence.append(best_f)
        res.diversity.append(_pop_diversity(moths))
    res.best_x, res.best_f, res.fes_used = best_x, best_f, fes
    return _finalize_balance(res)


OPTIMIZERS = {
    "HHO": optimize_hho,
    "IHHO": optimize_ihho,
    "LHHO": optimize_lhho,
    "ILHHO": optimize_ilhho,
    "ILHHO++": optimize_ilhho_pp,
    "PSO": optimize_pso,
    "GWO": optimize_gwo,
    "WOA": optimize_woa,
    "SCA": optimize_sca,
    "MFO": optimize_mfo,
}
