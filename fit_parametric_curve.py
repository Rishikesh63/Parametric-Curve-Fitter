#!/usr/bin/env python3
"""
fit_parametric_curve.py

A lightweight fitter that reads a CSV `xy_data.csv` and fits the parameters
(theta, M, X) for the model:

 x = t*cos(theta) - exp(M*|t|)*sin(0.3 t)*sin(theta) + X
 y = 42 + t*sin(theta) + exp(M*|t|)*sin(0.3 t)*cos(theta)

Minimizes L1: sum(|xhat-x| + |yhat-y|) across data points.

This implementation uses only numpy (no SciPy) and does:
 - flexible CSV reading (3 cols t,x,y or 2 cols x,y)
 - random sampling (global exploration)
 - local coordinate-descent style refinement

Usage:
    python fit_parametric_curve.py path/to/xy_data.csv

Outputs: best-fit theta (deg & rad), M, X, L1 objective, and a LaTeX-ready expression.

"""
import sys
import os
import math
import numpy as np

# ---------------- CSV reading ----------------

def read_csv_flexible(path):
    # Try to read with numpy; handle header or not.
    try:
        with open(path, 'r', encoding='utf-8') as f:
            first = f.readline()
            f.seek(0)
            # check if header line contains non-numeric letters 't' or 'x' or 'y'
            header = False
            if any(c.isalpha() for c in first):
                header = True
    except Exception as e:
        raise RuntimeError(f"Error opening file: {e}")

    if header:
        try:
            data = np.genfromtxt(path, delimiter=',', names=True, dtype=float)
            names = data.dtype.names
            ln = [n.lower() for n in names]
            if {'t','x','y'}.issubset(set(ln)):
                t = data[names[ln.index('t')]]
                x = data[names[ln.index('x')]]
                y = data[names[ln.index('y')]]
                return np.asarray(t), np.asarray(x), np.asarray(y)
            # fallback: if 3 columns present, map them
            if len(names) >= 3:
                arr = np.column_stack([data[n] for n in names])
                return arr[:,0], arr[:,1], arr[:,2]
        except Exception:
            pass

    # no header or fallback
    arr = np.genfromtxt(path, delimiter=',')
    if arr.ndim == 1:
        # single row or single column
        raise ValueError('CSV parsing produced 1D array — check file format')
    cols = arr.shape[1]
    if cols == 3:
        return arr[:,0], arr[:,1], arr[:,2]
    if cols == 2:
        # guess: if first column in 6..60 treat as t,x; else treat as x,y and produce t linspace
        a0 = arr[:,0]
        if a0.min() >= 6.0 and a0.max() <= 60.0:
            raise ValueError('CSV seems to have only t and x but missing y — supply t,x,y or x,y.')
        else:
            x = arr[:,0]
            y = arr[:,1]
            t = np.linspace(6.1, 59.9, len(x))
            print('Note: CSV had 2 columns — interpreted as x,y and generated t in (6,60).')
            return t, x, y
    raise ValueError('CSV must have 2 or 3 columns (t,x,y or x,y)')

# ---------------- model and objective ----------------

def model_xy(t, theta, M, X):
    # theta in radians, t array
    t = np.asarray(t)
    t_abs = np.abs(t)
    exp_term = np.exp(M * t_abs) * np.sin(0.3 * t)
    xhat = t * math.cos(theta) - exp_term * math.sin(theta) + X
    yhat = 42.0 + t * math.sin(theta) + exp_term * math.cos(theta)
    return xhat, yhat

def l1_objective(params, t, x_obs, y_obs):
    theta, M, X = params
    xhat, yhat = model_xy(t, theta, M, X)
    return float(np.sum(np.abs(xhat - x_obs) + np.abs(yhat - y_obs)))

# ---------------- local refinement: coordinate descent ----------------

def refine_coordinate_descent(p0, t, x_obs, y_obs, bounds, max_iters=1000):
    # p0 = [theta,M,X]
    p = np.array(p0, dtype=float)
    steps = np.array([math.radians(1.0), 0.005, 0.5])  # initial step sizes: 1deg, 0.005, 0.5
    tol = np.array([math.radians(1e-4), 1e-6, 1e-6])
    best_obj = l1_objective(p, t, x_obs, y_obs)
    it = 0
    while it < max_iters and np.any(steps > tol):
        improved = False
        for i in range(len(p)):
            for sign in (+1, -1):
                candidate = p.copy()
                candidate[i] += sign * steps[i]
                # enforce bounds
                low, high = bounds[i]
                candidate[i] = max(low, min(high, candidate[i]))
                obj = l1_objective(candidate, t, x_obs, y_obs)
                if obj + 1e-12 < best_obj:
                    p = candidate
                    best_obj = obj
                    improved = True
        if not improved:
            steps = steps * 0.5
        it += 1
    return p, best_obj

# ---------------- global random search + local refine ----------------

def fit_params(t, x_obs, y_obs, rng_seed=12345):
    np.random.seed(rng_seed)
    # bounds: theta rad in (0deg,50deg), M in (-0.05,0.05), X in (0,100)
    b_theta = (math.radians(1e-4), math.radians(50.0))
    b_M = (-0.05, 0.05)
    b_X = (1e-6, 100.0)
    bounds = (b_theta, b_M, b_X)

    # random search parameters
    N_random = 3000
    best_obj = float('inf')
    best_p = None

    # sample uniformly in bounds
    thetas = np.random.uniform(b_theta[0], b_theta[1], size=N_random)
    Ms = np.random.uniform(b_M[0], b_M[1], size=N_random)
    Xs = np.random.uniform(b_X[0], b_X[1], size=N_random)

    for i in range(N_random):
        p = (thetas[i], Ms[i], Xs[i])
        obj = l1_objective(p, t, x_obs, y_obs)
        if obj < best_obj:
            best_obj = obj
            best_p = p
    # keep top K candidates for local refinement
    K = 12
    try:
        scores = [l1_objective((thetas[i], Ms[i], Xs[i]), t, x_obs, y_obs) for i in range(N_random)]
        idx_sorted = np.argsort(scores)[:K]
        candidates = [(thetas[i], Ms[i], Xs[i]) for i in idx_sorted]
    except Exception:
        # fallback: pick a few random candidates if scoring fails for any reason
        candidates = [(thetas[i], Ms[i], Xs[i]) for i in np.random.choice(range(N_random), size=min(K, N_random), replace=False)]

    # ensure we have at least one starting best_p
    if best_p is None and len(candidates) > 0:
        best_p = candidates[0]
        best_obj = l1_objective(best_p, t, x_obs, y_obs)

    # refine each candidate
    for cand in candidates:
        p_refined, obj_refined = refine_coordinate_descent(cand, t, x_obs, y_obs, bounds)
        if obj_refined < best_obj:
            best_obj = obj_refined
            best_p = tuple(p_refined)

    return best_p, best_obj, bounds

# ---------------- main ----------------

def main():
    if len(sys.argv) < 2:
        print('Usage: python fit_parametric_curve.py path/to/xy_data.csv')
        sys.exit(1)
    path = sys.argv[1]
    if not os.path.exists(path):
        print(f'File not found: {path}')
        sys.exit(1)

    t, x_obs, y_obs = read_csv_flexible(path)
    # filter t range
    mask = (t > 6.0) & (t < 60.0)
    t = t[mask]
    x_obs = x_obs[mask]
    y_obs = y_obs[mask]

    print(f'Read {len(t)} points (t in (6,60))')

    best_p, best_obj, bounds = fit_params(t, x_obs, y_obs)
    theta_rad, M_hat, X_hat = best_p
    theta_deg = theta_rad * 180.0 / math.pi

    print('\n=== Best fit parameters ===')
    print(f'theta = {theta_deg:.8f} degrees (rad = {theta_rad:.10f})')
    print(f'M     = {M_hat:.10f}')
    print(f'X     = {X_hat:.8f}')

    # compute L1 on observed sample (safe to NaNs/infs)
    xhat_obs, yhat_obs = model_xy(t, theta_rad, M_hat, X_hat)
    # detect non-finite entries
    nbad = int(np.sum(~np.isfinite(xhat_obs))) + int(np.sum(~np.isfinite(yhat_obs))) + int(np.sum(~np.isfinite(x_obs))) + int(np.sum(~np.isfinite(y_obs)))
    if nbad > 0:
        print(f'Warning: detected non-finite values in data/model (count ~ {nbad}). Computing L1 with NaNs ignored.')
    l1_obs = float(np.nansum(np.abs(np.nan_to_num(xhat_obs) - np.nan_to_num(x_obs)) + np.abs(np.nan_to_num(yhat_obs) - np.nan_to_num(y_obs))))
    print(f'Objective (L1 sum) on observed t (NaNs ignored) = {l1_obs:.8f}')

    # compute L1 on a uniform t-grid in (6,60) (assignment may expect uniform sampling)
    try:
        # ensure t and observations are sorted by t for interpolation
        order = np.argsort(t)
        t_sorted = t[order]
        x_sorted = x_obs[order]
        y_sorted = y_obs[order]
        t_uniform = np.linspace(6.0001, 59.9999, 1000)
        x_interp = np.interp(t_uniform, t_sorted, x_sorted)
        y_interp = np.interp(t_uniform, t_sorted, y_sorted)
        xhat_u, yhat_u = model_xy(t_uniform, theta_rad, M_hat, X_hat)
        l1_uniform = float(np.nansum(np.abs(xhat_u - x_interp) + np.abs(yhat_u - y_interp)))
        print(f'Objective (L1 sum) on uniform t-grid (N=1000) = {l1_uniform:.8f}')
    except Exception as e:
        print('Failed to compute L1 on uniform grid:', e)

    formula_tex = ("\\left(t\\cos({theta:.8f}) - e^{{{M:.8f}|t|}}\\sin(0.3t)\\sin({theta:.8f}) + {X:.8f},"
                   " 42 + t\\sin({theta:.8f}) + e^{{{M:.8f}|t|}}\\sin(0.3t)\\cos({theta:.8f})\\right)")
    formula_tex = formula_tex.format(theta=theta_rad, M=M_hat, X=X_hat)

    print('\nLaTeX-ready submission (theta in radians):')
    print(formula_tex)

    # try to plot (optional)
    try:
        import matplotlib.pyplot as plt
        xhat, yhat = xhat_obs, yhat_obs
        plt.figure(figsize=(7,5))
        plt.plot(x_obs, y_obs, 'o', ms=4, label='observed')
        plt.plot(xhat, yhat, '-', lw=1.2, label='predicted')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True)
        outpng = os.path.join(os.path.dirname(path), 'fit_curve.png')
        plt.savefig(outpng, dpi=150)
        print(f'Plot saved to: {outpng}')
    except Exception as e:
        print('Skipping plot (matplotlib not available or failed):', e)

if __name__ == '__main__':
    main()
