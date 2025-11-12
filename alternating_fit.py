#!/usr/bin/env python3
"""
alternating_fit.py

Performs an alternating fit to recover (theta, M, X) when the CSV lacks t:
 - start with an initial parameter estimate
 - project each observed (x,y) to the model curve (find t_i that minimizes distance)
 - re-fit parameters given those t_i (minimize L1)
 - repeat until convergence

This implementation uses only numpy and matplotlib (no SciPy). It uses a dense
t-grid + local golden-section search for projection.

Run:
    python alternating_fit.py xy_data.csv

Outputs: printed parameters, L1 on uniform grid, and saved plot `fit_curve_refined.png`.
"""
import sys
import os
import math
import numpy as np
import matplotlib.pyplot as plt


def read_xy(path):
    arr = np.genfromtxt(path, delimiter=',', skip_header=1)
    if arr.ndim == 1:
        raise RuntimeError('CSV appears 1D')
    if arr.shape[1] < 2:
        raise RuntimeError('CSV must have at least two columns x,y')
    x = arr[:,0]
    y = arr[:,1]
    return x, y


def model_xy(t, theta, M, X):
    t = np.asarray(t)
    exp_term = np.exp(M * np.abs(t)) * np.sin(0.3 * t)
    xhat = t * math.cos(theta) - exp_term * math.sin(theta) + X
    yhat = 42.0 + t * math.sin(theta) + exp_term * math.cos(theta)
    return xhat, yhat


def l1_objective(params, t, x_obs, y_obs):
    theta, M, X = params
    xh, yh = model_xy(t, theta, M, X)
    return float(np.sum(np.abs(xh - x_obs) + np.abs(yh - y_obs)))


def fit_params_for_t(t, x_obs, y_obs, rng_seed=1234, n_random=3000):
    np.random.seed(rng_seed)
    b_theta = (math.radians(1e-6), math.radians(50.0))
    b_M = (-0.05, 0.05)
    b_X = (1e-6, 100.0)
    thetas = np.random.uniform(b_theta[0], b_theta[1], size=n_random)
    Ms = np.random.uniform(b_M[0], b_M[1], size=n_random)
    Xs = np.random.uniform(b_X[0], b_X[1], size=n_random)
    best_obj = float('inf')
    best_p = None
    for i in range(n_random):
        p = (thetas[i], Ms[i], Xs[i])
        obj = l1_objective(p, t, x_obs, y_obs)
        if obj < best_obj:
            best_obj = obj
            best_p = p

    # local coordinate descent refinement
    p = np.array(best_p)
    steps = np.array([math.radians(0.5), 0.002, 0.2])
    tol = np.array([math.radians(1e-5), 1e-6, 1e-6])
    it = 0
    while it < 2000 and np.any(steps > tol):
        improved = False
        for i in range(3):
            for sgn in (1, -1):
                cand = p.copy()
                cand[i] += sgn * steps[i]
                # bounds
                if cand[0] <= b_theta[0] or cand[0] >= b_theta[1]:
                    continue
                cand[1] = max(b_M[0], min(b_M[1], cand[1]))
                cand[2] = max(b_X[0], min(b_X[1], cand[2]))
                obj = l1_objective(cand, t, x_obs, y_obs)
                if obj + 1e-12 < best_obj:
                    best_obj = obj
                    p = cand
                    improved = True
        if not improved:
            steps *= 0.5
        it += 1
    return tuple(p.tolist()), best_obj


def golden_search(f, a, b, tol=1e-5, maxiter=50):
    gr = (math.sqrt(5) - 1) / 2
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = f(c)
    fd = f(d)
    it = 0
    while abs(b - a) > tol and it < maxiter:
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + gr * (b - a)
            fd = f(d)
        it += 1
    return (a + b) / 2


def project_points_to_curve(x_obs, y_obs, theta, M, X, tmin=6.0, tmax=60.0, gridN=2000):
    # coarse grid
    tgrid = np.linspace(tmin, tmax, gridN)
    xg, yg = model_xy(tgrid, theta, M, X)
    t_proj = np.empty(len(x_obs))
    for i, (xi, yi) in enumerate(zip(x_obs, y_obs)):
        d2 = (xg - xi)**2 + (yg - yi)**2
        idx = int(np.argmin(d2))
        # local bracket for refinement
        i0 = max(0, idx - 2)
        i1 = min(gridN - 1, idx + 2)
        a = tgrid[i0]
        b = tgrid[i1]
        def fobj(tq):
            xh, yh = model_xy(tq, theta, M, X)
            return (xh - xi)**2 + (yh - yi)**2
        t_best = golden_search(fobj, a, b, tol=1e-6, maxiter=40)
        t_proj[i] = float(t_best)
    return t_proj


def main():
    if len(sys.argv) < 2:
        print('Usage: python alternating_fit.py xy_data.csv')
        return
    path = sys.argv[1]
    x_obs, y_obs = read_xy(path)
    n = len(x_obs)

    # initial t: chord-length parameterization
    dx = np.diff(x_obs)
    dy = np.diff(y_obs)
    chord = np.concatenate(([0.0], np.cumsum(np.sqrt(dx*dx + dy*dy))))
    if chord[-1] == 0:
        t_init = np.linspace(6.1, 59.9, n)
    else:
        t_init = 6.0 + (chord - chord.min()) / (chord.max() - chord.min()) * (60.0 - 6.0)

    # initial fit using t_init
    print('Initial fit (using chord-length t) ...')
    p0, obj0 = fit_params_for_t(t_init, x_obs, y_obs, rng_seed=123)
    print('start params:', p0, 'obj', obj0)

    theta, M, X = p0

    # alternating iterations
    for it in range(4):
        print(f'Alternation iter {it+1}')
        # project points to current curve
        t_proj = project_points_to_curve(x_obs, y_obs, theta, M, X, gridN=2000)
        # sort projected t and reorder points accordingly to keep curve monotonic
        order = np.argsort(t_proj)
        t_proj_sorted = t_proj[order]
        x_sorted = x_obs[order]
        y_sorted = y_obs[order]
        # fit params on these t_proj_sorted
        p_new, obj_new = fit_params_for_t(t_proj_sorted, x_sorted, y_sorted, rng_seed=7, n_random=2000)
        print('refined params:', p_new, 'obj', obj_new)
        theta, M, X = p_new

    # final evaluation: L1 on uniform grid
    t_uniform = np.linspace(6.0, 60.0, 1000)
    # interpolate observed points (use sorted projection ordering)
    # ensure we have sorted arrays from last projection
    x_interp = np.interp(t_uniform, t_proj_sorted, x_sorted)
    y_interp = np.interp(t_uniform, t_proj_sorted, y_sorted)
    xhat_u, yhat_u = model_xy(t_uniform, theta, M, X)
    l1_uniform = float(np.sum(np.abs(xhat_u - x_interp) + np.abs(yhat_u - y_interp)))

    print('\n=== Final params (alternating fit) ===')
    print('theta (deg) =', theta * 180.0 / math.pi)
    print('theta (rad) =', theta)
    print('M =', M)
    print('X =', X)
    print('L1_uniform (N=1000) =', l1_uniform)

    # save refined plot
    xhat_plot, yhat_plot = model_xy(t_uniform, theta, M, X)
    plt.figure(figsize=(8,6))
    plt.plot(x_obs, y_obs, 'o', ms=3, label='observed')
    plt.plot(xhat_plot, yhat_plot, '-', lw=1.5, label='predicted (refined)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    outpng = os.path.join(os.path.dirname(path), 'fit_curve_refined.png')
    plt.savefig(outpng, dpi=150)
    print('Saved refined plot to', outpng)

    # print LaTeX-ready
    formula = "\\left(t\\cos({theta:.8f}) - e^{{{M:.8f}|t|}}\\sin(0.3t)\\sin({theta:.8f}) + {X:.8f}, 42 + t\\sin({theta:.8f}) + e^{{{M:.8f}|t|}}\\sin(0.3t)\\cos({theta:.8f})\\right)".format(theta=theta, M=M, X=X)
    print('\nLaTeX:', formula)


if __name__ == '__main__':
    main()
