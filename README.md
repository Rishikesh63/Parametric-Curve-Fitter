# Parametric curve fit

Model:

\[
x = t\cos(\theta) - e^{M|t|}\sin(0.3t)\sin(\theta) + X
\]
\[
y = 42 + t\sin(\theta) + e^{M|t|}\sin(0.3t)\cos(\theta)
\]

Unknowns and bounds:

- theta: 0° < θ < 50°
- M: -0.05 < M < 0.05
- X: 0 < X < 100

Files included:

- `fit_parametric_curve.py` — fitter that accepts `t,x,y` or `x,y` input and minimizes L1.
- `alternating_fit.py` — helper used when `xy_data.csv` contains only `x,y` (reconstructs parameterization then fits).
- `xy_data.csv` — input data.
- `fit_curve_refined.png` — diagnostic plot from the last run.

Usage (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib
```

If your `xy_data.csv` has three columns (`t,x,y`) run:

```powershell
python .\fit_parametric_curve.py .\xy_data.csv
```

If `xy_data.csv` has only two columns (`x,y`) run the alternating procedure:

```powershell
python .\alternating_fit.py .\xy_data.csv
```

Output:

- Console: fitted parameters and the L1 objective.
- `fit_curve.png` or `fit_curve_refined.png`: diagnostic plot.

Final fitted parameters (from the last run):

- theta = 29.82228999064995° (rad = 0.5204971508213906)
- M = 0.029870255659508207
- X = 54.80385700456596

LaTeX-ready parametric expression (theta in radians):

\(\left(t\cos(0.52049715)-e^{0.02987026|t|}\sin(0.3t)\sin(0.52049715)+54.80385700,\ 42+t\sin(0.52049715)+e^{0.02987026|t|}\sin(0.3t)\cos(0.52049715)\right)\)

Academic integrity: cite any external libraries you used.

That's all you need for the assignment: code, data, final numbers, and the LaTeX expression.

