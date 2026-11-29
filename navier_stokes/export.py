r"""Saving equations and evaluated fields to files for algebraic and numerical analysis.

- ``save_equations``: ``equations.tex`` (compilable LaTeX) and ``equations.txt`` (pretty print),
  optionally in finite-difference form
- ``evaluate_fields``: lambdified fields on a grid $(q_1, q_2, q_3)$ at time $t$
- ``save_fields``: ``fields.npz``, ``fields.csv``, ``summary.csv`` and one PNG slice per field
"""
import csv
from pathlib import Path

import numpy as np
import sympy as sp
from matplotlib.figure import Figure
from sympy.core.function import AppliedUndef

from .base import t

_TEX_HEADER = r"""\documentclass{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath}
\usepackage{breqn}
\begin{document}
"""


def _sections(ns):
    """Governing equations relevant to the flow regime, as (title, [Eq]) pairs."""
    sections = [("Momentum", ns.equations()),
                ("Continuity", [sp.Eq(ns.continuity(), 0, evaluate=False)]),
                ("Energy", [ns.energy_equation()])]
    if ns.incompressible:
        sections.append(("Pressure Poisson", [ns.pressure_poisson()]))
    else:
        sections.append(("Equation of state", [ns.equation_of_state()]))
    return sections


def save_equations(ns, directory, discrete=False, dt=None):
    r"""Write the governing equations of ``ns`` to ``equations.tex`` and ``equations.txt``.

    ``discrete``: write the finite-difference form instead (see ``NavierStokesBase.discretize``),
    semi-discrete in time unless ``dt`` = $\Delta t$ is given.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sections = _sections(ns)
    if discrete:
        sections = [(title, [ns.discretize(eq, dt) for eq in eqs]) for title, eqs in sections]

    tex = [_TEX_HEADER]
    txt = []
    for title, eqs in sections:
        tex.append(f"\\section*{{{title}}}\n")
        txt.append(f"{title}\n{'=' * len(title)}\n")
        for eq in eqs:
            tex.append(f"\\begin{{dmath*}}\n{sp.latex(eq)}\n\\end{{dmath*}}\n")
            txt.append(sp.pretty(eq, wrap_line=False) + "\n\n")
    tex.append("\\end{document}\n")

    (directory / "equations.tex").write_text("".join(tex), encoding="utf-8")
    (directory / "equations.txt").write_text("".join(txt), encoding="utf-8")


def _symbolic_fields(ns):
    r"""Named scalar expressions: $\mathbf{V}$, $p$, $T$, $\rho$, $\boldsymbol{\omega}$ and residuals."""
    q = ns.coord_names
    fields = {}
    for name, vec in (("V", ns.velocity), ("omega", ns.vorticity()),
                      ("momentum_residual", ns.lhs() - ns.rhs())):
        for qi, comp in zip(q, ns.components(vec)):
            fields[f"{name}_{qi}"] = comp
    fields.update(p=ns.p, T=ns.T, rho=ns.rho, continuity=ns.continuity(),
                  energy_residual=ns.energy_lhs() - ns.energy_rhs())
    return fields


def evaluate_fields(ns, axes, time=0.0, params=None):
    r"""Evaluate the fields of ``ns`` on the grid spanned by three 1D ``axes`` at $t$ = ``time``.

    ``params`` maps remaining symbols (e.g. $\mu$) to numbers. Fields still containing
    unspecified functions (e.g. a generic $T(x, y, z, t)$) are skipped and listed in the
    second return value.
    """
    params = params or {}
    grid = np.meshgrid(*axes, indexing="ij")
    variables = (*ns.coords, t)
    fields, skipped = {}, []
    for name, expr in _symbolic_fields(ns).items():
        expr = sp.sympify(expr).subs(params)
        if expr.atoms(AppliedUndef):
            skipped.append(name)
            continue
        unknown = expr.free_symbols - set(variables)
        if unknown:
            raise ValueError(f"{name}: no value given for {sorted(map(str, unknown))}")
        f = sp.lambdify(variables, expr, modules="numpy")
        fields[name] = np.broadcast_to(np.asarray(f(*grid, time), dtype=float), grid[0].shape)
    return fields, skipped


def save_fields(ns, directory, axes, time=0.0, params=None):
    r"""Evaluate fields (see ``evaluate_fields``) and write them for numerical analysis.

    - ``fields.npz``: coordinate grids and every field as 3D arrays
    - ``fields.csv``: one row per grid point
    - ``summary.csv``: min, max, mean, max $|\cdot|$ and RMS per field
    - ``images/<field>.png``: the field on the middle slice of the third axis
    """
    directory = Path(directory)
    (directory / "images").mkdir(parents=True, exist_ok=True)
    q = ns.coord_names
    fields, skipped = evaluate_fields(ns, axes, time, params)
    grid = dict(zip(q, np.meshgrid(*axes, indexing="ij")))

    np.savez(directory / "fields.npz", t=time, **grid, **fields)

    columns = {**grid, **fields}
    with open(directory / "fields.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        writer.writerows(np.column_stack([a.ravel() for a in columns.values()]))

    with open(directory / "summary.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["field", "min", "max", "mean", "max_abs", "rms"])
        for name, a in fields.items():
            writer.writerow([name, a.min(), a.max(), a.mean(), np.abs(a).max(),
                             np.sqrt(np.mean(a**2))])

    k = len(axes[2]) // 2
    extent = [axes[0][0], axes[0][-1], axes[1][0], axes[1][-1]]
    for name, a in fields.items():
        fig = Figure(figsize=(5, 4), layout="constrained")
        ax = fig.subplots()
        im = ax.imshow(a[:, :, k].T, origin="lower", extent=extent, aspect="auto", cmap="viridis")
        fig.colorbar(im, ax=ax)
        ax.set(xlabel=q[0], ylabel=q[1], title=f"{name}  ({q[2]} = {axes[2][k]:.3g}, t = {time:.3g})")
        fig.savefig(directory / "images" / f"{name}.png", dpi=120)

    return fields, skipped
