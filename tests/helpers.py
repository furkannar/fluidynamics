"""Shared fixtures and assertions for the test suite."""
import sympy as sp

from navier_stokes import t, x, y


def taylor_green(rho, mu):
    """Exact 2D Taylor-Green vortex: velocity (u, v, w) and pressure p."""
    F = sp.exp(-2 * (mu / rho) * t)
    vel = (sp.sin(x) * sp.cos(y) * F, -sp.cos(x) * sp.sin(y) * F, 0)
    p = rho / 4 * (sp.cos(2 * x) + sp.cos(2 * y)) * F**2
    return vel, p


def assert_all_zero(test, exprs):
    """Assert every expression simplifies to 0."""
    for e in exprs:
        test.assertEqual(sp.simplify(e), 0)
