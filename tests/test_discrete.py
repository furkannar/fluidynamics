import math
import tempfile
import unittest
from pathlib import Path

import sympy as sp

from navier_stokes import NavierStokes3D, NavierStokesCurvilinear, t, x, y, z
from navier_stokes.export import save_equations


class TestDiscretize(unittest.TestCase):
    def setUp(self):
        self.ns = NavierStokes3D()
        self.u = self.ns.velocity[0]
        self.hx, self.hy = self.ns.spacing[x], self.ns.spacing[y]

    def at(self, dx=0, dy=0, dt=0):
        return self.u.subs({x: x + dx, y: y + dy, t: t + dt}, simultaneous=True)

    def test_central_first_and_second_derivative(self):
        h, u = self.hx, self.at
        self.assertEqual(sp.simplify(self.ns.discretize(sp.Derivative(self.u, x))
                                     - (u(h) - u(-h)) / (2 * h)), 0)
        self.assertEqual(sp.simplify(self.ns.discretize(sp.Derivative(self.u, (x, 2)))
                                     - (u(h) - 2 * u() + u(-h)) / h**2), 0)

    def test_mixed_derivative(self):
        hx, hy, u = self.hx, self.hy, self.at
        expected = (u(hx, hy) - u(hx, -hy) - u(-hx, hy) + u(-hx, -hy)) / (4 * hx * hy)
        self.assertEqual(sp.simplify(self.ns.discretize(sp.Derivative(self.u, x, y)) - expected), 0)

    def test_forward_euler_in_time(self):
        dt = sp.Symbol("Delta_t", positive=True)
        expected = (self.at(dt=dt) - self.u) / dt
        self.assertEqual(sp.simplify(self.ns.discretize(sp.Derivative(self.u, t), dt) - expected), 0)

    def test_only_time_derivatives_remain(self):
        for ns in (NavierStokes3D(incompressible=False),
                   NavierStokesCurvilinear("cylindrical", incompressible=False)):
            r = ns.discretize(ns.residual(simplify=False))
            for comp in r:
                self.assertTrue(all(d.variables == (t,) for d in comp.atoms(sp.Derivative)))
            energy = ns.discretize(ns.energy_residual(simplify=False), dt=sp.Symbol("Delta_t"))
            self.assertEqual(energy.atoms(sp.Derivative), set())

    def test_second_order_convergence(self):
        # Taylor-Green substituted into the discrete residual: e(h) ~ h^2
        mu = sp.Rational(1, 10)
        ns = NavierStokes3D(density=1, mu=mu, force=(0, 0, 0))
        F = sp.exp(-2 * mu * t)
        args = (x, y, z, t)
        exact = {"u": sp.sin(x) * sp.cos(y) * F, "v": -sp.cos(x) * sp.sin(y) * F, "w": 0,
                 "p": (sp.cos(2 * x) + sp.cos(2 * y)) / 4 * F**2}
        r = ns.discretize(ns.residual(simplify=False)[0])
        for name, e in exact.items():
            r = r.replace(sp.Function(name), sp.Lambda(args, e))
        h = sp.Symbol("h")
        f = sp.lambdify((*args, h), r.doit().subs({s: h for s in ns.spacing.values()}))
        e = [abs(f(0.3, 0.7, 0.1, 0.2, hh)) for hh in (0.1, 0.05, 0.025)]
        for coarse, fine in zip(e, e[1:]):
            self.assertAlmostEqual(math.log2(coarse / fine), 2.0, places=1)

    def test_save_discrete_equations(self):
        with tempfile.TemporaryDirectory() as d:
            save_equations(self.ns, d, discrete=True)
            tex = (Path(d) / "equations.tex").read_text(encoding="utf-8")
            self.assertIn("h_{x}", tex)
            self.assertNotIn(r"\frac{\partial}{\partial x}", tex)


if __name__ == "__main__":
    unittest.main()
