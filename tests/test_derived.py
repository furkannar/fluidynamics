import unittest

import numpy as np
import sympy as sp

from navier_stokes import NavierStokes3D, NavierStokesCurvilinear, x, y
from tests.helpers import assert_all_zero, taylor_green


class TestDerived(unittest.TestCase):
    def test_rigid_rotation_vorticity(self):
        # omega = 2 Omega e_z in both systems
        Om = sp.Symbol("Omega")
        cart = NavierStokes3D(velocity=(-Om * y, Om * x, 0))
        assert_all_zero(self, cart.vorticity() - np.array([0, 0, 2 * Om], dtype=object))

        r = NavierStokesCurvilinear("cylindrical").coords[0]
        cyl = NavierStokesCurvilinear("cylindrical", velocity=(0, Om * r, 0))
        assert_all_zero(self, cyl.components(cyl.vorticity()) - np.array([0, 0, 2 * Om], dtype=object))

    def test_taylor_green_satisfies_pressure_poisson(self):
        mu = sp.Rational(1, 10)
        vel, p = taylor_green(1.5, mu)
        ns = NavierStokes3D(density=1.5, mu=mu, velocity=vel, pressure=p, force=(0, 0, 0))
        eq = ns.pressure_poisson()
        self.assertEqual(sp.simplify(eq.lhs - eq.rhs), 0)

    def test_dimensionless_numbers_for_air(self):
        ns = NavierStokes3D(density=1.2, mu=1.8e-5, c_v=718.0, R=287.0, k=0.026)
        n = ns.dimensionless_numbers(U=10.0, L=1.0, T_ref=300.0)
        self.assertAlmostEqual(float(n["Re"]), 1.2 * 10 / 1.8e-5)
        self.assertAlmostEqual(float(n["Pr"]), 1.8e-5 * (718 + 287) / 0.026)
        self.assertAlmostEqual(float(n["Ma"]), 10 / np.sqrt(1005 / 718 * 287 * 300))


if __name__ == "__main__":
    unittest.main()
