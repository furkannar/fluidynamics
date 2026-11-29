import unittest

import numpy as np
import sympy as sp

from navier_stokes import NavierStokes3D, NavierStokesCurvilinear, t, x, y, z
from tests.helpers import assert_all_zero, taylor_green


class TestCurvilinear(unittest.TestCase):
    def test_cartesian_taylor_green(self):
        mu = sp.Rational(1, 10)
        ns = NavierStokesCurvilinear("cartesian", 3.0, 2.0, mu=mu)
        vel, p = taylor_green(ns.rho, mu)
        sub = dict(zip((x, y, z), ns.coords))
        ns = NavierStokesCurvilinear("cartesian", 3.0, 2.0, mu=mu,
                                     velocity=[sp.sympify(c).subs(sub) for c in vel],
                                     pressure=p.subs(sub), force=(0, 0, 0))
        assert_all_zero(self, ns.residual())

    def test_cylindrical_rigid_rotation(self):
        # V = Omega r e_theta, p = rho Omega^2 r^2 / 2
        Om = sp.Symbol("Omega")
        ns = NavierStokesCurvilinear("cylindrical", 1.0, 1.0)
        r = ns.coords[0]
        ns = NavierStokesCurvilinear("cylindrical", 1.0, 1.0, velocity=(0, Om * r, 0),
                                     pressure=ns.rho * Om**2 * r**2 / 2, force=(0, 0, 0))
        conv = ns.components(ns.convective_acceleration())
        self.assertEqual(sp.simplify(conv[0] + Om**2 * r), 0)  # centripetal
        assert_all_zero(self, ns.residual())

    def test_hagen_poiseuille(self):
        # u_z = G/(4 mu) (R^2 - r^2), p = -G z
        G, R = sp.symbols("G R", positive=True)
        ns = NavierStokesCurvilinear("cylindrical", 1.0, 1.0)
        r, _, cz = ns.coords
        ns = NavierStokesCurvilinear("cylindrical", 1.0, 1.0,
                                     velocity=(0, 0, G / (4 * ns.mu) * (R**2 - r**2)),
                                     pressure=-G * cz, force=(0, 0, 0))
        self.assertEqual(sp.simplify(ns.continuity()), 0)
        assert_all_zero(self, ns.residual())

    def test_spherical_rigid_rotation(self):
        # V = Omega r sin(theta) e_phi, p = rho Omega^2 r^2 sin^2(theta) / 2
        Om = sp.Symbol("Omega")
        ns = NavierStokesCurvilinear("spherical", 1.0, 1.0)
        r, th, _ = ns.coords
        ns = NavierStokesCurvilinear("spherical", 1.0, 1.0, velocity=(0, 0, Om * r * sp.sin(th)),
                                     pressure=ns.rho * Om**2 * (r * sp.sin(th))**2 / 2,
                                     force=(0, 0, 0))
        assert_all_zero(self, ns.residual())

    def test_spherical_compressible_uniform_expansion(self):
        rho0 = sp.Symbol("rho0", positive=True)
        r = NavierStokesCurvilinear("spherical").coords[0]
        ns = NavierStokesCurvilinear("spherical", velocity=(r / (1 + t), 0, 0),
                                     density=rho0 / (1 + t)**3, pressure=0, force=(0, 0, 0),
                                     incompressible=False)
        self.assertEqual(sp.simplify(ns.continuity()), 0)
        assert_all_zero(self, ns.residual())

    def test_general_viscous_term_matches_cartesian(self):
        # V = r^2 e_r (compressible): cylindrical gives 4 mu e_r,
        # Cartesian V = r (x, y, 0) must give 4 mu (x/r, y/r, 0)
        r = NavierStokesCurvilinear("cylindrical").coords[0]
        cyl = NavierStokesCurvilinear("cylindrical", velocity=(r**2, 0, 0), incompressible=False)
        visc_cyl = cyl.components(cyl.viscous_term())
        assert_all_zero(self, visc_cyl - np.array([4 * cyl.mu, 0, 0], dtype=object))

        rr = sp.sqrt(x**2 + y**2)
        cart = NavierStokes3D(velocity=(x * rr, y * rr, 0), incompressible=False)
        expected = np.array([4 * cart.mu * x / rr, 4 * cart.mu * y / rr, 0], dtype=object)
        assert_all_zero(self, cart.viscous_term() - expected)


if __name__ == "__main__":
    unittest.main()
