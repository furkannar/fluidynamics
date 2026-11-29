import unittest

import numpy as np
import sympy as sp

from navier_stokes import NavierStokes3D, t, x, y, z
from tests.helpers import assert_all_zero, taylor_green


class TestCartesian(unittest.TestCase):
    def test_convective_term_matches_index_form(self):
        ns = NavierStokes3D()
        u, v, w = ns.velocity
        expected_x = u * sp.diff(u, x) + v * sp.diff(u, y) + w * sp.diff(u, z)
        self.assertEqual(sp.simplify(ns.convective_acceleration()[0] - expected_x), 0)

    def test_time_derivative_is_nonzero(self):
        ns = NavierStokes3D()
        self.assertEqual(ns.time_derivative()[0], sp.diff(ns.velocity[0], t))

    def test_incompressible_viscous_term_is_mu_laplacian(self):
        ns = NavierStokes3D()
        u = ns.velocity[0]
        lap_u = sum(sp.diff(u, c, 2) for c in (x, y, z))
        self.assertEqual(sp.simplify(ns.viscous_term()[0] - ns.mu * lap_u), 0)

    def test_general_viscous_term(self):
        # div(tau) = mu lap(V) + mu/3 grad(div V) for constant mu
        ns = NavierStokes3D(incompressible=False)
        V, mu = ns.velocity, ns.mu
        div_v = sum(sp.diff(c, s) for c, s in zip(V, (x, y, z)))
        expected = [mu * sum(sp.diff(V[i], s, 2) for s in (x, y, z)) + mu / 3 * sp.diff(div_v, s_i)
                    for i, s_i in enumerate((x, y, z))]
        assert_all_zero(self, ns.viscous_term() - np.array(expected, dtype=object))

    def test_general_stress_is_symmetric(self):
        tau = NavierStokes3D(incompressible=False).shear_stress()
        assert_all_zero(self, (tau - tau.T).ravel())

    def test_couette_shear_stress(self):
        # u = U*y/h -> tau_xy = mu * U / h
        U, h = sp.symbols("U h", positive=True)
        ns = NavierStokes3D(1.0, 1.0, velocity=(U * y / h, 0, 0), pressure=0, force=(0, 0, 0))
        self.assertEqual(ns.shear_stress()[1, 0], ns.mu * U / h)
        self.assertTrue(np.all(ns.residual() == 0))

    def test_taylor_green_vortex_both_forms(self):
        mass, volume, mu = 3.0, 2.0, sp.Rational(1, 10)
        vel, p = taylor_green(mass / volume, mu)
        for incompressible in (True, False):
            ns = NavierStokes3D(mass, volume, mu=mu, velocity=vel, pressure=p, force=(0, 0, 0),
                                incompressible=incompressible)
            self.assertEqual(sp.simplify(ns.continuity()), 0)
            assert_all_zero(self, ns.residual())

    def test_compressible_uniform_expansion(self):
        # V = x/(1+t), rho = rho0/(1+t)^3: exact compressible solution with constant p
        rho0 = sp.Symbol("rho0", positive=True)
        ns = NavierStokes3D(velocity=[c / (1 + t) for c in (x, y, z)], density=rho0 / (1 + t)**3,
                            pressure=0, force=(0, 0, 0), incompressible=False)
        self.assertEqual(sp.simplify(ns.continuity()), 0)
        assert_all_zero(self, ns.residual())

    def test_compressible_continuity_form(self):
        ns = NavierStokes3D(incompressible=False)
        rho, (u, v, w) = ns.rho, ns.velocity
        expected = sp.diff(rho, t) + sp.diff(rho * u, x) + sp.diff(rho * v, y) + sp.diff(rho * w, z)
        self.assertEqual(sp.simplify(ns.continuity() - expected), 0)


if __name__ == "__main__":
    unittest.main()
