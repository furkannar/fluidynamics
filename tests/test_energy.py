import unittest

import numpy as np
import sympy as sp

from navier_stokes import NavierStokes3D, NavierStokesCurvilinear, t, x, y, z
from tests.helpers import assert_all_zero


def adiabatic_expansion(coords_velocity):
    r"""Uniform expansion of an ideal gas: $\rho = \rho_0 (1+t)^{-3}$,
    $T = T_0 (1+t)^{-3R/c_v}$, $p = \rho R T$; solves all four compressible equations.
    """
    rho0, T0 = sp.symbols("rho0 T0", positive=True)
    R, c_v = sp.symbols("R c_v", positive=True)
    rho = rho0 / (1 + t)**3
    T = T0 * (1 + t)**(-3 * R / c_v)
    return dict(velocity=coords_velocity, density=rho, temperature=T, pressure=rho * R * T,
                force=(0, 0, 0), incompressible=False)


class TestEnergy(unittest.TestCase):
    def test_couette_dissipation(self):
        # Phi = mu (du/dy)^2
        U, h = sp.symbols("U h", positive=True)
        ns = NavierStokes3D(velocity=(U * y / h, 0, 0))
        self.assertEqual(sp.simplify(ns.viscous_dissipation() - ns.mu * (U / h)**2), 0)

    def test_poiseuille_dissipation_cylindrical(self):
        # u_z = G/(4 mu)(R^2 - r^2) -> Phi = mu (du_z/dr)^2 = G^2 r^2 / (4 mu)
        G, Rp = sp.symbols("G R_p", positive=True)
        ns = NavierStokesCurvilinear("cylindrical")
        r = ns.coords[0]
        ns = NavierStokesCurvilinear("cylindrical", velocity=(0, 0, G / (4 * ns.mu) * (Rp**2 - r**2)))
        self.assertEqual(sp.simplify(ns.viscous_dissipation() - G**2 * r**2 / (4 * ns.mu)), 0)

    def test_dissipation_identity_matches_tensor_form(self):
        # compressible field: curvilinear identity vs explicit tau : grad V
        vel = (x**2 * y, y * z, x * z**2)
        cart = NavierStokes3D(velocity=vel, incompressible=False)
        curv = NavierStokesCurvilinear("cartesian", incompressible=False)
        sub = dict(zip((x, y, z), curv.coords))
        curv = NavierStokesCurvilinear("cartesian", velocity=[c.subs(sub) for c in vel],
                                       incompressible=False)
        diff = curv.viscous_dissipation() - cart.viscous_dissipation().subs(sub)
        self.assertEqual(sp.simplify(diff), 0)

    def test_steady_linear_conduction(self):
        T0, dT, L = sp.symbols("T0 dT L", positive=True)
        ns = NavierStokes3D(velocity=(0, 0, 0), pressure=0, temperature=T0 + dT * x / L)
        self.assertEqual(ns.energy_residual(), 0)

    def test_equation_of_state(self):
        ns = NavierStokes3D()
        self.assertEqual(ns.equation_of_state().rhs, ns.rho * ns.R * ns.T)

    def test_adiabatic_expansion_cartesian(self):
        ns = NavierStokes3D(**adiabatic_expansion([c / (1 + t) for c in (x, y, z)]))
        self.assertEqual(sp.simplify(ns.continuity()), 0)
        assert_all_zero(self, ns.residual())
        self.assertEqual(ns.energy_residual(), 0)
        eos = ns.equation_of_state()
        self.assertEqual(sp.simplify(eos.lhs - eos.rhs), 0)

    def test_adiabatic_expansion_spherical(self):
        r = NavierStokesCurvilinear("spherical").coords[0]
        ns = NavierStokesCurvilinear("spherical", **adiabatic_expansion((r / (1 + t), 0, 0)))
        self.assertEqual(sp.simplify(ns.continuity()), 0)
        assert_all_zero(self, ns.residual())
        self.assertEqual(ns.energy_residual(), 0)


if __name__ == "__main__":
    unittest.main()
