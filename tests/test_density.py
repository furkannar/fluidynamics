import unittest

import sympy as sp

from navier_stokes import NavierStokes3D, t, x, y, z


class TestDensity(unittest.TestCase):
    def test_mass_over_volume(self):
        self.assertAlmostEqual(NavierStokes3D(mass=2.0, volume=0.5).rho, 4.0)

    def test_default_is_field(self):
        self.assertEqual(NavierStokes3D().rho, sp.Function("rho")(x, y, z, t))

    def test_explicit_field(self):
        rho = 1 + x**2 * sp.exp(-t)
        self.assertEqual(NavierStokes3D(density=rho).rho, rho)


if __name__ == "__main__":
    unittest.main()
