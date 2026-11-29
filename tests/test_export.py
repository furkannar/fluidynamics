import tempfile
import unittest
from pathlib import Path

import numpy as np
import sympy as sp

from navier_stokes import NavierStokes3D
from navier_stokes.export import evaluate_fields, save_equations, save_fields
from tests.helpers import taylor_green


class TestExport(unittest.TestCase):
    def setUp(self):
        self.mu = sp.Symbol("mu", positive=True)
        vel, p = taylor_green(1.0, self.mu)
        self.ns = NavierStokes3D(density=1.0, velocity=vel, pressure=p, force=(0, 0, 0))
        axis = np.linspace(0, 2 * np.pi, 9)
        self.axes = (axis, axis, np.linspace(0, 1, 3))

    def test_save_equations(self):
        with tempfile.TemporaryDirectory() as d:
            save_equations(NavierStokes3D(incompressible=False), d)
            tex = (Path(d) / "equations.tex").read_text(encoding="utf-8")
            self.assertIn(r"\section*{Equation of state}", tex)
            self.assertNotIn("True", tex)
            self.assertTrue((Path(d) / "equations.txt").stat().st_size > 0)

    def test_missing_parameter_raises(self):
        with self.assertRaises(ValueError):
            evaluate_fields(self.ns, self.axes)

    def test_save_fields(self):
        with tempfile.TemporaryDirectory() as d:
            fields, skipped = save_fields(self.ns, d, self.axes, params={self.mu: 0.1})
            self.assertEqual(skipped, ["T", "energy_residual"])
            with np.load(Path(d) / "fields.npz") as data:
                self.assertEqual(data["V_x"].shape, (9, 9, 3))
                self.assertLess(np.abs(data["momentum_residual_x"]).max(), 1e-12)
            self.assertTrue((Path(d) / "summary.csv").exists())
            self.assertEqual(len(list((Path(d) / "images").glob("*.png"))), len(fields))


if __name__ == "__main__":
    unittest.main()
