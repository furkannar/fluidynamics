import numpy as np
import sympy as sp

from navier_stokes import NavierStokes3D, x, y, t
from navier_stokes.export import save_equations, save_fields

if __name__ == "__main__":
    # Algebraic: the full compressible system (continuity, momentum, energy, ideal gas)
    save_equations(NavierStokes3D(incompressible=False), "outputs/compressible")
    # Discrete: second-order central differences in space, semi-discrete in time
    save_equations(NavierStokes3D(), "outputs/incompressible_discrete", discrete=True)

    # Numerical: Taylor-Green vortex, an exact incompressible solution
    rho, mu = 1000.0, 1.0e-3
    F = sp.exp(-2 * (mu / rho) * t)
    ns = NavierStokes3D(
        density=rho, mu=mu, force=(0, 0, 0),
        velocity=(sp.sin(x) * sp.cos(y) * F, -sp.cos(x) * sp.sin(y) * F, 0),
        pressure=rho / 4 * (sp.cos(2 * x) + sp.cos(2 * y)) * F**2,
    )
    save_equations(ns, "outputs/taylor_green")
    axis = np.linspace(0, 2 * np.pi, 33)
    _, skipped = save_fields(ns, "outputs/taylor_green", (axis, axis, np.linspace(0, 1, 3)))
    print("Saved outputs/ (skipped fields without a concrete expression:", skipped, ")")
