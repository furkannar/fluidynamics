# fluidynamics

Symbolic 3D Navier–Stokes equations for a Newtonian fluid, built with SymPy. The package
assembles the governing equations in Cartesian or orthogonal curvilinear coordinates,
checks exact solutions through their residuals, writes the equations out in
finite-difference form, and exports everything to LaTeX, text, `.npz`, `.csv` and PNG.

## Equations

Momentum:

$$
\rho \left( \frac{\partial \mathbf{V}}{\partial t} + (\mathbf{V} \cdot \nabla) \mathbf{V} \right)
= -\nabla p + \nabla \cdot \mathbb{\tau} + \mathbf{f}
$$

Newtonian stress:

$$
\mathbb{\tau} =
\begin{cases}
\mu \nabla \mathbf{V} & \text{incompressible} \\
\mu \left( \nabla \mathbf{V} + \nabla \mathbf{V}^{T} \right) - \frac{2}{3} \mu (\nabla \cdot \mathbf{V}) \mathbf{I} & \text{general}
\end{cases}
$$

Continuity:

$$
\nabla \cdot \mathbf{V} = 0 \quad \text{(incompressible)}, \qquad
\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{V}) = 0 \quad \text{(general)}
$$

Energy and the ideal-gas equation of state close the compressible system $(\rho, \mathbf{V}, p, T)$:

$$
\rho c_v \left( \frac{\partial T}{\partial t} + \mathbf{V} \cdot \nabla T \right)
= -p \nabla \cdot \mathbf{V} + \nabla \cdot (k \nabla T) + \Phi, \qquad
\Phi = \mathbb{\tau} : \nabla \mathbf{V}, \qquad p = \rho R T
$$

Derived quantities:

- vorticity: $\mathbb{\omega} = \nabla \times \mathbf{V}$
- pressure Poisson equation: $\nabla^2 p = \nabla \cdot \mathbf{f} - \rho \nabla \cdot \left[ (\mathbf{V} \cdot \nabla) \mathbf{V} \right]$
- dimensionless numbers: $\mathrm{Re} = \rho U L / \mu$, $\mathrm{Pr} = \mu c_p / k$, $\mathrm{Ma} = U / \sqrt{\gamma R T_\text{ref}}$

### Curvilinear coordinates

In cylindrical $(r, \theta, z)$ and spherical $(r, \theta, \phi)$ coordinates, `sympy.vector`
supplies the scale factors. The tensor terms are rewritten with vector identities that hold
in any orthogonal system (constant $\mu$):

$$
(\mathbf{V} \cdot \nabla) \mathbf{V} = \nabla \left( \tfrac{1}{2} |\mathbf{V}|^2 \right) - \mathbf{V} \times (\nabla \times \mathbf{V}),
\qquad
\nabla \cdot \mathbb{\tau} = \tfrac{4}{3} \mu \nabla (\nabla \cdot \mathbf{V}) - \mu \nabla \times \nabla \times \mathbf{V}
$$

### Discrete form

`discretize` replaces each spatial derivative with a centered finite difference on a grid with
spacing $h_q$. The truncation error is $\mathcal{O}(h^2)$:

$$
\frac{\partial f}{\partial q} \approx \frac{f(q + h_q) - f(q - h_q)}{2 h_q}, \qquad
\frac{\partial^2 f}{\partial q^2} \approx \frac{f(q + h_q) - 2 f(q) + f(q - h_q)}{h_q^2}, \qquad
\frac{\partial^2 f}{\partial x \partial y} \approx \frac{f_{++} - f_{+-} - f_{-+} + f_{--}}{4 h_x h_y}
$$

By default $\partial / \partial t$ is kept, which gives the semi-discrete system
$\frac{d \mathbf{u}_h}{dt} = \mathbf{F}_h(\mathbf{u}_h)$. With `dt` given, time uses forward
Euler: $\frac{f(t + \Delta t) - f(t)}{\Delta t}$.

## Installation

Requires Python 3.10+ with SymPy, NumPy and Matplotlib (developed with Python 3.14,
SymPy 1.14, NumPy 2.5, Matplotlib 3.11):

```bash
pip install sympy numpy matplotlib
```

## Usage

```python
import sympy as sp
from navier_stokes import NavierStokes3D, NavierStokesCurvilinear, x, y, t

# Generic fields u(x, y, z, t), p(x, y, z, t), ...; compressible with energy equation
ns = NavierStokes3D(incompressible=False)
ns.equations()          # three momentum equations as sympy.Eq
ns.continuity()         # d(rho)/dt + div(rho V)
ns.energy_equation()
ns.equation_of_state()  # p = rho R T

# Check an exact solution: the residual vanishes (Taylor-Green vortex)
rho, mu = 1000.0, 1.0e-3
F = sp.exp(-2 * (mu / rho) * t)
tg = NavierStokes3D(
    density=rho, mu=mu, force=(0, 0, 0),
    velocity=(sp.sin(x) * sp.cos(y) * F, -sp.cos(x) * sp.sin(y) * F, 0),
    pressure=rho / 4 * (sp.cos(2 * x) + sp.cos(2 * y)) * F**2,
)
tg.residual()           # [0, 0, 0]

# Finite-difference form
NavierStokes3D().discretize(NavierStokes3D().continuity())
# (u(x + h_x, ...) - u(x - h_x, ...)) / (2 h_x) + ...

# Cylindrical coordinates
cyl = NavierStokesCurvilinear("cylindrical")
cyl.continuity()        # (1/r) d(r u_r)/dr + (1/r) d(u_theta)/d(theta) + d(u_z)/dz
```

Density $\rho$ is `density` when given, otherwise the constant $m / V$ when `mass` and `volume`
are given, otherwise a generic field $\rho(x, y, z, t)$.

### Export

```python
import numpy as np
from navier_stokes.export import save_equations, save_fields

save_equations(ns, "outputs/compressible")                       # equations.tex, equations.txt
save_equations(NavierStokes3D(), "outputs/discrete", discrete=True)

axis = np.linspace(0, 2 * np.pi, 33)
save_fields(tg, "outputs/taylor_green", (axis, axis, np.linspace(0, 1, 3)))
```

`save_fields` evaluates velocity, vorticity, pressure, density, temperature and the residuals
on the grid and writes:

- `fields.npz`: coordinate grids and 3D arrays
- `fields.csv`: one row per grid point
- `summary.csv`: min, max, mean, max $|\cdot|$ and RMS per field
- `images/<field>.png`: the middle slice along the third axis

Fields that still contain unspecified functions (for example a generic $T$) are skipped and
listed in the returned value.

`python main.py` writes the compressible system, the discrete incompressible system and the
Taylor-Green fields to `outputs/`.

## Project layout

```
navier_stokes/
    base.py         symbols, density, coordinate-independent equations, discretize()
    cartesian.py    NavierStokes3D: numpy arrays and explicit tensors
    curvilinear.py  NavierStokesCurvilinear: sympy.vector cartesian/cylindrical/spherical
    export.py       equations to LaTeX/text, fields to .npz/.csv/PNG
tests/              unittest suite
main.py             example outputs
```

## Tests

```bash
python -m unittest
```

The suite checks:

- exact solutions (Taylor–Green vortex, Couette and Hagen–Poiseuille flow, rigid rotation,
  uniform compressible expansion) give zero residuals
- the tensor terms agree with their index forms
- the cylindrical and spherical operators
- the energy equation
- the export files
- the finite-difference stencils, including an observed convergence order
  $p = \log_2(e_{2h} / e_h) \approx 2$

## Roadmap

- 2D MAC staggered-grid projection solver, verified with manufactured solutions
