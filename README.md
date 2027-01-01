# Quantum Delta Lab

An interactive computational quantum mechanics lab. The first experiment makes
the derivative discontinuity at an attractive Dirac delta potential visible,
rather than treating it as an abstract boundary-condition trick.

![Ground-state wavefunctions and derivatives](assets/delta-limit.png)

## Run locally

Python 3.10+ is recommended.

```sh
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Experiment 01: from smooth to singular

The well has half-width ε, depth α/(2ε), and signed area −α. As ε shrinks,
the finite-well ground state approaches the normalized delta bound state
ψ(x) = √κ exp(−κ|x|), κ = mα/ℏ², E = −mα²/(2ℏ²).

- **Smooth to singular:** compare the numerical ground state to the exact exponential.
- **Boundary condition:** inspect each one-sided derivative and concentrated curvature.
- **Solve for energy:** guess negative energies and check the slope-jump residual; compare
  numerical versus analytical energies across a sequence of widths.

The key equation follows by integrating the Schrödinger equation around the origin:

```math
\psi'(0^+)-\psi'(0^-)=-\frac{2m\alpha}{\hbar^2}\psi(0).
```

For trial functions normalized to ψ(0)=1, the residual is
−2√(−2mE)/ℏ + 2mα/ℏ², which is zero for exactly one negative energy.

## Numerical method and limitations

The Python solver approximates the kinetic operator with centered second
differences, then diagonalizes the tridiagonal Hamiltonian with SciPy's
`eigh_tridiagonal`. Dirichlet boundaries truncate the infinite line far from
the well. The well is averaged over each mesh cell, ensuring the integrated
potential stays −α rather than jumping as its edges cross grid points.
The eigenvector is normalized using Δx, and its arbitrary global sign is fixed
at the origin. The grid resolves both the well and the decay length.

Finite width is physical approximation error; the mesh and box introduce
separate numerical errors. In the app, changing the grid resolution while
holding ε fixed helps distinguish these effects. The finite-well wavefunction
has a continuous first derivative; the exact delta wavefunction is continuous
but its first derivative is discontinuous at 0. The exact second derivative
includes a delta distribution.

## Validation

```sh
python -m unittest discover -s tests -v
```

Tests cover analytic normalization, slope matching, numerical normalization,
cell-integrated potential, and convergence to the exact delta result.

## Next experiments

- Finite-difference convergence diagnostics and mesh refinement
- Double delta potentials and symmetric/antisymmetric states
- Reflection and transmission from a repulsive delta
- Time-dependent wave packets

This is a learning project inspired by Quantum Mechanics I; it is not intended
as a black-box numerical package. The analytical result is an independent
check on the numerical model.
