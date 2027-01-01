import unittest
import numpy as np
from scipy.integrate import trapezoid
from physics.delta import exact_energy, exact_wavefunction, required_jump, trial_jump, solve_well

class TestDelta(unittest.TestCase):
    def test_exact_normalization(self):
        x = np.linspace(-15,15,30001)
        psi = exact_wavefunction(x,1.2,0.8)
        self.assertAlmostEqual(trapezoid(psi**2,x),1.,places=5)

    def test_boundary_condition(self):
        for alpha,mass in [(0.5,0.75),(1.,1.),(2.5,1.3)]:
            self.assertAlmostEqual(trial_jump(exact_energy(alpha,mass),mass),
                                   required_jump(1.,alpha,mass),places=11)

    def test_well_area_and_norm(self):
        s=solve_well(1.3,0.17,0.9)
        self.assertAlmostEqual(np.sum(s.potential)*s.dx,-1.3,places=9)
        self.assertAlmostEqual(np.sum(s.psi**2)*s.dx,1.,places=9)
        self.assertLess(s.energy,0.)

    def test_convergence(self):
        wide=solve_well(1.,0.5)
        narrow=solve_well(1.,0.05)
        self.assertLess(abs(narrow.energy+0.5),abs(wide.energy+0.5))
        self.assertLess(abs(narrow.energy+0.5),0.04)
        exact=exact_wavefunction(narrow.x,1.)
        self.assertLess(np.sqrt(np.sum((narrow.psi-exact)**2)*narrow.dx),0.05)

    def test_invalid_inputs(self):
        for args in [(0,0.1),(1,0),(-1,0.1)]:
            with self.assertRaises(ValueError):
                solve_well(*args)
if __name__ == "__main__":
    unittest.main()
