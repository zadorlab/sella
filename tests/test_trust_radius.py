"""Trust radius behavior when energy differences lose precision."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from sella import Sella


class _RoundedBondEnergy(Calculator):
    """Harmonic bond with analytic forces and energies rounded to 0.1 meV."""

    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms=None, properties=('energy',),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        r = atoms.positions[1] - atoms.positions[0]
        d = np.linalg.norm(r)
        g = (d - 0.74) * r / d
        self.results = {
            'energy': round(0.5 * (d - 0.74)**2, 4),
            'forces': np.array([g, -g]),
        }


def _optimizer(delta, order=0, internal=True, cell=False):
    atoms = Atoms('H2', positions=[[0., 0., 0.], [0.76, 0., 0.]],
                  cell=[6., 6., 6.], pbc=cell, calculator=_RoundedBondEnergy())
    return Sella(atoms, order=order, internal=internal, delta0=delta,
                 optimize_cell=cell, logfile=None)


def test_rounded_energy_does_not_pin_minimum_radius():
    opt = _optimizer(1e-4)
    assert opt.run(fmax=1e-5, steps=50)
    assert opt.atoms.get_distance(0, 1) == pytest.approx(0.74, abs=1e-5)
    assert opt.pes.neval == opt.nsteps + 1


@pytest.mark.parametrize('kwargs, ratio', [
    ({'order': 1}, 1.),
    ({'internal': False}, 1.),
    ({'cell': True}, 1.),
    ({'delta': 0.01}, 1.),
    ({}, 0.5),
    ({}, None),
])
def test_shrink_when_force_fallback_does_not_apply(kwargs, ratio):
    opt = _optimizer(**{'delta': 0.0005, **kwargs})
    opt.pes._force_ratio = ratio
    step = np.full(opt.pes.dim, opt.delta)
    before = opt.delta
    opt._update_trust_radius(-2., step, before)
    assert opt.delta == pytest.approx(before * opt.sigma_dec)
    assert opt.rho == -2.
