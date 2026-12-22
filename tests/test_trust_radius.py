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


@pytest.mark.parametrize("internal", [False, True])
def test_rounded_energy_does_not_pin_minimum_radius(internal):
    opt = _optimizer(1e-4, internal=internal)
    assert opt.run(fmax=1e-5, steps=50)
    assert opt.atoms.get_distance(0, 1) == pytest.approx(0.74, abs=1e-5)
    assert opt.pes.neval == opt.nsteps + 1


@pytest.mark.parametrize('kwargs, ratio', [
    ({'order': 1}, 1.),
    ({'cell': True}, 1.),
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


@pytest.mark.parametrize("internal", [False, True])
def test_tiny_energy_change_can_recover_above_old_limit(internal):
    delta = 0.0012
    opt = _optimizer(delta, internal=internal)
    # The bond stiffness is 1 in distance coordinates and 2 along
    # the normalized Cartesian stretch. Both energies round to 0.2 meV.
    stiffness = 1. if internal else 2.
    opt.pes.set_H(stiffness * np.eye(opt.pes.dim), initialized=True)
    assert not opt.run(fmax=1e-5, steps=1)
    assert opt.rho == pytest.approx(1.)
    assert opt.delta == pytest.approx(delta * opt.sigma_inc)


@pytest.mark.parametrize("target, jump", [(0.04, 0.0032), (0.002, 0.1)])
def test_resolved_changes_ineligible_for_work_estimate(target, jump):
    # Either a large predicted decrease with no measured change or a
    # small predicted decrease with a large measured increase is ineligible.
    opt = _optimizer(0.01)
    pes = opt.pes
    pes.set_H(np.eye(1), initialized=True)
    opt.atoms.positions[1, 0] = 0.84
    calc = opt.atoms.calc
    calculate = calc.calculate

    def shifted(*args, **kwargs):
        calculate(*args, **kwargs)
        if opt.atoms.get_distance(0, 1) < 0.839:
            calc.results['energy'] += jump

    calc.calculate = shifted
    pes.kick(np.array([-target]))
    assert pes._force_ratio is None
