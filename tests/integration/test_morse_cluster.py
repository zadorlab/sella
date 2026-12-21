import warnings

import pytest
import numpy as np

from ase import Atoms
from ase.calculators.morse import MorsePotential
from ase.units import kB

from sella import Sella, Constraints


def test_unbonded_cluster_saddle_warning():
    atoms = Atoms("Xe4", positions=[
        [0., 0., 0.], [5., 0., 0.], [0., 5., 0.], [0., 0., 5.],
    ])
    with pytest.warns(UserWarning, match="internal=False"):
        opt = Sella(atoms, order=1, internal=True, logfile=None)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="No covalent bonds")
        opt._rebuild_after_bad_internals()
        Sella(atoms, order=0, internal=True, logfile=None)
        Sella(atoms, order=1, internal=False, logfile=None)
        Sella(atoms, order=1, internal=True, allow_fragments=True,
              logfile=None)
        atoms.positions[1, 0] = 3.
        Sella(atoms, order=1, internal=True, logfile=None)


@pytest.mark.parametrize(
    "internal,order",
    [
        (False, 0),
        (False, 1),
        (True, 0),
        (True, 1),
    ],
)
def test_morse_cluster(internal, order, trajectory=None):
    rng = np.random.RandomState(4)

    nat = 4
    atoms = Atoms(['Xe'] * nat, rng.normal(size=(nat, 3), scale=3.0))
    # parameters from DOI: 10.1515/zna-1987-0505
    atoms.calc = MorsePotential(alpha=226.9 * kB, r0=4.73, rho0=4.73*1.099)

    cons = Constraints(atoms)
    cons.fix_translation()
    cons.fix_rotation()

    opt = Sella(
        atoms,
        order=order,
        internal=internal,
        trajectory=trajectory,
        gamma=1e-3,
        constraints=cons,
    )
    opt.run(fmax=1e-3)

    Ufree = opt.pes.get_Ufree()
    np.testing.assert_allclose(opt.pes.get_g() @ Ufree, 0, atol=5e-3)
    opt.pes.diag(gamma=1e-16)
    H = opt.pes.get_HL().project(Ufree)
    assert np.sum(H.evals < 0) == order, H.evals
