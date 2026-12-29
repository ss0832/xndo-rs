# SPDX-License-Identifier: GPL-3.0-or-later
"""Python-side regression tests for defects fixed on the way to 1.0.0.

Each test names its finding (F<n>, see CHANGELOG.md) and was checked to fail
against the 0.3.0 wheel.
"""
import importlib.metadata as md
import math
import numpy as np

import pytest

xndo_rs = pytest.importorskip("xndo_rs")

WATER_Z = [8, 1, 1]
WATER_XYZ = [[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.2400, 0.9278, 0.0]]


def test_f10_wheel_installs_nothing_outside_its_package():
    dist = md.distribution("xndo-rs-python")
    stray = [
        str(f) for f in dist.files
        if not (str(f).startswith("xndo_rs/") or ".dist-info/" in str(f))
    ]
    assert stray == [], stray


def test_f7_nan_charge_is_rejected():
    for method in ["mndo", "cndo2", "indo", "mindo3", "zindo/s"]:
        with pytest.raises(ValueError):
            xndo_rs.single_point([1, 1], [[0, 0, 0], [0, 0, 0.74]],
                                 charge=float("nan"), method=method)


def test_f8_coincident_and_non_finite_atoms_are_rejected():
    for method in ["mndo", "cndo2", "mindo3", "zindo/s"]:
        for xyz in ([[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, math.inf]]):
            with pytest.raises(ValueError):
                xndo_rs.single_point([1, 1], xyz, method=method)


def test_f16_zero_states_is_rejected():
    with pytest.raises(ValueError):
        xndo_rs.excited_states(WATER_Z, WATER_XYZ, n_states=0)
    with pytest.raises(ValueError):
        xndo_rs.excited_state_gradients(WATER_Z, WATER_XYZ, n_states=0)


def test_f17_api_methods_lists_only_accepted_state_types():
    apis = xndo_rs.api_methods()
    row = next(r for r in apis["excited_states"] if r["method"] == "ZINDO/S")
    for state_type in row["state_type_strings"]:
        xndo_rs.excited_states(WATER_Z, WATER_XYZ, n_states=1, state_type=state_type)


def test_f19_energy_hartree_uses_one_conversion_for_every_method():
    ratios = set()
    for method in ["mndo", "cndo2", "zindo/s"]:
        r = xndo_rs.single_point(WATER_Z, WATER_XYZ, method=method)
        ratios.add(round(r["energy_ev"] / r["energy_hartree"], 9))
    assert len(ratios) == 1, ratios


ase = pytest.importorskip("ase")


def _water_atoms():
    from ase import Atoms
    return Atoms(numbers=WATER_Z, positions=WATER_XYZ)


def test_f11_ase_set_charge_takes_effect():
    from xndo_rs.ase import MNDO
    atoms = _water_atoms()
    atoms.calc = MNDO()
    neutral = atoms.get_potential_energy()
    atoms.calc.set(charge=2)
    cation = atoms.get_potential_energy()
    expected = xndo_rs.single_point(WATER_Z, WATER_XYZ, charge=2, method="mndo")["energy_ev"]
    assert cation == pytest.approx(expected, abs=1e-9)
    assert abs(cation - neutral) > 1.0
    atoms.calc.charge = 0
    assert atoms.get_potential_energy() == pytest.approx(neutral, abs=1e-9)


def test_f11_ase_unknown_parameter_is_an_error():
    from xndo_rs.ase import MNDO, ZINDOS
    with pytest.raises(TypeError):
        MNDO(multiplicty=3)
    with pytest.raises(TypeError):
        ZINDOS(n_state=3)


def test_f19_ase_accepts_spaces_and_refuses_periodic_atoms():
    from xndo_rs.ase import XNDO
    atoms = _water_atoms()
    atoms.calc = XNDO(method="MNDO D")
    reference = xndo_rs.single_point(WATER_Z, WATER_XYZ, method="mndod")["energy_ev"]
    assert atoms.get_potential_energy() == pytest.approx(reference, abs=1e-9)
    periodic = _water_atoms()
    periodic.set_cell([10, 10, 10])
    periodic.set_pbc(True)
    periodic.calc = XNDO(method="mndo")
    with pytest.raises(ValueError):
        periodic.get_potential_energy()


TICL4_Z = [22, 17, 17, 17, 17]
TICL4_XYZ = [[0.0, 0.0, 0.0], [1.25285008, 1.25285008, 1.25285008],
             [1.25285008, -1.25285008, -1.25285008],
             [-1.25285008, 1.25285008, -1.25285008],
             [-1.25285008, -1.25285008, 1.25285008]]


def test_zindo_s_transition_metals_through_the_python_api():
    # OpenMOPAC 23.2.5 INDO gives Ti +1.305436 at this geometry
    # (row ticl4 of tests/data/mopac_zindo_tm_reference.tsv).
    sp = xndo_rs.single_point(TICL4_Z, TICL4_XYZ, method="zindo/s")
    assert sp["charges"][0] == pytest.approx(1.305436, abs=5e-5)
    states = xndo_rs.excited_states(TICL4_Z, TICL4_XYZ, n_states=3,
                                    active_occupied=3, active_virtual=5)
    assert len(states["states"]) == 3
    assert all(s["energy_ev"] > 0.0 for s in states["states"])
    hess = xndo_rs.hessian(TICL4_Z, TICL4_XYZ, method="zindo/s")
    assert hess["ndof"] == 15 and len(hess["hessian_hartree_per_bohr2"]) == 15


# --- Phase 2 -----------------------------------------------------------------

H2O_Z = [8, 1, 1]
H2O_XYZ = [[0.0, 0.0, 0.0], [0.76, 0.0, 0.59], [-0.76, 0.0, 0.59]]


def test_g4_fractional_inputs_are_refused_not_truncated():
    """int() truncated 0.5, 1.9, 2.9 and 8.9 to a different system."""
    from ase import Atoms
    from xndo_rs.ase import XNDO

    with pytest.raises(ValueError):
        xndo_rs.single_point([8.9, 1, 1], H2O_XYZ)
    with pytest.raises(ValueError):
        xndo_rs.single_point(H2O_Z, H2O_XYZ, multiplicity=2.9)
    with pytest.raises(ValueError):
        xndo_rs.excited_states(H2O_Z, H2O_XYZ, n_states=2.5)
    atoms = Atoms("OH2", positions=H2O_XYZ)
    atoms.calc = XNDO(method="mndo", charge=0.5)
    with pytest.raises(ValueError):
        atoms.get_potential_energy()
    with pytest.raises(ValueError):
        XNDO(method="mndo", multiplicity=1.9)
    # Whole numbers given as floats or numpy integers are fine.
    import numpy as np
    a = xndo_rs.single_point(np.array([8, 1, 1]), H2O_XYZ, multiplicity=1.0)
    b = xndo_rs.single_point(H2O_Z, H2O_XYZ)
    assert a["energy_ev"] == b["energy_ev"]


def test_g17_out_of_range_integers_raise_value_error():
    with pytest.raises(ValueError):
        xndo_rs.single_point(H2O_Z, H2O_XYZ, multiplicity=-1)
    with pytest.raises(ValueError):
        xndo_rs.single_point([300, 1, 1], H2O_XYZ)


def test_g14_state_type_is_checked_for_a_uhf_reference():
    for state_type in ("triplet", "both", "garbage"):
        with pytest.raises(ValueError):
            xndo_rs.excited_states(H2O_Z, H2O_XYZ, n_states=2,
                                   reference="uhf", state_type=state_type)
    r = xndo_rs.excited_states(H2O_Z, H2O_XYZ, n_states=2, reference="uhf")
    assert r["state_type"] == "unrestricted"


def test_g15_api_methods_lists_every_public_api():
    apis = xndo_rs.api_methods()
    for api in ("orbital_energies", "molden"):
        assert len(apis[api]) == 6, apis[api]


def test_p6_every_listed_parameter_dataset_loads():
    for row in xndo_rs.parameter_datasets():
        key = row["dataset_id"] if isinstance(row, dict) else row
        assert xndo_rs.parameter_dataset(key)


def test_p3_open_shell_search_is_selectable_everywhere():
    oh = ([8, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]])
    std = xndo_rs.single_point(*oh, multiplicity=2, method="mindo3")
    ext = xndo_rs.single_point(*oh, multiplicity=2, method="mindo3",
                               open_shell_search="extended")
    assert ext["energy_ev"] < std["energy_ev"] - 0.5
    g = xndo_rs.gradient(*oh, multiplicity=2, method="mindo3", open_shell_search="extended")
    assert math.isclose(g["energy_ev"], ext["energy_ev"], abs_tol=1e-6)
    with pytest.raises(ValueError):
        xndo_rs.single_point(*oh, multiplicity=2, open_shell_search="all")
    r = xndo_rs.excited_states([7, 1, 1], [[0, 0, 0], [0, 0.8, 0.62], [0, -0.8, 0.62]],
                               multiplicity=2, n_states=2, open_shell_search="extended")
    assert r["state_type"] == "unrestricted"
    from ase import Atoms
    from xndo_rs.ase import XNDO
    atoms = Atoms("OH", positions=oh[1])
    atoms.calc = XNDO(method="mindo3", multiplicity=2, open_shell_search="extended")
    assert math.isclose(atoms.get_potential_energy(), ext["energy_ev"], abs_tol=1e-6)
    with pytest.raises(ValueError):
        XNDO(method="mindo3", open_shell_search="widest")


def test_phase5_python_surface():
    # R4: ZINDO/S refuses optimization; R7: Molden energies in Hartree.
    with pytest.raises(ValueError, match="no physical minimum"):
        xndo_rs.optimize([8, 1, 1], [[0, 0, 0.1], [0, 0.76, 0.59], [0, -0.75, 0.6]], method="zindo/s")
    water = ([8, 1, 1], [[0, 0, 0.05], [0, 0.76, -0.48], [0, -0.77, -0.47]])
    text = xndo_rs.molden(*water, method="mndo")
    first = float(next(l for l in text.splitlines() if l.strip().startswith("Ene=")).split("=")[1])
    eps = xndo_rs.single_point(*water, method="mndo")["mo_energies_ev"][0]
    assert math.isclose(first, eps / 27.211386245988, rel_tol=1e-9)


def test_s5_positions_shape_is_checked_not_reshaped():
    z = [7, 1, 1, 1]
    xyz = np.array([[0, 0, 0.1], [0.94, 0, -0.27], [-0.47, 0.81, -0.27], [-0.47, -0.81, -0.27]])
    xndo_rs.single_point(z, xyz, method="mndo")
    with pytest.raises(ValueError, match="shape"):
        xndo_rs.single_point(z, xyz.T, method="mndo")
    with pytest.raises(ValueError, match="1-D"):
        xndo_rs.single_point([z], xyz, method="mndo")
    with pytest.raises(ValueError, match="shape"):
        xndo_rs.single_point(z, xyz.reshape(-1), method="mndo")


def test_s8_catalog_lists_every_bundled_table():
    ids = {row["dataset_id"] for row in xndo_rs.parameter_datasets()}
    for dataset in ids:
        assert xndo_rs.parameter_dataset(dataset)
    assert {"openmopac_mndo_pair", "openmopac_mndod_pair", "mopac7_mindo3_pair"} <= ids
