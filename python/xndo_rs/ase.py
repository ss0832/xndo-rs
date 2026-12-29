# SPDX-License-Identifier: GPL-3.0-or-later
"""ASE calculators for native XNDO gradients and ZINDO/S spectroscopy."""
from __future__ import annotations
import numpy as np
try:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import Bohr, Hartree
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The xndo-rs ASE calculator requires ASE. Install with "
        "`pip install xndo-rs-python[ase]`."
    ) from exc
from . import native

_DEBYE_TO_E_ANGSTROM = 0.2081943

_NATIVE_METHOD_KEYS = {
    "cndo", "cndo2", "cndo/2", "indo", "mndo", "mndod", "mndo/d",
    "mindo", "mindo3", "mindo/3", "zindo", "zindos", "zindo/s",
    "indos", "indo/s",
}


def _method_key(method) -> str:
    # The same normalisation as the native method parser: case, spaces,
    # underscores and hyphens are not significant.
    return (
        str(method).lower().replace("_", "").replace("-", "").replace(" ", "")
    )


class _Parameters(Calculator):
    """Shared parameter handling for the xndo-rs ASE calculators.

    Every calculation setting lives in ``self.parameters``, as ASE expects, so
    ``calc.set(charge=1)`` takes effect and clears cached results, and an
    unknown keyword is an error instead of being stored and ignored. The
    settings are also available as attributes (``calc.charge``); assigning one
    goes through :meth:`set` and has the same effect.
    """

    def __init__(self, restart=None, label=None, atoms=None, directory=".",
                 **kwargs):
        super().__init__(restart=restart, label=label, atoms=atoms,
                         directory=directory, **kwargs)

    def set(self, **kwargs):
        unknown = sorted(set(kwargs) - set(self.default_parameters))
        if unknown:
            raise TypeError(
                f"{type(self).__name__} got unknown parameter(s): "
                + ", ".join(unknown)
                + "; accepted: "
                + ", ".join(sorted(self.default_parameters))
            )
        kwargs = {key: self._validate(key, value) for key, value in kwargs.items()}
        changed = super().set(**kwargs)
        if changed:
            self.reset()
        return changed

    def _validate(self, key, value):
        # The charge stays a float so the native checks see it as given; a
        # fractional charge is refused there rather than truncated here.
        if key == "charge":
            return float(value)
        if key in ("multiplicity", "n_states"):
            return native._whole(value, key, 1)
        if key in ("active_occupied", "active_virtual"):
            return native._optional_whole(value, key)
        if key in ("reference", "method"):
            return str(value)
        if key == "open_shell_search":
            value = str(value).strip().lower()
            if value not in ("standard", "extended"):
                raise ValueError(
                    "open_shell_search must be 'standard' or 'extended', got " + repr(value)
                )
            return value
        return value

    def __getattr__(self, name):
        # Only reached when normal lookup fails: expose the parameters as
        # attributes without shadowing anything the Calculator defines.
        if name != "parameters" and name in type(self).default_parameters:
            return self.parameters[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in type(self).default_parameters and "parameters" in self.__dict__:
            self.set(**{name: value})
        else:
            super().__setattr__(name, value)

    def _check_atoms(self, atoms):
        if atoms is None:
            raise RuntimeError(f"{type(self).__name__} has no Atoms object yet")
        if np.any(atoms.get_pbc()):
            raise ValueError(
                f"{type(self).__name__} computes isolated molecules only; "
                "these Atoms are periodic (pbc is set)"
            )


class XNDO(_Parameters):
    """ASE calculator for all native analytic ground-state gradients.

    Exact ``method`` strings: MNDO = ``mndo``; MNDO/d = ``mndod``,
    ``mndo/d``, or ``mndo-d``. Case, spaces, underscores and hyphens are not
    significant. ``reference`` accepts ``auto``, ``rhf``, or ``uhf``.

    CNDO/2, INDO, MNDO, MNDO/d, MINDO/3, and ZINDO/S RHF/UHF ground states are
    accepted. Excited-state ZINDO/S gradients are exposed by the dedicated
    excited-state API.
    """
    implemented_properties = [
        "energy", "forces", "charges", "dipole", "heat_of_formation_kcal", "hessian"
    ]
    default_parameters = {
        "charge": 0,
        "multiplicity": 1,
        "reference": "auto",
        "method": "mndo",
        "open_shell_search": "standard",
    }

    def _validate(self, key, value):
        value = super()._validate(key, value)
        if key == "method" and _method_key(value) not in _NATIVE_METHOD_KEYS:
            raise ValueError(
                "xndo_rs.ase requires a native gradient method: CNDO/2, INDO, "
                "MNDO, MNDO/d, MINDO/3, or ZINDO/S"
            )
        return value

    def _args(self, atoms):
        self._check_atoms(atoms)
        p = self.parameters
        return (atoms.get_atomic_numbers(), atoms.get_positions(), p["charge"],
                p["multiplicity"], p["reference"], p["method"])

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        sp = native.single_point(*self._args(self.atoms), open_shell_search=self.parameters["open_shell_search"])
        self.results["energy"] = float(sp["energy_ev"])
        self.results["charges"] = np.asarray(sp["charges"], dtype=float)
        if "dipole_debye" in sp:
            self.results["dipole"] = np.asarray(sp["dipole_debye"], dtype=float) * _DEBYE_TO_E_ANGSTROM
        if "heat_of_formation_kcal" in sp:
            self.results["heat_of_formation_kcal"] = float(sp["heat_of_formation_kcal"])
        if "forces" in properties:
            fr = native.forces(*self._args(self.atoms), open_shell_search=self.parameters["open_shell_search"])
            self.results["forces"] = np.asarray(fr["forces_ev_per_angstrom"], dtype=float)
        if "hessian" in properties:
            self.results["hessian"] = self.get_hessian(self.atoms)

    def get_hessian(self, atoms=None):
        atoms = atoms if atoms is not None else self.atoms
        h = native.hessian(*self._args(atoms), open_shell_search=self.parameters["open_shell_search"])
        # Hartree/Bohr2 -> eV/A2
        return np.asarray(h["hessian_hartree_per_bohr2"], dtype=float) * Hartree / (Bohr * Bohr)

    def get_frequencies(self, atoms=None):
        atoms = atoms if atoms is not None else self.atoms
        return np.asarray(native.frequencies(*self._args(atoms), open_shell_search=self.parameters["open_shell_search"])["frequencies_cm"], dtype=float)

    def get_gradient(self, atoms=None):
        atoms = atoms if atoms is not None else self.atoms
        return -np.asarray(self.get_forces(atoms), dtype=float)

    def get_orbital_energies(self, atoms=None):
        """Orbital energies in eV, plus the HOMO/LUMO pair and the gap.

        Returns the dictionary ``native.orbital_energies`` produces. ``homo_ev``
        and ``lumo_ev`` are read over both spin channels, so for an open shell
        the LUMO is usually the beta partner of the singly occupied orbital
        rather than the lowest unoccupied alpha orbital; ``lumo_alpha_ev`` is
        there when the alpha diagram alone is wanted.
        """
        atoms = atoms if atoms is not None else self.atoms
        return native.orbital_energies(*self._args(atoms), open_shell_search=self.parameters["open_shell_search"])

    def write_molden(self, path, atoms=None, coefficients="lowdin"):
        """Write a Molden wavefunction file.

        The MO coefficients are back-transformed with ``S^(-1/2)`` by default,
        so that they are orthonormal over the Gaussians in the file. Without
        that a reader would form ``P = C n C^T`` over a non-orthogonal basis and
        get a density that does not integrate to the electron count -- the
        engines here assume an orthonormal AO basis, and a Molden file does not
        describe one. ``coefficients="raw"`` writes the untransformed
        coefficients for comparison with programs that make that identification;
        such a file says so in its own title.
        """
        atoms = atoms if atoms is not None else self.atoms
        text = native.molden(*self._args(atoms), coefficients=coefficients,
                             open_shell_search=self.parameters["open_shell_search"])
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return path


def _fixed_method(name, method, doc):
    class _Fixed(XNDO):
        def __init__(self, **kwargs):
            if "method" in kwargs and _method_key(kwargs["method"]) != _method_key(method):
                raise TypeError(f"{name} always uses method={method!r}")
            kwargs["method"] = method
            super().__init__(**kwargs)

        def _validate(self, key, value):
            value = super()._validate(key, value)
            if key == "method" and _method_key(value) != _method_key(method):
                raise ValueError(f"{name} always uses method={method!r}")
            return value

    _Fixed.__name__ = name
    _Fixed.__qualname__ = name
    _Fixed.__doc__ = doc
    return _Fixed


MNDO = _fixed_method(
    "MNDO", "mndo",
    """Method-specific MNDO convenience calculator.

    This is equivalent to ``XNDO(method="mndo")`` and remains the exported
    method name for ``from xndo_rs.ase import *``.
    """,
)
MNDOD = _fixed_method("MNDOD", "mndod", "MNDO/d; equivalent to ``XNDO(method=\"mndod\")``.")
CNDO2 = _fixed_method("CNDO2", "cndo2", "CNDO/2; equivalent to ``XNDO(method=\"cndo2\")``.")
INDO = _fixed_method("INDO", "indo", "INDO; equivalent to ``XNDO(method=\"indo\")``.")
MINDO3 = _fixed_method("MINDO3", "mindo3", "MINDO/3; equivalent to ``XNDO(method=\"mindo3\")``.")


class ZINDOS(_Parameters):
    """ASE RHF/UHF ground-state and RHF-CIS/UHF-UCIS calculator.

    ``get_uv_vis_spectrum`` returns RHF-CIS or UHF-UCIS stick spectra and
    related excited-state properties. ``forces`` follow the selected reference.
    Ground-state properties do not run the CIS, so they are available even
    where the excited-state calculation is refused.
    """

    implemented_properties = ["energy", "forces", "charges", "dipole", "hessian"]
    default_parameters = {
        "charge": 0,
        "multiplicity": 1,
        "reference": "auto",
        "n_states": 10,
        "active_occupied": None,
        "active_virtual": None,
        "open_shell_search": "standard",
    }

    def _geometry(self, atoms):
        self._check_atoms(atoms)
        return atoms.get_atomic_numbers(), atoms.get_positions()

    def _ground_kwargs(self):
        p = self.parameters
        return dict(charge=p["charge"], multiplicity=p["multiplicity"],
                    reference=p["reference"], method="zindo/s",
                    open_shell_search=p["open_shell_search"])

    def _excited_kwargs(self, n_states=None):
        p = self.parameters
        return dict(
            charge=p["charge"],
            n_states=p["n_states"] if n_states is None else native._whole(n_states, "n_states", 1),
            active_occupied=p["active_occupied"],
            active_virtual=p["active_virtual"],
            multiplicity=p["multiplicity"],
            reference=p["reference"],
            open_shell_search=p["open_shell_search"],
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        numbers, positions = self._geometry(self.atoms)
        sp = native.single_point(numbers, positions, **self._ground_kwargs())
        self.results["energy"] = float(sp["energy_ev"])
        self.results["charges"] = np.asarray(sp["charges"], dtype=float)
        self.results["dipole"] = (
            np.asarray(sp["dipole_debye"], dtype=float) * _DEBYE_TO_E_ANGSTROM
        )
        if "forces" in properties:
            force_result = native.forces(numbers, positions, **self._ground_kwargs())
            self.results["forces"] = np.asarray(
                force_result["forces_ev_per_angstrom"], dtype=float
            )
        if "hessian" in properties:
            self.results["hessian"] = self.get_hessian(self.atoms)

    def get_gradient(self, atoms=None):
        atoms = atoms if atoms is not None else self.atoms
        return -np.asarray(self.get_forces(atoms), dtype=float)

    def get_hessian(self, atoms=None):
        atoms = atoms if atoms is not None else self.atoms
        numbers, positions = self._geometry(atoms)
        result = native.hessian(numbers, positions, **self._ground_kwargs())
        return np.asarray(result["hessian_hartree_per_bohr2"], dtype=float) * Hartree / (Bohr * Bohr)

    def get_frequencies(self, atoms=None):
        atoms = atoms if atoms is not None else self.atoms
        numbers, positions = self._geometry(atoms)
        result = native.frequencies(numbers, positions, **self._ground_kwargs())
        return np.asarray(result["frequencies_cm"], dtype=float)

    def get_uv_vis_spectrum(self, atoms=None, n_states=None):
        atoms = atoms if atoms is not None else self.atoms
        numbers, positions = self._geometry(atoms)
        return native.uv_vis_spectrum(numbers, positions, **self._excited_kwargs(n_states))

    def get_excited_properties(self, atoms=None, n_states=None,
                               state_type="singlet"):
        atoms = atoms if atoms is not None else self.atoms
        numbers, positions = self._geometry(atoms)
        return native.excited_properties(
            numbers, positions, state_type=state_type, **self._excited_kwargs(n_states)
        )

    def get_excited_state_gradients(self, atoms=None, n_states=None,
                                    state_type="singlet"):
        atoms = atoms if atoms is not None else self.atoms
        numbers, positions = self._geometry(atoms)
        return native.excited_state_gradients(
            numbers, positions, state_type=state_type, **self._excited_kwargs(n_states)
        )

    def get_excited_state_hessians(self, atoms=None, n_states=None,
                                   state_type="singlet"):
        atoms = atoms if atoms is not None else self.atoms
        numbers, positions = self._geometry(atoms)
        return native.excited_state_hessians(
            numbers, positions, state_type=state_type, **self._excited_kwargs(n_states)
        )


__all__ = ["CNDO2", "INDO", "MNDO", "MNDOD", "MINDO3", "ZINDOS"]
