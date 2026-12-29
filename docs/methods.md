# Methods

| Method | Status | Elements or branch | API |
| --- | --- | --- | --- |
| CNDO/2 | native | H, Li, C, N, O, S | RHF/UHF energy, gradient, optimization, Hessian, frequencies |
| INDO | native | H, Li, C, N, O | RHF/UHF energy, gradient, optimization, Hessian, frequencies |
| MNDO | native | OpenMOPAC table, except the 14 elements OpenMOPAC refuses under MNDO (Sc, Ti, V, Cr, Fe, Co, Ni, Cu, Zr, Mo, Pd, Ag, Cd, Pt) | RHF/UHF energy, derivatives, optimization, frequencies |
| MNDO/d | native | OpenMOPAC table | RHF/UHF energy, derivatives, optimization, frequencies |
| MINDO/3 | native | H, B, C, N, O, F, Si, P, S, Cl | RHF/UHF energy, gradient, optimization, Hessian, frequencies |
| ZINDO/S | native | OpenMOPAC INDO/S table: main-group elements (s/p) and Ca, Sc-Cu, Y-Rh, Ag, Au (s/p/d) | RHF/UHF ground derivatives at a given geometry (no optimization), RHF-CIS/UCIS UV-vis properties and state derivatives |

Every native method additionally reports orbital energies, occupations and the
HOMO/LUMO pair, and can write a Molden wavefunction file (ZINDO/S
transition metals included, with their contracted d functions).

### Open-shell SCF solutions

An open-shell SCF (unequal alpha and beta electron counts) can converge to
more than one solution, and which one it reaches depends on its starting
density and accelerator. By default every method runs the two starts of
0.3.0 and keeps the lower. That can stop on a higher solution and still
report convergence, most often for stretched bonds and open-shell transition
metals. Examples from the v1.0.0 inspection: an O-H radical stretched past
6 Angstrom came back 0.7 to 23 eV too high (the wrong spin arrangement, or an
O+ H- ion pair); a TiH2 triplet jumped 13.8 meV when one atom moved by
1e-4 Angstrom, which also breaks finite differences of its energy.

Set `open_shell_search` to `Extended` (Rust), `"extended"` (Python, ASE) or
`--open-shell-search extended` (CLI) to search wider: a third start built
from the separated high-spin atoms, and every start run with CDIIS as well as
the chosen accelerator (plain iteration, when asked for, stays plain), each converged solution tested for instability,
keeping the lowest. It never ends above the default search. It removed
every case above, at about three times the SCF cost for open shells. It
improves the odds rather than proving the lowest solution was found, so
results for dissociation curves and open-shell transition-metal molecules
are still worth checking for smoothness.

### ZINDO/S geometries

ZINDO/S (INDO/S) is parameterized for spectra, not structures. Its core-core
repulsion is `Z_A Z_B gamma_AB`, which stays finite as two atoms meet, so the
energy surface has no physical minimum: an optimization pulls atoms together
(water collapses to a linear molecule with 0.33 Angstrom O-H bonds). Every
`optimize` entry point (Rust, Python, CLI) refuses ZINDO/S, as OpenMOPAC does.
The analytic gradient and Hessian are exact derivatives of the model energy at
the geometry given; they serve excited-state analysis (state gradients,
vibronic slopes) at a structure from another method. Frequencies from them
describe no stationary point of ZINDO/S. ASE optimizers driven by the ZINDOS
calculator's forces are not stopped and will collapse the same way.

### ZINDO/S transition metals

The transition-metal branch follows OpenMOPAC 23.2.5's INDO/S code and agrees
with it to the printed precision (`tests/data/ORACLE_NOTES.md` item 27 and
section (e)). Three properties of that reference model carry over and are
worth knowing:

- The model is not rotationally invariant. OpenMOPAC builds its d-orbital
  integrals in a fixed frame, so the energy of a transition-metal molecule
  depends slightly on its orientation: TiCl4 moves by up to about 0.5 kcal/mol
  (0.02 eV) between orientations, in xndo-rs and in OpenMOPAC alike. Gradients
  therefore carry a small net torque. Compare energies of one molecule in one
  orientation.
- Some open-shell transition-metal molecules converge to a solution that is
  not the lowest-energy aufbau state (item 30). Check the orbital occupations
  of an open-shell result.
- OpenMOPAC's own transition-metal dipoles and its TM-TM core repulsion differ
  from the model it otherwise implements (item 27, points b and c); xndo-rs
  implements the model, so those two quantities are not compared.

No correlated method is implemented. See `docs/scope.md`.

`INDO` means the unversioned MolDS-compatible ground-state model. It is not an
alias for `INDO/S`; the latter parses as ZINDO/S.

Registered but non-executable methods are CNDO/1, INDO/1, INDO/2, ZINDO/1,
ZINDO/2, MINDO/1, MINDO/2, SINDO1, and MSINDO. The registry keeps their names
so that a request for one is recognised, and returns an explicit error on
execution. No implementation of them is planned: xndo-rs adds no features
after v1.0.0.

CNDO/3, INDO/3, and ZINDO/3 remain parseable only to diagnose legacy input;
they are marked non-canonical and cannot run.

Accepted aliases and capabilities are discoverable through Rust
`Method::accepted_strings`, Python `available_methods()` and `api_methods()`,
or `xndo_rs_cli methods`.
