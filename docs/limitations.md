# Known limitations of xndo-rs 1.0.0

xndo-rs adds no features after v1.0.0. These are the limits of 1.0.0 that are
known and were not removed, each with where it applies, what goes wrong, and
how to work around it where there is a way. A limitation that ends in an error
is marked **error**; one that returns a value without saying anything is
marked **silent**, and is the one to watch for.

## Open-shell SCF

**More than one UHF solution (silent).** All methods, open shells (unequal
alpha and beta counts), most often stretched bonds and open-shell transition
metals. An open-shell SCF can converge to more than one solution and report a
higher one as converged. With the default `open_shell_search = Standard`
(Rust), `"standard"` (Python, ASE) the search runs two starting densities and
keeps the lower. Examples seen while preparing 1.0.0: O-H stretched past 6
Angstrom came back 0.7 to 23 eV too high; a TiH2 triplet jumped by 13.8 meV
when an atom moved by 1e-4 Angstrom. Workaround: set `open_shell_search` to
`Extended` / `"extended"` / `--open-shell-search extended`, which runs three
starts with two accelerators, tests every converged run for UHF instability
and keeps the lowest; it removed every case above, at about three times the
SCF cost. It improves the odds and proves nothing, so check dissociation
curves and open-shell transition-metal results for smoothness.

**Some open-shell transition-metal molecules do not converge (error).**
ZINDO/S UHF of some bent open-shell metal species (for example a bent TiOH
doublet) ends with `SCF did not converge after 300 iterations`. Workaround:
try a larger `max_scf`, `damping`, `level_shift_ev`, another
`accelerator`, or `d_penalty_start` and `d_penalty_iters` (ZINDO/S only).
None of these is guaranteed to converge such a case.

**UHF saddles (error for UCIS, otherwise silent).** When a UHF instability is
found, the SCF follows the downhill direction and reconverges, but a solution
that does not obey the aufbau principle cannot be reached by Roothaan
iterations, and the SCF then stays at the saddle. UCIS on such a reference
refuses with "the reference determinant is unstable"; energies and gradients
from it are those of the saddle. No case is known after the 1.0.0 fixes, but
the mechanism remains.

**Two atoms far apart (error).** All methods. Two identical atoms more than
about 20 Angstrom apart (H2 at 20 Angstrom) make the highest occupied and
lowest unoccupied orbitals degenerate to machine precision, the occupation
flips between them every iteration, and the SCF ends with "did not converge".
Nothing wrong is returned. Workaround: compute the fragments separately; their
energies add at that distance.

## Derivatives

**ZINDO/S state derivatives of open-shell diatomics (error).** ZINDO/S UCIS
state gradients and Hessians are refused for every open-shell diatomic. In a
degenerate (Pi, Delta) state they are not unique without a state-averaged or
diabatic model; degeneracy is not detected, so a non-degenerate diatomic such
as H2+ is refused too. The UHF ground-state gradient and Hessian and the
vertical UCIS spectrum of every diatomic are available.

**Near-degenerate excited states (error).** State gradients and Hessians need
each requested CIS/UCIS root to be at least 1e-4 eV from every other root;
closer roots keep their vertical properties and refuse derivatives.

**Diatomic Hessians in a degenerate state (by definition).** For OH (2Pi) and
similar states, UHF lands on one symmetry-broken component and the Hessian is
that solution's. It agrees with finite differences of the gradient, but it is
not the Hessian of a symmetric state.

**`hessian_cutoff` (error elsewhere).** The CPHF pair cutoff exists for MNDO
and MNDO/d only; CNDO/2, INDO, MINDO/3 and ZINDO/S Hessians are always exact
and refuse the option.

## ZINDO/S

**No geometry optimization (error).** ZINDO/S is parameterized for spectra;
its energy surface has no physical minimum (water collapses to 0.33 Angstrom
bonds). `optimize` refuses it everywhere, as OpenMOPAC does. ASE optimizers
driven by the ZINDOS calculator's forces are not stopped and collapse the same
way (silent): optimize with another method and run ZINDO/S at that geometry.
Frequencies from a ZINDO/S Hessian describe no stationary point.

**CI windows (error).** An `active_occupied` or `active_virtual` window whose
edge would split a set of degenerate orbitals (within 1e-4 eV) is refused with
the count that includes the whole set.

**Open shells are UHF, the reference is ROHF.** OpenMOPAC's INDO treats open
shells as ROHF, so ZINDO/S UHF and UCIS results for open shells have no oracle
and differ from MOPAC by construction.

## Parameters and elements

**MNDO elements without a MOPAC reference (error).** OpenMOPAC 23.2.5 refuses
MNDO for Sc, Ti, V, Cr, Fe, Co, Ni, Cu, Zr, Mo, Pd, Ag, Cd and Pt although
parameter rows exist; xndo-rs refuses them too rather than return values
nothing checks. MNDO/d and ZINDO/S cover the elements their tables list.

**Element coverage.** CNDO/2: H, Li, C, N, O, S. INDO: H, Li, C, N, O.
MINDO/3: H, B, C, N, O, F, Si, P, S, Cl. Others are refused.

**MINDO/3 isolated open-shell atoms with p holes** differ from MOPAC7 by 36 to
64 kcal/mol (MOPAC7 does not form a single UHF determinant there;
`tests/data/ORACLE_NOTES.md` item 31). Molecules agree.

**MOPAC's own defects.** Where OpenMOPAC is itself wrong (non-rotational
invariance in some transition-metal terms, its B-integral branch), xndo-rs
follows the correct formula and the difference is recorded in
`tests/data/ORACLE_NOTES.md` items 21 and 27.

## Not provided

No correlated methods (MP2, coupled cluster, CI beyond CIS, multireference),
no periodic systems, no solvent models. CNDO/1, INDO/1, INDO/2, ZINDO/1,
ZINDO/2, MINDO/1, MINDO/2, SINDO1 and MSINDO are registered names that refuse
to run. PM3, AM1, PM6 and PM7 are not included.

## Environments

The release was built and tested on Linux x86_64 only (CPython 3.13 for the
wheel tests). Other platforms, and the aarch64 wheel where one is provided,
were not run; see `VALIDATION_STATUS.md`.
