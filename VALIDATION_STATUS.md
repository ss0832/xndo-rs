# Validation status for xndo-rs 1.0.0

This record separates executable checks, finite-difference validation,
independent-oracle evidence, and scientific scope boundaries. Known
limitations are in `docs/limitations.md`.

## Build and API validation

The 1.0.0 release was checked on Linux x86_64 (Rust 1.100 stable, CPython
3.13) with:

```text
cargo test --release --all-targets
cargo test --release --test derivative_fd_matrix -- --ignored
cargo clippy --release --all-targets --all-features -- -D warnings
cargo kani                                   # bounded proofs, see below
maturin build --release / maturin sdist
python -m pytest tests/test_python.py tests/test_python_api.py tests/test_v1_regressions.py
python tools/collect_rust_licenses.py --check
python tools/validate_legacy_parameters.py
python tools/validate_cndo_indo_wiring.py
python tools/validate_method_aliases.py
python tools/study/render_report.py --check
python tools/privacy_scan.py --tree .
```

Results:

- 261 Rust tests passed, 0 failed; the 2 ignored full finite-difference tests
  passed when run explicitly (0.3.0 had 195 passing tests);
- 50 Python tests passed against the installed ABI3 wheel (0.3.0 had 32);
- Clippy and rustdoc passed with `-D warnings`;
- the licence, parameter, wiring, alias, report and privacy checks passed;
- the runnable Rust examples in `README.md` and `docs/rust-api.md` and the
  Python examples in `README.md` and `docs/python-api.md` ran (two Python
  fragments that leave the coordinates to the reader ran with coordinates
  supplied); the CLI examples in `README.md` ran.

Not run: Windows, macOS, Python versions other than 3.13, and any aarch64
build (none was produced or tested).

## Formal proofs

Four bounded proofs run with Kani 0.69 (`cargo kani --lib -Z unstable-options
--ignore-global-asm`; the flag is needed because the `pulp` SIMD crate
contains global assembly, which none of the proved functions reaches):

| proof | what it establishes |
| --- | --- |
| `scf_accel::proofs::diis_depth_is_bounded` | for every basis size, slot size and memory budget (all of `usize`), the DIIS depth is between 2 and its cap and the memory test does not overflow |
| `sto::proofs::table_row_is_the_shell_s_row` | for every `(n, l)` the STO table row is inside the table, and for every real shell (`l < n <= 5`, `l <= 4`) it is that shell's row |
| `system::proofs::z_to_symbol_is_total` | every `u8` atomic number maps to a symbol exactly when it is 1 to 118, without an out-of-bounds index |
| `zindo::proofs::active_window_is_in_range` | for up to four orbitals, every occupied count, every window size (all of `usize`) and any orbital energies, the CIS window stays inside the orbital range, and a refused window names a larger one that fits |

The proofs found two overflows, both fixed in 1.0.0: the DIIS memory test
multiplied without saturating (a budget above 2^44 MiB wrapped), and a CIS
window count near `usize::MAX` wrapped `nocc + n`. Scope: these are integer
and index properties of four functions; nothing about floating-point
accuracy, the SCF or the derivatives is proved. A proof that the atomic
spin-sign choice of the extended open-shell search is optimal ran out of the
verifier's memory even for two atoms and was dropped; a unit test covers it.

## Analytic derivative validation

All production gradients were compared component by component with central
differences of fully reconverged energies. All production Hessians were
compared element by element with central differences of analytic gradients;
matrix symmetry and translational behavior were checked separately.

Representative maximum absolute differences:

| Path | Maximum difference |
| --- | ---: |
| CNDO/2, INDO, MINDO/3, ZINDO/S RHF/UHF ground gradients | 1.69e-6 eV/Bohr |
| CNDO/2, INDO, MINDO/3, ZINDO/S RHF/UHF ground Hessians | 3.12e-6 eV/Bohr^2 |
| MNDO/MNDO-d RHF/UHF release-matrix gradients | 4.05e-6 eV/Bohr |
| MNDO/MNDO-d RHF/UHF release-matrix Hessians | 2.96e-5 eV/Bohr^2 |
| MNDO/d UHF SH d-AO gradient | 7.50e-7 eV/Bohr |
| MNDO/d UHF SH d-AO analytic Hessian | 4.20e-6 eV/Bohr^2 |
| ZINDO/S singlet RHF-CIS state gradient | 4.53e-6 eV/Bohr |
| ZINDO/S triplet RHF-CIS state gradient | 1.23e-6 eV/Bohr |
| ZINDO/S singlet RHF-CIS state Hessian | 7.85e-5 eV/Bohr^2 |
| ZINDO/S triplet RHF-CIS state Hessian | 6.11e-6 eV/Bohr^2 |
| ZINDO/S UHF-UCIS state gradient | 1.62e-6 eV/Bohr |
| ZINDO/S UHF-UCIS state Hessian | 2.04e-5 eV/Bohr^2 |

The MNDO/MNDO-d matrix covers H2O, NH3, H2CO, CH3, OH, representative
transition-metal d-shell cases, every explicit main-group MNDO/d d-bearing
element, and an open-shell SH d-AO case. The ZINDO/S UHF and UCIS matrix covers
distorted CH3, NH2, and HO2 radicals.

OH is retained. Its ZINDO/S UHF ground gradient agrees with reconverged energy
differences to 1.01e-7 eV/Bohr, and its vertical UCIS spectrum is tested.
The UHF Hessian of an open-shell diatomic (OH, NO, O2) is the Hessian of the UHF
solution the SCF reaches and agrees with finite differences of the analytic
gradient for every method; until v1.0.0 ZINDO/S refused every diatomic UHF
Hessian, even O2's non-degenerate triplet. State-specific UCIS derivatives for
an open-shell diatomic are not unique on the degenerate electronic surface
without a state-averaged or diabatic definition, so those APIs return an
explicit error. State-specific
CIS/UCIS derivatives likewise require root separation of at least 0.0001 eV;
vertical spectra remain available for closer roots.

No empirical rescaling or relaxed tolerance is used to conceal an SCF branch
change, orbital degeneracy, or root crossing.

These numbers were measured for 0.3.0; the 1.0.0 test suite still enforces
them (the fixes since then were confirmed against the same finite differences,
and add the z-axis-bond and open-shell diatomic cases). They were unchanged from
0.2.4, and that is itself worth recording.
0.3.0 fixed a defect in which all three coupled-perturbed solvers returned their
last iterate after running out of iterations without saying so, which means
every Hessian in every release up to 0.2.4 was built from a response that had
not met its own 1e-9 tolerance -- water reaches only 1.88e-8 in the 100 cycles
it was allowed. The table above did not move, because 2e-8 is well under the
1e-5 scale these comparisons resolve. The agreement was real; the *guarantee*
was not, and now is.

## Independent oracle evidence

This part changed most in 0.3.0; 1.0.0 added the two transition-metal suites
and the ZINDO/S ground dipole. Through 0.2.4 the
record said, correctly, that no oracle binary had been run: the evidence was
frozen values and finite differences. It now rests on three oracle programs,
each one the program the method's own parameters came from.

| method | oracle | molecules | elements | independent points |
| --- | --- | ---: | ---: | ---: |
| MNDO | OpenMOPAC 23.2.5 | 51 | 19 | 309 |
| MNDO/d | OpenMOPAC 23.2.5 | 37 | 17 | 230 |
| ZINDO/S | OpenMOPAC 23.2.5 `INDO` | 41 | 10 | 489 |
| ZINDO/S CIS | OpenMOPAC 23.2.5 `INDO CIS` | 24 | 10 | 322 |
| ZINDO/S transition metals | OpenMOPAC 23.2.5 `INDO` | 26 | 19 | 758 |
| ZINDO/S transition-metal CIS | OpenMOPAC 23.2.5 `INDO CIS` | 26 | 19 | 405 |
| CNDO/2 | MolDS 0.3.1 | 17 | 6 | 270 |
| INDO | MolDS 0.3.1 | 14 | 5 | 208 |
| MINDO/3 | MOPAC7 1.15 | 36 | 10 | 611 |

3602 independent scalar comparisons over 272 molecules. An "independent point" is one scalar the
oracle printed and this crate produced separately, with derived quantities and
symmetry-forced zeros excluded and linear constraints (charges summing to the
molecular charge) discounted. The harness computes the count and a meta-test
asserts every method clears fifty.

Worst observed deviation per quantity, per suite, is printed on every run and
committed beside each tolerance floor. No floor may be raised without the
measurement that justifies it in the same commit.

**No disagreement is left unexplained.** Every deviation the suites found was
either fixed at the root or shown to be the oracle's own arithmetic or a
documented difference (`tests/data/ORACLE_NOTES.md` items 21, 24, 27 and 31):

- MNDO germane (1.209e-3 kcal/mol) and MNDO/d H2S (9.014e-4) sit at the branch
  point of MOPAC's truncated B-integral series, confirmed by locating the
  predicted crossing and watching the disagreement step across it;
- CNDO/2 and INDO energies floor at about 4e-4 eV on MolDS's seven-figure print
  format;
- MINDO/3 floors at MOPAC7's four-decimal charges and eigenvalues.

Two things are deliberately **not** compared, and saying so is part of the
claim: CNDO/2 and INDO carry no ions, because MolDS's input deck has no
total-charge keyword; and their dipole is not compared at all, because MolDS and
this crate use two different definitions of it in a zero-differential-overlap
model, which differ by 0.23 D on CH4.

`tests/data/ORACLE_NOTES.md` records all of this at length, including every
convention and trap found along the way.

## Parameters and licenses

Bundled reusable parameter data are:

- OpenMOPAC 23.2.5 under Apache-2.0 for MNDO, MNDO/d, and ZINDO/S;
- MolDS 0.3.1 under GPL-3.0-or-later for CNDO/2, INDO, and a ZINDO/S
  cross-check subset;
- public-domain MOPAC7 for the consolidated MINDO/3 tables and sentinels.

The missing-parameter search was repeated for every registered but gated
method. No additional candidate provided a complete numerical table, an
unambiguous matching Hamiltonian convention, and a compatible redistribution
license together. No nearby-method values were substituted, and rejected
source-code names are intentionally omitted.

## Performance and resource behavior

Embedded data tables are parsed once per process. RHF and UHF ZDO response
engines assemble all Cartesian right-hand sides and solve them from one LU
factorization. Second-order UHF response uses paired alpha/beta DIIS. The
MNDO-family Hessian streams response chunks under the configured memory budget;
the open-shell d-AO path now uses analytic spd automatic differentiation and
spin-coupled UCPHF instead of a numerical-Hessian fallback.
