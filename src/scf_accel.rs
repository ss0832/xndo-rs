// SPDX-License-Identifier: GPL-3.0-or-later

//! SCF convergence acceleration, shared by every engine in the crate.
//!
//! All four engines work in an orthonormal AO basis, so the Pulay error vector
//! is simply the commutator `[F, P]` with no `S` anywhere, and one
//! implementation serves the NDDO driver and the three ZDO drivers alike.
//!
//! The policy the drivers use is A-DIIS first, CDIIS once the commutator norm
//! falls below a switch threshold: A-DIIS (Hu & Yang 2010) is robust far from
//! convergence where CDIIS can extrapolate onto a saddle, and CDIIS converges
//! faster once the error is small.
//!
//! This module was extracted from `scf.rs`, which had the only implementation;
//! the ZDO engines had no accelerator at all, which is what let ZINDO/S settle
//! on a symmetry-broken solution for BH and fail to converge on benzene (see
//! `tests/data/ORACLE_NOTES.md` items 18 and 19).

use crate::error::{Result, XndoError};
use crate::linalg::Matrix;

/// SCF charge-convergence accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfAccelerator {
    /// No extrapolation (plain iteration).
    None,
    /// Pulay CDIIS on the `[F,P]` commutator throughout.
    Cdiis,
    /// **A-DIIS** (Hu & Yang, *J. Chem. Phys.* **132**, 054109 (2010)) while far from
    /// convergence, switching to CDIIS once the commutator error drops below a threshold
    /// the robust hybrid recommended for hard cases (radicals, small gaps, poor guesses).
    AdiisCdiis,
}

/// Superposition of atomic densities for an s/p valence basis.
///
/// `atoms` is `(first AO index, AO count, core charge)` per atom. Each atom's
/// valence electrons are placed spherically: up to two in `s`, the remainder
/// split equally over the three `p` functions, so the guess carries no
/// orientation of its own. That matters more than it sounds -- the AO basis is
/// fixed to the global axes while the molecule is not, so a guess that favours
/// particular p functions starts the iteration from a physically different
/// place depending on how the molecule happens to be oriented.
///
/// The trace is the valence electron count, so the result is a total density
/// and can be used as the RHF starting `P` directly.
pub(crate) fn sad_density_sp(nao: usize, atoms: &[(usize, usize, f64)]) -> Matrix {
    let mut p = Matrix::zeros(nao, nao);
    for &(offset, n_orb, core_charge) in atoms {
        if n_orb == 0 {
            continue;
        }
        let zc = core_charge.max(0.0);
        if n_orb == 1 {
            p[(offset, offset)] = zc.min(2.0);
            continue;
        }
        let ns = zc.min(2.0);
        p[(offset, offset)] = ns;
        let np = (zc - ns).max(0.0) / 3.0;
        for q in 1..4.min(n_orb) {
            p[(offset + q, offset + q)] = np;
        }
        // Any d functions share whatever is left, again spherically.
        if n_orb > 4 {
            let placed = ns + np * 3.0;
            let nd = (zc - placed).max(0.0) / (n_orb - 4) as f64;
            for q in 4..n_orb {
                p[(offset + q, offset + q)] = nd;
            }
        }
    }
    p
}

/// Valence density with every AO of an atom equally occupied.
///
/// The companion to [`sad_density_sp`], and the other end of the same axis. SAD
/// is the free *atom*: carbon gets `s^2 p^{2/3}`. This is the fully hybridised
/// limit: carbon gets 1.0 in each of s, px, py, pz. A bonded carbon is between
/// the two (MOPAC7 puts 1.34 in methyl's carbon 2s), and neither end is a
/// reliable sole starting point for an open shell -- see
/// [`open_shell_starts`] for why that matters and what is done about it.
pub(crate) fn uniform_valence_density(nao: usize, atoms: &[(usize, usize, f64)]) -> Matrix {
    let mut p = Matrix::zeros(nao, nao);
    for &(offset, n_orb, core_charge) in atoms {
        if n_orb == 0 {
            continue;
        }
        let share = (core_charge.max(0.0) / n_orb as f64).min(2.0);
        for q in 0..n_orb {
            p[(offset + q, offset + q)] = share;
        }
    }
    p
}

/// The starting densities an unrestricted SCF should try, best first.
///
/// A closed shell gets exactly one: `P/2` in each channel from the SAD density,
/// so nothing about a restricted or spin-symmetric run changes.
///
/// An open shell gets two under [`OpenShellSearch::Standard`] (six under
/// `Extended`, described there), and the caller is expected to run them all and keep
/// the variationally **lowest** converged solution. That is not belt and
/// braces; it is load-bearing, because of where an open-shell SCF makes its
/// most consequential decision:
///
/// > which orbital the unpaired electron occupies is decided by the aufbau
/// > ordering of the *first* Fock matrix -- the one built from the guess, the
/// > worst density of the entire run -- and once that electron is placed,
/// > self-consistency defends the choice.
///
/// The frontier ordering is exactly what a guess gets wrong. SAD is the free
/// atom, so carbon arrives with 2.0 electrons in its 2s where a bonded carbon
/// has about 1.34. With a one-centre `gsp` of 11.47 eV that surplus pushes the
/// carbon `p_z` up by several eV, and in planar methyl it lifts `p_z` above the
/// C-H antibonding `a1*`: the odd electron goes into `a1*` at iteration one and
/// stays. The result is a real, aufbau-satisfying, fully converged SCF solution
/// 3.07 eV above the right one, with zero spin population on `p_z` where MOPAC7
/// has exactly 1.0. No accelerator and no damping factor escapes it -- they all
/// converge faithfully to the same wrong fixed point, which is the point: this
/// is not a convergence failure and cannot be fixed by converging harder.
///
/// The second start comes from the opposite end of the same axis
/// ([`uniform_valence_density`]), so it does not carry the free-atom s/p
/// imbalance and orders the frontier differently. Running both and keeping the
/// lower is monotone -- it can never return a worse answer than the first start
/// alone -- and costs one extra SCF, and only for open shells.
pub(crate) fn open_shell_starts(
    sad: &Matrix,
    shells: &[(usize, usize, f64)],
    n_alpha: usize,
    n_beta: usize,
    accelerators: &[ScfAccelerator],
    search: OpenShellSearch,
) -> Vec<OpenShellStart> {
    let first = split_by_spin(sad, n_alpha, n_beta);
    let default = accelerators
        .first()
        .copied()
        .unwrap_or(ScfAccelerator::AdiisCdiis);
    if n_alpha == n_beta {
        return vec![(first.0, first.1, default)];
    }
    let nao = sad.rows;
    let uniform = split_by_spin(&uniform_valence_density(nao, shells), n_alpha, n_beta);
    if search == OpenShellSearch::Standard {
        return vec![(first.0, first.1, default), (uniform.0, uniform.1, default)];
    }
    let densities = [
        first,
        uniform,
        high_spin_atoms(sad, shells, n_alpha, n_beta),
    ];
    let mut modes: Vec<ScfAccelerator> = Vec::new();
    for &mode in accelerators {
        if !modes.contains(&mode) {
            modes.push(mode);
        }
    }
    let mut starts = Vec::new();
    for (pa, pb) in densities {
        for &mode in &modes {
            starts.push((pa.clone(), pb.clone(), mode));
        }
    }
    starts
}

/// How widely an open-shell (UHF with unequal alpha and beta counts) SCF
/// searches for the lowest solution.
///
/// An open-shell SCF can converge to more than one solution, and which one it
/// reaches depends on where it starts and how it is accelerated. `Standard`
/// runs the two starts of earlier releases (the superposition of atomic
/// densities and the uniformly filled valence shell) with the requested
/// accelerator, and is the default. It can stop on a higher solution: a
/// TiH2 triplet whose energy jumped 13.8 meV when an atom moved by 1e-4
/// Angstrom, an O-H radical stretched past 6 Angstrom that came back as the
/// wrong spin arrangement or as an O+ H- ion pair, eV above the neutral one.
/// `Extended` adds a third start, the separated neutral atoms in their
/// high-spin states with the atomic spins pointed to give the molecule's
/// spin, and runs every start with plain CDIIS as well as with the requested
/// accelerator; each converged run is tested for UHF instability and
/// followed down if it has one, and the lowest of all six is kept, so the
/// result is never above the `Standard` one. It costs
/// about three times as many SCF runs, for open shells only; closed shells
/// are unaffected by the setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenShellSearch {
    /// Two starts with the requested accelerator (the behaviour of 0.3.0).
    #[default]
    Standard,
    /// Three starts, each with the requested accelerator and with CDIIS.
    Extended,
}

impl OpenShellSearch {
    /// Parse `"standard"` or `"extended"`, ignoring case and surrounding space.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "standard" => Some(Self::Standard),
            "extended" => Some(Self::Extended),
            _ => None,
        }
    }
}

/// One open-shell SCF start: the two spin densities, and the accelerator to
/// converge them with.
pub(crate) type OpenShellStart = (Matrix, Matrix, ScfAccelerator);

/// The accelerators an open-shell SCF is run with: the caller's, and under
/// [`OpenShellSearch::Extended`] plain CDIIS as well. A-DIIS and CDIIS settle on different fixed points often enough --
/// a TiH2 triplet whose default run stopped 13.8 meV above the solution
/// CDIIS alone reaches -- that keeping the lower of the two is the cheap
/// way to honour "lowest solution".
pub(crate) fn open_shell_accelerators(
    requested: ScfAccelerator,
    search: OpenShellSearch,
) -> Vec<ScfAccelerator> {
    // Plain iteration (`accelerator = None`, `use_diis = false`) is a request
    // to run without DIIS at all, so the extended search keeps it too and only
    // adds starts.
    if search == OpenShellSearch::Standard
        || requested == ScfAccelerator::Cdiis
        || requested == ScfAccelerator::None
    {
        vec![requested]
    } else {
        vec![requested, ScfAccelerator::Cdiis]
    }
}

/// Spin densities of the separated neutral atoms, each in its own Hund
/// ground configuration, with the atomic spins pointed up or down so that
/// they add to the molecule's `n_alpha - n_beta`.
///
/// It is the start that knows what a stretched bond dissociates to. On a
/// long O-H the other starts can settle on an O+ H- ion pair or on the wrong
/// arrangement of the oxygen spins, some eV above the neutral O triplet plus
/// H doublet that this start puts in place from the first iteration.
///
/// Each atom's configuration comes from the diagonal of the superposition of
/// atomic densities (`sad`), which already holds the engine's free-atom
/// occupation of each valence AO (s before p, empty d on a main-group atom
/// with a d basis, the metal's d count). Every AO with `n` electrons gets
/// `min(n, 1)` alpha and the rest beta: the spherically averaged Hund
/// configuration (carbon s(1,1) p(2/3,0), two unpaired electrons). The
/// atomic spins are then signed by an exact subset choice so that their sum
/// is as close to the target as the atoms allow, and any remaining
/// difference in each channel, from a net charge or an unreachable target,
/// is spread over the AOs with room for it, so no AO holds more than one
/// electron of either spin.
pub(crate) fn high_spin_atoms(
    sad: &Matrix,
    shells: &[(usize, usize, f64)],
    n_alpha: usize,
    n_beta: usize,
) -> (Matrix, Matrix) {
    let nao = sad.rows;
    let atoms: Vec<(usize, usize)> = shells
        .iter()
        .filter(|(_, norb, _)| *norb > 0)
        .map(|&(offset, norb, _)| (offset, norb))
        .collect();
    let occupation = |mu: usize| sad[(mu, mu)].clamp(0.0, 2.0);
    // Each atom's unpaired-electron count (alpha minus beta), a whole number.
    let spins: Vec<i64> = atoms
        .iter()
        .map(|&(offset, norb)| {
            let s: f64 = (offset..offset + norb)
                .map(|mu| {
                    let n = occupation(mu);
                    let a = n.min(1.0);
                    a - (n - a)
                })
                .sum();
            s.round() as i64
        })
        .collect();
    let target = n_alpha as i64 - n_beta as i64;
    let up = choose_spin_signs(&spins, target);
    let mut pa = Matrix::zeros(nao, nao);
    let mut pb = Matrix::zeros(nao, nao);
    for (k, &(offset, norb)) in atoms.iter().enumerate() {
        for mu in offset..offset + norb {
            let n = occupation(mu);
            let (major, minor) = (n.min(1.0), n - n.min(1.0));
            let (a, b) = if up[k] {
                (major, minor)
            } else {
                (minor, major)
            };
            pa[(mu, mu)] = a;
            pb[(mu, mu)] = b;
        }
    }
    fit_to_count(&mut pa, n_alpha);
    fit_to_count(&mut pb, n_beta);
    (pa, pb)
}

/// Signs for the atomic spins (`true` = up) whose signed sum is closest to
/// `target`, found exactly by a reachable-sums table over the atoms. Ties
/// keep earlier atoms up. Large molecules (where the table would be big) fall
/// back to flipping the largest spins first while the sum stays at or above
/// the target.
fn choose_spin_signs(spins: &[i64], target: i64) -> Vec<bool> {
    let total: i64 = spins.iter().sum();
    let mut up = vec![true; spins.len()];
    // Flipping atom k lowers the sum by 2 * spin_k; we want a set of flips
    // whose spins add up to (total - target) / 2.
    let want = (total - target).max(0);
    if want == 0 {
        return up;
    }
    let cells = (spins.len() as i64).saturating_mul(total.max(1));
    if cells <= 20_000_000 {
        let limit = total.max(0) as usize;
        // reach[s] = Some(k): the sum s of flipped spins is reachable, the
        // last atom added being k.
        let mut reach: Vec<Option<usize>> = vec![None; limit + 1];
        let mut seen = vec![false; limit + 1];
        seen[0] = true;
        for (k, &s) in spins.iter().enumerate() {
            if s <= 0 {
                continue;
            }
            let s = s as usize;
            for sum in (s..=limit).rev() {
                if !seen[sum] && seen[sum - s] {
                    seen[sum] = true;
                    reach[sum] = Some(k);
                }
            }
        }
        // The reachable flipped sum f gives a total of `total - 2 f`.
        let best = (0..=limit)
            .filter(|&f| seen[f])
            .min_by_key(|&f| ((total - 2 * f as i64) - target).abs())
            .unwrap_or(0);
        let mut f = best;
        while f > 0 {
            let k = reach[f].expect("reachable sum has a last atom");
            up[k] = false;
            f -= spins[k] as usize;
        }
        return up;
    }
    let mut order: Vec<usize> = (0..spins.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(spins[k]));
    let mut sum = total;
    for k in order {
        if spins[k] > 0 && sum - 2 * spins[k] >= target {
            up[k] = false;
            sum -= 2 * spins[k];
        }
    }
    up
}

/// Bring a diagonal spin density to `n` electrons without letting any AO go
/// below 0 or above 1: electrons are added where there is room, in
/// proportion to the room, and removed in proportion to what is there.
fn fit_to_count(p: &mut Matrix, n: usize) {
    let rows = p.rows;
    let trace: f64 = (0..rows).map(|i| p[(i, i)]).sum();
    let diff = n as f64 - trace;
    if diff > 1.0e-12 {
        let room: f64 = (0..rows).map(|i| 1.0 - p[(i, i)]).sum();
        if room > 1.0e-12 {
            let f = (diff / room).min(1.0);
            for i in 0..rows {
                let r = 1.0 - p[(i, i)];
                p[(i, i)] += f * r;
            }
        }
    } else if diff < -1.0e-12 && trace > 1.0e-12 {
        let f = n as f64 / trace;
        for i in 0..rows {
            p[(i, i)] *= f;
        }
    }
}

/// Run an SCF from each start, keep the variationally lowest converged
/// solution, and then test that solution for UHF instability.
///
/// DIIS-type accelerators converge to *stationary* points of the UHF energy,
/// and a stationary point can be a saddle: a solution whose energy falls along
/// some orbital rotation. Such a solution satisfies every convergence test and
/// is still not the UHF ground state; on a slightly distorted NO2 radical the
/// default settings used to stop on one 1.3 kcal/mol above the minimum that
/// MOPAC reports, and said it had converged.
///
/// `escape` is the stability test ([`uhf_instability_escape`], or
/// [`rhf_instability_escape`] for a closed shell, with the engine's own Fock
/// builder; a start is then a pair of spin densities or a total density). When it finds a descent direction it returns a start on
/// the far side of the saddle; the SCF is rerun from there and the new solution
/// replaces the old one if it is lower by more than [`STABILITY_GAIN_EV`]. This
/// repeats at most [`STABILITY_ROUNDS`] times. A solution that passes the test
/// is returned unchanged, so stable cases give exactly the result they gave
/// before the test existed.
///
/// A converged candidate is always preferred to one that stopped without
/// converging, whatever their energies. A start that fails is not fatal while
/// another succeeds; the first error is returned only if every start fails.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stable_lowest_solution<R, S>(
    starts: Vec<S>,
    mut solve: impl FnMut(S) -> Result<R>,
    energy: impl Fn(&R) -> f64,
    converged: impl Fn(&R) -> bool,
    mut escape: impl FnMut(&R) -> Result<Option<S>>,
    escape_every: bool,
) -> Result<R> {
    debug_assert!(!starts.is_empty());
    let better = |candidate: &R, current: &Option<R>| match current {
        Some(current) => match (converged(candidate), converged(current)) {
            (true, false) => true,
            (false, true) => false,
            _ => energy(candidate) < energy(current) - 1.0e-9,
        },
        None => true,
    };
    let mut best: Option<R> = None;
    let mut first_error = None;
    for start in starts {
        match solve(start) {
            Ok(mut candidate) => {
                // Under `escape_every` (the extended open-shell search) every
                // converged candidate is tested for instability before the
                // lowest is chosen. Otherwise a candidate that is the lowest
                // only before escaping can hide a lower solution that another
                // start reaches by escaping, and the wider search would end
                // above the narrower one.
                if escape_every && converged(&candidate) {
                    candidate = descend(candidate, &mut solve, &energy, &converged, &mut escape)?;
                }
                if better(&candidate, &best) {
                    best = Some(candidate);
                }
            }
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    let best = match (best, first_error) {
        (Some(result), _) => result,
        (None, Some(error)) => return Err(error),
        (None, None) => unreachable!("stable_lowest_solution was given no starts"),
    };
    if escape_every || !converged(&best) {
        return Ok(best);
    }
    descend(best, &mut solve, &energy, &converged, &mut escape)
}

/// Follow the stability escape from one converged solution while each
/// restart lowers the energy.
fn descend<R, S>(
    mut best: R,
    solve: &mut impl FnMut(S) -> Result<R>,
    energy: &impl Fn(&R) -> f64,
    converged: &impl Fn(&R) -> bool,
    escape: &mut impl FnMut(&R) -> Result<Option<S>>,
) -> Result<R> {
    for _ in 0..STABILITY_ROUNDS {
        let Some(start) = escape(&best)? else {
            break;
        };
        match solve(start) {
            Ok(candidate)
                if converged(&candidate)
                    && energy(&candidate) < energy(&best) - STABILITY_GAIN_EV =>
            {
                best = candidate;
            }
            _ => break,
        }
    }
    Ok(best)
}

/// Energy a restart must gain, in eV, to replace the solution it started from.
pub(crate) const STABILITY_GAIN_EV: f64 = 1.0e-6;
/// Most escape-and-reconverge rounds in one stability test.
pub(crate) const STABILITY_ROUNDS: usize = 3;
/// Lowest orbital-Hessian eigenvalue, in eV/rad^2, below which a UHF solution
/// is treated as a saddle. Well clear of the finite-difference noise in the
/// Hessian-vector products (about 1e-6 at the SCF tolerances in use).
pub(crate) const INSTABILITY_EIGENVALUE: f64 = -1.0e-3;
const LANCZOS_STEPS: usize = 50;
const HV_STEP: f64 = 1.0e-4;

/// `(P_alpha, P_beta) -> (F_alpha, F_beta, E_electronic)` for one engine.
pub(crate) type SpinFockEnergy<'a> = dyn Fn(&Matrix, &Matrix) -> Result<(Matrix, Matrix, f64)> + 'a;

/// Real UHF -> UHF internal stability test for an orthonormal-AO model.
///
/// `fock_energy(Pa, Pb)` returns the two spin Fock matrices and the electronic
/// energy for a pair of spin densities. The orbital Hessian of the energy with
/// respect to occupied-virtual rotations is probed by Lanczos with
/// Hessian-vector products from central differences of the orbital gradient
/// `2 F_ai` in the rotated basis, which equals the true Hessian at a stationary
/// point. If its lowest eigenvalue is below [`INSTABILITY_EIGENVALUE`], the
/// energy of the unrelaxed determinant rotated along that eigenvector is scanned
/// in both directions and the lowest point, if it lies below the starting
/// energy, is returned as a new pair of spin densities. Otherwise `None`.
pub(crate) fn uhf_instability_escape(
    pa: &Matrix,
    pb: &Matrix,
    n_alpha: usize,
    n_beta: usize,
    fock_energy: &SpinFockEnergy,
) -> Result<Option<(Matrix, Matrix)>> {
    let n = pa.rows;
    let (fa, fb, e0) = fock_energy(pa, pb)?;
    let (_, ca) = crate::linalg::symmetric_eigen(&fa)?;
    let (_, cb) = crate::linalg::symmetric_eigen(&fb)?;
    let dim_a = n_alpha * (n - n_alpha);
    let dim_b = n_beta * (n - n_beta);
    let dim = dim_a + dim_b;
    if dim == 0 {
        return Ok(None);
    }
    let rotate = |x: &[f64]| -> (Matrix, Matrix) {
        let ra = ca.matmul(&antisymmetric_exp(n, n_alpha, &x[..dim_a]));
        let rb = cb.matmul(&antisymmetric_exp(n, n_beta, &x[dim_a..]));
        (
            ra.leading_columns_gram(n_alpha, 1.0),
            rb.leading_columns_gram(n_beta, 1.0),
        )
    };
    let gradient = |x: &[f64]| -> Result<Vec<f64>> {
        let ra = ca.matmul(&antisymmetric_exp(n, n_alpha, &x[..dim_a]));
        let rb = cb.matmul(&antisymmetric_exp(n, n_beta, &x[dim_a..]));
        let qa = ra.leading_columns_gram(n_alpha, 1.0);
        let qb = rb.leading_columns_gram(n_beta, 1.0);
        let (ga, gb, _) = fock_energy(&qa, &qb)?;
        let ma = ra.transpose().matmul(&ga).matmul(&ra);
        let mb = rb.transpose().matmul(&gb).matmul(&rb);
        let mut g = Vec::with_capacity(dim);
        for i in 0..n_alpha {
            for a in n_alpha..n {
                g.push(2.0 * ma[(a, i)]);
            }
        }
        for i in 0..n_beta {
            for a in n_beta..n {
                g.push(2.0 * mb[(a, i)]);
            }
        }
        Ok(g)
    };
    let Some(y) = lowest_orbital_hessian_mode(dim, &gradient)? else {
        return Ok(None);
    };
    let energy_of = |x: &[f64]| -> Result<f64> {
        let (qa, qb) = rotate(x);
        Ok(fock_energy(&qa, &qb)?.2)
    };
    let Some(mut x) = scan_rotation(&y, e0, |x| Ok((energy_of(x)?, x.to_vec())))? else {
        return Ok(None);
    };
    // Carry on downhill from the best point on that line before handing the
    // density back. A DIIS-type SCF started just past a saddle can return to
    // the saddle it left -- a TiH2 triplet did, 72 meV above the minimum, after
    // every restart -- so the start is taken well into the lower basin with a
    // few steepest-descent steps in orbital-rotation space, each with a
    // backtracking line search. It stops when a step no longer lowers the
    // energy.
    let mut e = energy_of(&x)?;
    for _ in 0..DESCENT_STEPS {
        let g = gradient(&x)?;
        let norm = dot(&g, &g).sqrt();
        if norm < 1.0e-6 {
            break;
        }
        let mut step = 0.2 / norm;
        let mut moved = false;
        for _ in 0..8 {
            let trial: Vec<f64> = x.iter().zip(&g).map(|(xi, gi)| xi - step * gi).collect();
            let et = energy_of(&trial)?;
            if et < e - 1.0e-9 {
                moved = e - et > 1.0e-7;
                x = trial;
                e = et;
                break;
            }
            step *= 0.5;
        }
        if !moved {
            break;
        }
    }
    Ok(Some(rotate(&x)))
}

/// Steepest-descent steps taken after an instability escape's line scan.
const DESCENT_STEPS: usize = 300;

/// `P -> (F, E_electronic)` of a closed-shell model with `P` the total density.
pub(crate) type ClosedFockEnergy<'a> = dyn Fn(&Matrix) -> Result<(Matrix, f64)> + 'a;

/// Real RHF -> RHF (singlet) internal stability test for an orthonormal-AO
/// model, the closed-shell counterpart of [`uhf_instability_escape`]: the
/// same rotation is applied to both spins, so the escape stays a closed shell.
/// Returns the total density of a lower closed-shell determinant, or `None`.
pub(crate) fn rhf_instability_escape(
    p: &Matrix,
    n_occ: usize,
    fock_energy: &ClosedFockEnergy,
) -> Result<Option<Matrix>> {
    let n = p.rows;
    let (f, e0) = fock_energy(p)?;
    let (_, c) = crate::linalg::symmetric_eigen(&f)?;
    let dim = n_occ * (n - n_occ);
    if dim == 0 {
        return Ok(None);
    }
    let gradient = |x: &[f64]| -> Result<Vec<f64>> {
        let r = c.matmul(&antisymmetric_exp(n, n_occ, x));
        let q = r.leading_columns_gram(n_occ, 2.0);
        let (g, _) = fock_energy(&q)?;
        let m = r.transpose().matmul(&g).matmul(&r);
        let mut out = Vec::with_capacity(dim);
        for i in 0..n_occ {
            for a in n_occ..n {
                out.push(4.0 * m[(a, i)]);
            }
        }
        Ok(out)
    };
    let Some(y) = lowest_orbital_hessian_mode(dim, &gradient)? else {
        return Ok(None);
    };
    scan_rotation(&y, e0, |x| {
        let q = c
            .matmul(&antisymmetric_exp(n, n_occ, x))
            .leading_columns_gram(n_occ, 2.0);
        let (_, e) = fock_energy(&q)?;
        Ok((e, q))
    })
}

/// Lowest eigenvector of the orbital Hessian, by Lanczos with full
/// reorthogonalisation from a fixed start vector, Hessian-vector products from
/// central differences of `gradient`. `Some(unit vector)` only when its
/// eigenvalue is below [`INSTABILITY_EIGENVALUE`].
fn lowest_orbital_hessian_mode(
    dim: usize,
    gradient: &dyn Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<Option<Vec<f64>>> {
    let hv = |v: &[f64]| -> Result<Vec<f64>> {
        let plus: Vec<f64> = v.iter().map(|t| HV_STEP * t).collect();
        let minus: Vec<f64> = v.iter().map(|t| -HV_STEP * t).collect();
        let gp = gradient(&plus)?;
        let gm = gradient(&minus)?;
        Ok(gp
            .iter()
            .zip(&gm)
            .map(|(p, m)| (p - m) / (2.0 * HV_STEP))
            .collect())
    };
    let steps = LANCZOS_STEPS.min(dim);
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(steps);
    let mut alpha = Vec::with_capacity(steps);
    let mut beta: Vec<f64> = Vec::with_capacity(steps);
    let mut v = deterministic_unit_vector(dim);
    for k in 0..steps {
        let mut w = hv(&v)?;
        let a = dot(&w, &v);
        alpha.push(a);
        q.push(v.clone());
        for qj in &q {
            let c = dot(&w, qj);
            for (wi, qi) in w.iter_mut().zip(qj) {
                *wi -= c * qi;
            }
        }
        let b = dot(&w, &w).sqrt();
        if k + 1 == steps || b.is_nan() || b <= 1.0e-10 {
            break;
        }
        beta.push(b);
        v = w.iter().map(|t| t / b).collect();
    }
    let m = alpha.len();
    let mut t = Matrix::zeros(m, m);
    for i in 0..m {
        t[(i, i)] = alpha[i];
        if i + 1 < m {
            t[(i, i + 1)] = beta[i];
            t[(i + 1, i)] = beta[i];
        }
    }
    let (theta, s) = crate::linalg::symmetric_eigen(&t)?;
    if theta[0].is_nan() || theta[0] >= INSTABILITY_EIGENVALUE {
        return Ok(None);
    }
    let mut y = vec![0.0; dim];
    for (j, qj) in q.iter().enumerate() {
        for (yi, qi) in y.iter_mut().zip(qj) {
            *yi += s[(j, 0)] * qi;
        }
    }
    let norm = dot(&y, &y).sqrt();
    for t in &mut y {
        *t /= norm;
    }
    Ok(Some(y))
}

/// Scan the unrelaxed determinant along `+-y` and return the lowest point's
/// densities if it is below `e0` by more than [`STABILITY_GAIN_EV`].
fn scan_rotation<T>(
    y: &[f64],
    e0: f64,
    energy_at: impl Fn(&[f64]) -> Result<(f64, T)>,
) -> Result<Option<T>> {
    let mut best: Option<(f64, T)> = None;
    for sign in [1.0, -1.0] {
        for step in [0.05, 0.1, 0.2, 0.3, 0.45, 0.6] {
            let x: Vec<f64> = y.iter().map(|t| sign * step * t).collect();
            let (e, value) = energy_at(&x)?;
            let lower = match &best {
                Some((eb, _)) => e < *eb,
                None => true,
            };
            if e.is_finite() && lower {
                best = Some((e, value));
            }
        }
    }
    Ok(match best {
        Some((e, value)) if e < e0 - STABILITY_GAIN_EV => Some(value),
        _ => None,
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn deterministic_unit_vector(dim: usize) -> Vec<f64> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut v: Vec<f64> = (0..dim)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect();
    let norm = dot(&v, &v).sqrt();
    for t in &mut v {
        *t /= norm;
    }
    v
}

/// `exp(K)` for the antisymmetric MO-basis generator with occupied-virtual block
/// `K[a][i] = x[i * n_virt + (a - n_occ)]`, `K[i][a] = -K[a][i]`, by scaling and
/// squaring a Taylor series.
fn antisymmetric_exp(n: usize, n_occ: usize, x: &[f64]) -> Matrix {
    let n_virt = n - n_occ;
    let mut k = Matrix::zeros(n, n);
    for i in 0..n_occ {
        for a in 0..n_virt {
            let v = x[i * n_virt + a];
            k[(n_occ + a, i)] = v;
            k[(i, n_occ + a)] = -v;
        }
    }
    let norm = k.as_slice().iter().map(|t| t * t).sum::<f64>().sqrt();
    let mut squarings = 0;
    let mut scale = 1.0;
    while norm * scale > 0.25 {
        scale *= 0.5;
        squarings += 1;
    }
    for t in k.as_mut_slice() {
        *t *= scale;
    }
    let mut result = Matrix::identity(n);
    let mut term = Matrix::identity(n);
    for order in 1..=12 {
        term = term.matmul(&k);
        for t in term.as_mut_slice() {
            *t /= order as f64;
        }
        for (r, t) in result.as_mut_slice().iter_mut().zip(term.as_slice()) {
            *r += t;
        }
    }
    for _ in 0..squarings {
        result = result.matmul(&result);
    }
    result
}

/// The convergence aids an SCF caller can set that change only the path to a
/// solution, never the solution itself: a virtual-space level shift, density
/// damping and an annealed penalty on chosen diagonal elements (the metal d
/// orbitals). Shared by the CNDO/2, INDO, MINDO/3 and ZINDO/S loops, which
/// work in an orthonormal (ZDO) basis, so the projector form of the shift
/// applies as written.
#[derive(Clone, Debug)]
pub(crate) struct PathControls {
    pub level_shift_ev: f64,
    pub damping: f64,
    pub penalty_aos: Vec<usize>,
    pub penalty_start_ev: f64,
    pub penalty_iters: usize,
}

impl PathControls {
    /// Check the caller's values and resolve the damping fraction. An explicit
    /// `damping` applies with or without an accelerator; zero means none,
    /// except under plain iteration, which oscillates undamped and so takes
    /// 0.20. `penalty_aos` are the d orbitals the penalty would raise; a
    /// penalty asked for a molecule with none is refused.
    pub(crate) fn new(
        settings: &ScfSettings,
        accelerator: ScfAccelerator,
        penalty_aos: Vec<usize>,
    ) -> Result<Self> {
        validate_scf_settings(settings)?;
        if settings.penalty_start_ev > 0.0 && penalty_aos.is_empty() {
            return Err(XndoError::InvalidInput(
                "d_penalty_start acts on transition-metal d orbitals, and this molecule has none"
                    .into(),
            ));
        }
        let damping = if settings.damping == 0.0 && accelerator == ScfAccelerator::None {
            0.20
        } else {
            settings.damping
        };
        Ok(Self {
            level_shift_ev: settings.level_shift_ev,
            damping,
            penalty_aos,
            penalty_start_ev: settings.penalty_start_ev,
            penalty_iters: settings.penalty_iters,
        })
    }

    /// The penalty applied at (zero-based) iteration `iter`, linearly annealed
    /// from `penalty_start_ev` to zero over `penalty_iters` iterations.
    fn penalty(&self, iter: usize) -> f64 {
        if self.penalty_aos.is_empty() || self.penalty_start_ev <= 0.0 {
            return 0.0;
        }
        let frac = 1.0 - (iter as f64) / (self.penalty_iters.max(1) as f64);
        self.penalty_start_ev * frac.max(0.0)
    }

    /// Whether iteration `iter` still diagonalises a penalised Fock matrix;
    /// such an iteration may not be accepted as converged.
    pub(crate) fn penalty_active(&self, iter: usize) -> bool {
        self.penalty(iter) > 0.0
    }

    /// The matrix to diagonalise at iteration `iter`: `F + shift (I - P/n)`,
    /// with `P` the density of this spin channel and `n` its occupation per
    /// orbital (2 for RHF, 1 for each UHF channel), plus the penalty on the
    /// chosen diagonal elements. At self-consistency `P/n` is the projector
    /// onto the occupied orbitals, so the shift moves only virtual
    /// eigenvalues and leaves every eigenvector, and so the solution, as it is.
    pub(crate) fn fock_to_diagonalise(
        &self,
        mut f: Matrix,
        p: &Matrix,
        occupation: f64,
        iter: usize,
    ) -> Matrix {
        let n = f.rows;
        if self.level_shift_ev != 0.0 {
            let shift = self.level_shift_ev;
            for i in 0..n {
                for j in 0..n {
                    let ident = if i == j { 1.0 } else { 0.0 };
                    f[(i, j)] += shift * (ident - p[(i, j)] / occupation);
                }
            }
        }
        let pen = self.penalty(iter);
        if pen > 0.0 {
            for &k in &self.penalty_aos {
                f[(k, k)] += pen;
            }
        }
        f
    }

    /// `(1 - damping) P_new + damping P_old`.
    pub(crate) fn damp(&self, raw: Matrix, old: &Matrix) -> Matrix {
        if self.damping <= 0.0 {
            return raw;
        }
        let mut out = raw;
        for (n, o) in out.as_mut_slice().iter_mut().zip(old.as_slice()) {
            *n = (1.0 - self.damping) * *n + self.damping * *o;
        }
        out
    }
}

/// The SCF settings every engine checks before it starts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScfSettings {
    pub e_tol_ev: f64,
    pub p_tol: f64,
    pub max_scf: usize,
    pub adiis_switch: f64,
    pub level_shift_ev: f64,
    pub damping: f64,
    pub penalty_start_ev: f64,
    pub penalty_iters: usize,
}

/// Refuse settings that are not numbers or cannot work, so they fail with
/// their own name rather than as an SCF that "did not converge": a tolerance
/// that is not a positive number can never be met; a negative level shift
/// lowers the virtual orbitals and swaps them with the occupied ones; a
/// damping fraction of one freezes the density; a d penalty with no start
/// value would do nothing, and one that lasts the whole iteration budget
/// forbids convergence.
pub(crate) fn validate_scf_settings(s: &ScfSettings) -> Result<()> {
    let invalid = |message: String| Err(XndoError::InvalidInput(message));
    if s.max_scf == 0 {
        return invalid("max_scf must be at least 1".into());
    }
    if !(s.e_tol_ev.is_finite() && s.e_tol_ev > 0.0) {
        return invalid(format!(
            "e_tol must be a positive number, got {}",
            s.e_tol_ev
        ));
    }
    if !(s.p_tol.is_finite() && s.p_tol > 0.0) {
        return invalid(format!("p_tol must be a positive number, got {}", s.p_tol));
    }
    if !(s.adiis_switch.is_finite() && s.adiis_switch >= 0.0) {
        return invalid(format!(
            "adiis_switch must be a non-negative number, got {}",
            s.adiis_switch
        ));
    }
    if !(s.level_shift_ev.is_finite() && s.level_shift_ev >= 0.0) {
        return invalid(format!(
            "level_shift_ev must be a non-negative number of eV, got {}",
            s.level_shift_ev
        ));
    }
    if !(0.0..1.0).contains(&s.damping) {
        return invalid(format!("damping must lie in [0, 1), got {}", s.damping));
    }
    if !(s.penalty_start_ev.is_finite() && s.penalty_start_ev >= 0.0) {
        return invalid(format!(
            "d_penalty_start must be finite and non-negative, got {}",
            s.penalty_start_ev
        ));
    }
    if s.penalty_iters > 0 && s.penalty_start_ev == 0.0 {
        return invalid(
            "d_penalty_iters is set but d_penalty_start is zero, so there is no penalty to anneal"
                .into(),
        );
    }
    if s.penalty_start_ev > 0.0 && s.penalty_iters >= s.max_scf {
        return invalid(format!(
            "d_penalty_iters ({}) must be below max_scf ({}): no iteration with the penalty on may count as converged",
            s.penalty_iters, s.max_scf
        ));
    }
    Ok(())
}

/// Split a total density into spin channels, putting the excess spin where
/// there is room for it.
///
/// The closed-shell part is `P/2` in each channel; the `n_alpha - n_beta`
/// excess electrons go into alpha, spread over the AOs in proportion to
///
/// ```text
///     cap_mu = min(P_mu, 2 - P_mu)
/// ```
///
/// which is exactly how much spin polarisation AO `mu` can carry: an empty AO
/// has nothing to polarise, a doubly occupied one has no room, and the most an
/// AO in between can hold is whichever of those two is smaller. Weighting by it
/// automatically keeps `0 <= P_beta` and `P_alpha <= 1` per AO without a
/// separate clamp.
///
/// **Why not in proportion to `P` itself.** That is what this did before, and
/// it is backwards: it puts the *largest* share of the unpaired spin on the
/// *most* occupied AO. For a carbon in a planar radical that is the doubly
/// occupied 2s, so the guess arrives carrying a hole in the sigma system, and
/// the iteration converges to an aufbau solution with the odd electron in a
/// C-H antibonding orbital instead of the out-of-plane p. Planar methyl came
/// out 3.07 eV above the MOPAC7 MINDO/3 answer that way, with a p_z spin
/// population of exactly zero where the oracle has 1.0. Nothing downstream can
/// recover from it -- every accelerator and every damping factor reached the
/// same wrong fixed point, because it is a real fixed point, just not the
/// lowest one. Distorting the molecule out of plane, which lets the p mix and
/// destroys the trap, made the same code agree to 6.7e-4 eV.
///
/// The rule has no free parameters and is not fitted to that case: applied to a
/// free atom it reproduces Hund's rule exactly. Carbon gets `s(1,1) p(2/3,0)`,
/// nitrogen `s(1,1) p(1,0)`, oxygen `s(1,1) p(1,1/3)` -- the spherically
/// averaged maximum-multiplicity configurations, which is what "put the excess
/// spin where there are holes" means for an isolated atom.
///
/// A closed-shell system is untouched: `n_alpha == n_beta` gives `P/2` in each
/// channel, the same as before.
pub(crate) fn split_by_spin(total: &Matrix, n_alpha: usize, n_beta: usize) -> (Matrix, Matrix) {
    let mut pa = total.clone();
    for value in pa.as_mut_slice() {
        *value *= 0.5;
    }
    let mut pb = pa.clone();
    let excess = n_alpha as f64 - n_beta as f64;
    if excess.abs() < 1.0e-12 {
        return (pa, pb);
    }
    let n = total.rows;
    let cap: Vec<f64> = (0..n)
        .map(|i| total[(i, i)].min(2.0 - total[(i, i)]).max(0.0))
        .collect();
    let capacity: f64 = cap.iter().sum();
    if capacity <= 0.0 {
        // No AO can carry spin (every one empty or exactly doubly occupied).
        // Nothing better is available, so leave the channels equal and let the
        // first diagonalisation separate them.
        return (pa, pb);
    }
    // Clamped at 1: if the guess cannot hold all the requested spin, carry what
    // it can rather than pushing an AO past single occupancy.
    let fill = (excess.abs() / capacity).min(1.0);
    let sign = excess.signum();
    for i in 0..n {
        let s = sign * fill * cap[i];
        pa[(i, i)] += 0.5 * s;
        pb[(i, i)] -= 0.5 * s;
    }
    (pa, pb)
}

/// One SCF convergence accelerator, driving the A-DIIS then CDIIS policy.
///
/// Every engine follows the same recipe, so it lives here once: feed the plain
/// Fock built from the current density, get back the Fock to diagonalise.
///
/// A-DIIS (Hu & Yang 2010) runs while the commutator norm is above `switch`,
/// because far from convergence CDIIS can extrapolate onto a saddle; CDIIS takes
/// over below it, because it converges faster once the error is small.
pub(crate) struct Accelerator {
    mode: ScfAccelerator,
    switch: f64,
    keep_densities: bool,
    history: AccelHistory,
}

impl Accelerator {
    /// Accelerator for a single (closed-shell) Fock/density pair.
    pub(crate) fn new(nao: usize, mode: ScfAccelerator, switch: f64, budget_mb: usize) -> Self {
        Self::build(nao, 1, mode, switch, budget_mb)
    }

    /// Accelerator for a spin-unrestricted pair of channels.
    ///
    /// The two channels go into **one** history with **one** set of
    /// coefficients, because they are not independent: `F_alpha` is built from
    /// the total density and so depends on `P_beta` as well. Extrapolating each
    /// channel against its own history would drive them to points that are not
    /// mutually consistent. Stacking `[F_a; F_b]`, `[P_a; P_b]` and
    /// `[[F_a,P_a]; [F_b,P_b]]` and running the ordinary machinery on the stack
    /// is the textbook UHF-DIIS error vector.
    ///
    /// A-DIIS works on the stack unchanged, and needs no new energy functional
    /// to do so: the Frobenius product of the stacks is
    /// `Tr[P_a F_a] + Tr[P_b F_b]`, which is exactly the pairing the UHF energy
    /// uses, just as the single-channel product is the pairing RHF uses. (An
    /// earlier comment in `scf.rs` claimed otherwise and left UHF unaccelerated
    /// by default.)
    pub(crate) fn new_uhf(nao: usize, mode: ScfAccelerator, switch: f64, budget_mb: usize) -> Self {
        Self::build(nao, 2, mode, switch, budget_mb)
    }

    /// `channels` is 1 for RHF, 2 for UHF; a slot holds that many Fock matrices,
    /// that many error matrices, and (for A-DIIS) that many densities.
    ///
    /// When the memory budget cannot hold even a depth-2 A-DIIS history, this
    /// degrades to CDIIS rather than blowing the budget: the weaker accelerator
    /// reaches the same fixed point.
    fn build(
        nao: usize,
        channels: usize,
        mode: ScfAccelerator,
        switch: f64,
        budget_mb: usize,
    ) -> Self {
        let mut keep_densities = mode == ScfAccelerator::AdiisCdiis;
        if keep_densities && !diis_depth_fits(nao, 3 * channels, budget_mb) {
            keep_densities = false;
        }
        let mode = if mode == ScfAccelerator::AdiisCdiis && !keep_densities {
            ScfAccelerator::Cdiis
        } else {
            mode
        };
        let depth = diis_depth(
            nao,
            if keep_densities { 3 } else { 2 } * channels,
            budget_mb,
        );
        Self {
            mode,
            switch,
            keep_densities,
            history: AccelHistory::new(depth, keep_densities),
        }
    }

    /// Effective history depth after the memory budget is applied; reported by
    /// the `XNDO_TIMING` trace.
    pub(crate) fn depth(&self) -> usize {
        self.history.depth
    }

    /// Consume the plain Fock and the density it was built from; return the Fock
    /// to diagonalise.
    pub(crate) fn step(&mut self, fock: Matrix, density: &Matrix) -> Matrix {
        if self.mode == ScfAccelerator::None {
            return fock;
        }
        let error = commutator(&fock, density);
        self.extrapolate(fock, error, density.clone())
    }

    /// The spin-unrestricted step: both channels, one extrapolation.
    pub(crate) fn step_uhf(
        &mut self,
        fa: Matrix,
        fb: Matrix,
        pa: &Matrix,
        pb: &Matrix,
    ) -> (Matrix, Matrix) {
        if self.mode == ScfAccelerator::None {
            return (fa, fb);
        }
        let nao = fa.rows;
        let error = stack_channels(&commutator(&fa, pa), &commutator(&fb, pb));
        let fock = stack_channels(&fa, &fb);
        let density = stack_channels(pa, pb);
        let out = self.extrapolate(fock, error, density);
        split_channels(&out, nao)
    }

    /// Shared tail of `step` / `step_uhf`: push the iterate and extrapolate.
    fn extrapolate(&mut self, fock: Matrix, error: Matrix, density: Matrix) -> Matrix {
        // An iterate whose density commutes with its own Fock matrix carries
        // no direction for DIIS, and kept in the history it is a trap: every
        // later extrapolation puts all its weight on that zero-error entry and
        // hands back the same Fock matrix, so the density stops changing and
        // the loop reports convergence on a density that is not
        // self-consistent. A start proportional to the identity on every
        // atom's valence shell (the uniform open-shell start for a
        // hydrocarbon radical or an Fe3 cluster) is exactly such an iterate.
        // Diagonalise its plain Fock matrix and leave it out of the history.
        let scale = fock.frobenius_dot(&fock).sqrt().max(1.0);
        if error.frobenius_dot(&error).sqrt() <= 1.0e-12 * scale {
            return fock;
        }
        let error_norm = self
            .history
            .push(fock, error, self.keep_densities.then_some(density))
            .sqrt();
        let extrapolated = if self.mode == ScfAccelerator::AdiisCdiis && error_norm > self.switch {
            self.history.adiis()
        } else {
            self.history.cdiis()
        };
        // No usable extrapolation (a singular Gram matrix, or a single-entry
        // history): fall back to the newest plain Fock.
        extrapolated.unwrap_or_else(|| self.history.focks[self.history.len() - 1].clone())
    }
}

/// Stack two `nao x nao` spin channels into one `2nao x nao` matrix.
fn stack_channels(a: &Matrix, b: &Matrix) -> Matrix {
    let nao = a.rows;
    let mut out = Matrix::zeros(2 * nao, a.cols);
    out.as_mut_slice()[..nao * a.cols].copy_from_slice(a.as_slice());
    out.as_mut_slice()[nao * a.cols..].copy_from_slice(b.as_slice());
    out
}

/// Inverse of [`stack_channels`].
fn split_channels(stacked: &Matrix, nao: usize) -> (Matrix, Matrix) {
    let cols = stacked.cols;
    let mut a = Matrix::zeros(nao, cols);
    let mut b = Matrix::zeros(nao, cols);
    a.as_mut_slice()
        .copy_from_slice(&stacked.as_slice()[..nao * cols]);
    b.as_mut_slice()
        .copy_from_slice(&stacked.as_slice()[nao * cols..]);
    (a, b)
}

/// Hard cap on the DIIS history, independent of the memory budget.
pub(crate) const MAX_DIIS_DEPTH: usize = 8;

/// Effective DIIS depth under the configured memory budget.
///
/// A depth-`k` history holds `k` Fock matrices, `k` error matrices and (for
/// A-DIIS) `k` densities  `3 k nao2` doubles. At `nao = 4800` the full depth
/// is 4.4 GiB, which is an out-of-memory abort on most machines; trimming the
/// depth costs a few extra iterations instead. Never drops below 2, the
/// minimum for any extrapolation.
pub(crate) fn diis_depth(nao: usize, matrices_per_slot: usize, budget_mb: usize) -> usize {
    if budget_mb == 0 {
        return MAX_DIIS_DEPTH;
    }
    let per_slot = slot_bytes(nao, matrices_per_slot);
    if per_slot == 0 {
        return MAX_DIIS_DEPTH;
    }
    let budget = budget_mb.saturating_mul(1024 * 1024);
    (budget / per_slot).clamp(2, MAX_DIIS_DEPTH)
}

pub(crate) fn slot_bytes(nao: usize, matrices_per_slot: usize) -> usize {
    matrices_per_slot
        .saturating_mul(nao)
        .saturating_mul(nao)
        .saturating_mul(std::mem::size_of::<f64>())
}

/// Whether the minimum useful history (depth 2) fits the budget.
pub(crate) fn diis_depth_fits(nao: usize, matrices_per_slot: usize, budget_mb: usize) -> bool {
    // Saturating: a huge budget or basis must not wrap around (found by the
    // Kani proof below; it overflowed for budgets above 2^44 MiB).
    budget_mb == 0
        || slot_bytes(nao, matrices_per_slot).saturating_mul(2)
            <= budget_mb.saturating_mul(1024 * 1024)
}

/// Whether `P` is self-consistent with its own (unextrapolated) Fock
/// matrix: `max |[F(P), P]| <= 100 p_tol`.
///
/// The ZDO loops test convergence on the change of the density made from the
/// *extrapolated* Fock matrix. Late in an A-DIIS run that density can stop
/// moving while the commutator with the plain Fock matrix is still large: a
/// CuO doublet under ZINDO/S was accepted with `|[F,P]| = 3.5e-5` and an
/// energy 1.1e-5 eV (a thousand times `e_tol`) above the solution, so its
/// energy jittered under 1e-8 Angstrom moves. A loop that meets the density
/// and energy tests carries on until this holds too.
pub(crate) fn self_consistent(f: &Matrix, p: &Matrix, p_tol: f64) -> bool {
    commutator(f, p)
        .as_slice()
        .iter()
        .all(|v| v.abs() <= SELF_CONSISTENCY_FACTOR * p_tol)
}

/// See [`self_consistent`].
pub(crate) const SELF_CONSISTENCY_FACTOR: f64 = 100.0;

/// DIIS error `[F,P] = FP  PF`.
///
/// `F` and `P` are both symmetric, so `PF = (FP)T` and the second `O(nao3)`
/// matrix product is redundant: form `FP` once and antisymmetrize it in place.
pub(crate) fn commutator(f: &Matrix, p: &Matrix) -> Matrix {
    debug_assert_eq!(f.rows, p.rows);
    let mut e = f.matmul(p);
    let n = e.rows;
    let data = e.as_mut_slice();
    for i in 0..n {
        data[i * n + i] = 0.0;
        for j in 0..i {
            let upper = data[j * n + i];
            let lower = data[i * n + j];
            data[i * n + j] = lower - upper;
            data[j * n + i] = upper - lower;
        }
    }
    e
}

/// Rolling history for the SCF convergence accelerators.
///
/// The Gram matrices the extrapolators need, `b[i][j] = <E_i,E_j>` for CDIIS
/// and `m[i][j] = <D_i,F_j>` for A-DIIS, are maintained **incrementally**:
/// only the new row and column are evaluated each iteration (`2k - 1` dot
/// products instead of `2k^2`), and the A-DIIS difference matrices `D_i - D_n`
/// and `F_j - F_n` are never materialized. The previous formulation allocated
/// `2k` full `nao x nao` temporaries per iteration, about 416 MiB of allocator churn
/// per iteration at `nao = 1800`, which dominated the SCF wall time.
pub(crate) struct AccelHistory {
    pub(crate) depth: usize,
    pub(crate) keep_densities: bool,
    pub(crate) focks: Vec<Matrix>,
    pub(crate) errors: Vec<Matrix>,
    pub(crate) densities: Vec<Matrix>,
    /// `E_i, E_j`, same order as `errors`.
    pub(crate) b: Vec<Vec<f64>>,
    /// `D_i, F_j`, same order as `densities`/`focks`.
    pub(crate) m: Vec<Vec<f64>>,
}

impl AccelHistory {
    pub(crate) fn new(depth: usize, keep_densities: bool) -> Self {
        Self {
            depth,
            keep_densities,
            focks: Vec::with_capacity(depth),
            errors: Vec::with_capacity(depth),
            densities: Vec::with_capacity(depth),
            b: Vec::with_capacity(depth),
            m: Vec::with_capacity(depth),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.focks.len()
    }

    /// Append one iterate, updating the Gram matrices with only the new
    /// row/column, then drop the oldest entry if the depth is exceeded.
    /// `density` is required exactly when the history keeps densities (A-DIIS).
    /// Returns `E_new2`, which the Gram update computes anyway.
    pub(crate) fn push(&mut self, fock: Matrix, error: Matrix, density: Option<Matrix>) -> f64 {
        let mut b_row: Vec<f64> = self
            .errors
            .iter()
            .map(|e| e.frobenius_dot(&error))
            .collect();
        let error_norm_sq = error.frobenius_dot(&error);
        b_row.push(error_norm_sq);
        for (i, row) in self.b.iter_mut().enumerate() {
            row.push(b_row[i]);
        }
        self.b.push(b_row);

        if let Some(density) = density.filter(|_| self.keep_densities) {
            // New row `D_new, F_j` and new column `D_i, F_new`.
            let mut m_row: Vec<f64> = self
                .focks
                .iter()
                .map(|f| density.frobenius_dot(f))
                .collect();
            m_row.push(density.frobenius_dot(&fock));
            for (row, d) in self.m.iter_mut().zip(&self.densities) {
                row.push(d.frobenius_dot(&fock));
            }
            self.m.push(m_row);
            self.densities.push(density);
        }
        self.focks.push(fock);
        self.errors.push(error);

        while self.focks.len() > self.depth {
            self.focks.remove(0);
            self.errors.remove(0);
            self.b.remove(0);
            for row in &mut self.b {
                row.remove(0);
            }
            if self.keep_densities {
                self.densities.remove(0);
                self.m.remove(0);
                for row in &mut self.m {
                    row.remove(0);
                }
            }
        }
        error_norm_sq
    }

    /// Pulay CDIIS: extrapolated Fock from the stored `E_i,E_j` Gram matrix.
    pub(crate) fn cdiis(&self) -> Option<Matrix> {
        let coeffs = diis_coeffs_from_gram(&self.b)?;
        Some(combine(&self.focks, &coeffs))
    }

    /// A-DIIS (Hu & Yang 2010) from the stored `D_i,F_j` Gram matrix.
    pub(crate) fn adiis(&self) -> Option<Matrix> {
        let n = self.len();
        if n < 2 || !self.keep_densities {
            return None;
        }
        let last = n - 1;
        let mnn = self.m[last][last];
        // d_i = D_i  D_n, F_n and s_ij = D_i  D_n, F_j  F_n, expanded
        // from the stored inner products (no difference matrices formed).
        let d: Vec<f64> = (0..n).map(|i| self.m[i][last] - mnn).collect();
        let s: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| self.m[i][j] - self.m[i][last] - self.m[last][j] + mnn)
                    .collect()
            })
            .collect();
        let c = solve_adiis_simplex(&d, &s);
        Some(combine(&self.focks, &c))
    }
}

/// Linear combination ` c_i F_i` of the history, chunked over rayon: the
/// history is up to 8 matrices of `nao2` doubles, so this is a pure
/// memory-bandwidth pass that is worth splitting for large bases.
pub(crate) fn combine(fs: &[Matrix], coeffs: &[f64]) -> Matrix {
    use rayon::prelude::*;
    let (r, c) = (fs[0].rows, fs[0].cols);
    let mut out = Matrix::zeros(r, c);
    let n = r * c;
    if n < (1 << 18) {
        for (i, f) in fs.iter().enumerate() {
            let ci = coeffs[i];
            for (o, v) in out.as_mut_slice().iter_mut().zip(f.as_slice()) {
                *o += ci * v;
            }
        }
        return out;
    }
    const CHUNK: usize = 1 << 16;
    out.as_mut_slice()
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(k, dst)| {
            let lo = k * CHUNK;
            for (i, f) in fs.iter().enumerate() {
                let ci = coeffs[i];
                let src = &f.as_slice()[lo..lo + dst.len()];
                for (o, v) in dst.iter_mut().zip(src) {
                    *o += ci * v;
                }
            }
        });
    out
}

/// Solve the Pulay DIIS coefficient system from a precomputed `E_i,E_j` Gram matrix.
pub(crate) fn diis_coeffs_from_gram(gram: &[Vec<f64>]) -> Option<Vec<f64>> {
    let n = gram.len();
    if n < 2 {
        return None;
    }
    // Near convergence the error vectors are tiny (|E|^2 ~ 1e-20) and turn
    // linearly dependent. The pivot guard below is absolute, so on the raw Gram
    // matrix it never fires there: elimination pivots on the -1 border instead
    // and returns huge alternating coefficients that throw the iteration back
    // out by many orders of magnitude (seen as an SCF that reaches 1e-10 and
    // then diverges again, over and over, under tight tolerances). The
    // coefficients are invariant under a uniform scaling of the Gram block, so
    // scale it to O(1) first, which makes the guard relative; and when the
    // full history is singular, drop the oldest vectors until it is not, as
    // Pulay's own prescription does, before giving up on extrapolation.
    for start in 0..(n - 1) {
        let m = n - start;
        let scale = (start..n).map(|i| gram[i][i]).fold(0.0_f64, f64::max);
        if !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let dim = m + 1;
        let mut b = Matrix::zeros(dim, dim);
        for i in 0..m {
            for j in 0..m {
                b[(i, j)] = gram[start + i][start + j] / scale;
            }
            b[(i, m)] = -1.0;
            b[(m, i)] = -1.0;
        }
        let mut rhs = vec![0.0; dim];
        rhs[m] = -1.0;
        // A pivot-guarded Gaussian elimination returns `None` on a singular
        // system so the caller can fall back -- faer's LU instead returns a
        // degenerate solution that derails DIIS. The heavy O(n^3)
        // eigendecomposition still uses faer; only this tiny solve is bespoke.
        if let Some(c) = solve_bordered_small(&b, &rhs) {
            let mut out = vec![0.0; n + 1];
            out[start..].copy_from_slice(&c);
            // The Lagrange multiplier scales with the Gram block.
            out[n] *= scale;
            return Some(out);
        }
    }
    None
}

/// Gaussian elimination with partial pivoting for the small DIIS system; returns `None`
/// if the matrix is (near-)singular.
pub(crate) fn solve_bordered_small(a: &Matrix, b: &[f64]) -> Option<Vec<f64>> {
    let n = a.rows;
    let mut m = a.clone();
    let mut rhs = b.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut best = m[(col, col)].abs();
        for row in (col + 1)..n {
            let v = m[(row, col)].abs();
            if v > best {
                best = v;
                pivot = row;
            }
        }
        if best < 1.0e-12 {
            return None;
        }
        if pivot != col {
            for j in 0..n {
                let t = m[(col, j)];
                m[(col, j)] = m[(pivot, j)];
                m[(pivot, j)] = t;
            }
            rhs.swap(col, pivot);
        }
        for row in (col + 1)..n {
            let factor = m[(row, col)] / m[(col, col)];
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                let v = m[(col, j)];
                m[(row, j)] -= factor * v;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0; n];
    for col in (0..n).rev() {
        let mut sum = rhs[col];
        for j in (col + 1)..n {
            sum -= m[(col, j)] * x[j];
        }
        x[col] = sum / m[(col, col)];
    }
    Some(x)
}

/// Projected-gradient minimization of the A-DIIS quadratic
/// `f(c) = 2  c_i D_iD_n|F_n +  c_i c_j D_iD_n|F_jF_n`
/// (Hu & Yang 2010) on the probability simplex `{c  0, c = 1}`. The
/// nonnegative weights prevent the runaway extrapolation plain DIIS can produce
/// far from convergence.
pub(crate) fn solve_adiis_simplex(d: &[f64], s: &[Vec<f64>]) -> Vec<f64> {
    let n = d.len();
    // Lipschitz estimate for the step size from (S + ST).
    let mut l: f64 = 1.0e-12;
    for (i, s_i) in s.iter().enumerate().take(n) {
        let mut row = 0.0;
        for (j, &s_ij) in s_i.iter().enumerate().take(n) {
            row += (s_ij + s[j][i]).abs();
        }
        l = l.max(row);
    }
    let lr = 1.0 / l;
    // Start from the latest point (all weight on the newest Fock/density).
    let mut c = vec![0.0; n];
    c[n - 1] = 1.0;
    for _ in 0..400 {
        // grad_k = 2 d_k + _j (s_kj + s_jk) c_j
        let mut g = vec![0.0; n];
        for k in 0..n {
            let mut acc = 2.0 * d[k];
            for j in 0..n {
                acc += (s[k][j] + s[j][k]) * c[j];
            }
            g[k] = acc;
        }
        let trial: Vec<f64> = (0..n).map(|i| c[i] - lr * g[i]).collect();
        let proj = simplex_project(&trial);
        let mut delta = 0.0;
        for i in 0..n {
            delta += (proj[i] - c[i]).abs();
        }
        c = proj;
        if delta < 1.0e-12 {
            break;
        }
    }
    c
}

/// Euclidean projection of `v` onto the probability simplex `{c  0, c = 1}`.
pub(crate) fn simplex_project(v: &[f64]) -> Vec<f64> {
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let mut css = 0.0;
    let mut rho = 0;
    let mut theta = 0.0;
    for (j, &uj) in u.iter().enumerate() {
        css += uj;
        let t = (css - 1.0) / (j as f64 + 1.0);
        if uj - t > 0.0 {
            rho = j + 1;
            theta = t;
        }
    }
    let _ = rho;
    v.iter().map(|&vi| (vi - theta).max(0.0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R2 (phase 5): the high-spin start must reach the molecule's spin
    /// with Hund atoms and keep every AO within one electron per spin. It
    /// used to stop short (CH3 and NH2 at -1 instead of +1) and then scale
    /// the channels up, putting 1.33 alpha electrons on each hydrogen.
    #[test]
    fn high_spin_start_reaches_the_spin_without_overfilling() {
        type Case<'a> = (&'a [(usize, usize, f64)], usize, usize, usize);
        let cases: [Case; 4] = [
            // CH3 doublet, NH2 doublet, O2 triplet, CH2 singlet-UHF.
            (
                &[(0, 4, 4.0), (4, 1, 1.0), (5, 1, 1.0), (6, 1, 1.0)],
                7,
                4,
                3,
            ),
            (&[(0, 4, 5.0), (4, 1, 1.0), (5, 1, 1.0)], 6, 4, 3),
            (&[(0, 4, 6.0), (4, 4, 6.0)], 8, 7, 5),
            (&[(0, 4, 4.0), (4, 1, 1.0), (5, 1, 1.0)], 6, 3, 3),
        ];
        for (shells, nao, n_alpha, n_beta) in cases {
            let sad = sad_density_sp(nao, shells);
            let (pa, pb) = high_spin_atoms(&sad, shells, n_alpha, n_beta);
            let trace = |p: &Matrix| (0..nao).map(|i| p[(i, i)]).sum::<f64>();
            assert!((trace(&pa) - n_alpha as f64).abs() < 1.0e-12, "{shells:?}");
            assert!((trace(&pb) - n_beta as f64).abs() < 1.0e-12, "{shells:?}");
            for i in 0..nao {
                for p in [&pa, &pb] {
                    assert!(
                        (-1.0e-12..=1.0 + 1.0e-12).contains(&p[(i, i)]),
                        "{shells:?} AO {i}"
                    );
                }
            }
        }
        // Carbon is a Hund triplet (two unpaired electrons), not a quintet.
        assert_eq!(
            choose_spin_signs(&[2, 1, 1, 1], 1),
            vec![false, true, true, true]
        );
        // NH2: N (3 unpaired) up, both H down.
        assert_eq!(choose_spin_signs(&[3, 1, 1], 1), vec![true, false, false]);
    }

    #[test]
    fn diis_depth_respects_the_memory_budget() {
        // Unlimited budget keeps the full depth.
        assert_eq!(diis_depth(1800, 3, 0), MAX_DIIS_DEPTH);
        // 512 MiB / (3 * 1800^2 * 8 B = 74.2 MiB) = 6 slots.
        assert_eq!(diis_depth(1800, 3, 512), 6);
        // A huge basis is floored at 2 rather than 0.
        assert_eq!(diis_depth(8000, 3, 512), 2);
        // ...and at that size a depth-2 A-DIIS history does not fit, so the
        // caller degrades to CDIIS instead of blowing the budget.
        assert!(!diis_depth_fits(8000, 3, 512));
        assert!(diis_depth_fits(1800, 3, 512));
        // A small system is unaffected.
        assert_eq!(diis_depth(60, 3, 512), MAX_DIIS_DEPTH);
    }

    #[test]
    fn a_uhf_slot_costs_twice_a_closed_shell_slot() {
        // Both channels live in one history, so a slot is twice the size and
        // the budget buys half the depth. Getting this wrong would silently
        // double the accelerator's memory beyond the configured budget.
        let rhf = Accelerator::new(1800, ScfAccelerator::AdiisCdiis, 0.1, 512);
        let uhf = Accelerator::new_uhf(1800, ScfAccelerator::AdiisCdiis, 0.1, 512);
        assert_eq!(rhf.depth(), 6);
        assert_eq!(uhf.depth(), 3);
    }

    #[test]
    fn stacking_spin_channels_round_trips() {
        let nao = 5;
        let mut a = Matrix::zeros(nao, nao);
        let mut b = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                a[(i, j)] = (i * nao + j) as f64;
                b[(i, j)] = -((i * nao + j) as f64) - 0.5;
            }
        }
        let stacked = stack_channels(&a, &b);
        assert_eq!(stacked.rows, 2 * nao);
        // The stacked Frobenius product is the UHF pairing Tr[P_a F_a] + Tr[P_b F_b],
        // which is what makes A-DIIS correct on the stack with no new functional.
        let paired = stack_channels(&b, &a);
        assert!(
            (stacked.frobenius_dot(&paired) - (a.frobenius_dot(&b) + b.frobenius_dot(&a))).abs()
                < 1.0e-12
        );
        let (a2, b2) = split_channels(&stacked, nao);
        assert!(a2.rms_difference(&a) < 1.0e-15);
        assert!(b2.rms_difference(&b) < 1.0e-15);
    }

    #[test]
    fn an_inactive_accelerator_returns_the_fock_untouched() {
        let nao = 3;
        let mut f = Matrix::zeros(nao, nao);
        f[(0, 0)] = 1.0;
        let p = Matrix::zeros(nao, nao);
        let mut accel = Accelerator::new(nao, ScfAccelerator::None, 0.1, 512);
        let out = accel.step(f.clone(), &p);
        assert!(out.rms_difference(&f) < 1.0e-15);
        let mut uhf = Accelerator::new_uhf(nao, ScfAccelerator::None, 0.1, 512);
        let (fa, fb) = uhf.step_uhf(f.clone(), f.clone(), &p, &p);
        assert!(fa.rms_difference(&f) < 1.0e-15);
        assert!(fb.rms_difference(&f) < 1.0e-15);
    }

    #[test]
    fn sad_fills_s_before_p_and_keeps_the_electron_count() {
        // Carbon: 4 valence electrons over 4 AOs. The old guess put 1.0 in each;
        // SAD puts 2 in s and 2/3 in each p.
        let p = sad_density_sp(4, &[(0, 4, 4.0)]);
        assert!((p[(0, 0)] - 2.0).abs() < 1.0e-12);
        for q in 1..4 {
            assert!((p[(q, q)] - 2.0 / 3.0).abs() < 1.0e-12);
        }
        let trace: f64 = (0..4).map(|i| p[(i, i)]).sum();
        assert!((trace - 4.0).abs() < 1.0e-12);
    }

    fn trace(m: &Matrix) -> f64 {
        (0..m.rows).map(|i| m[(i, i)]).sum()
    }

    #[test]
    fn splitting_by_spin_gives_each_channel_its_electron_count() {
        // A doublet: 5 alpha, 4 beta. Each channel's trace is its own count, and
        // the two differ, which is what breaks spin symmetry in the guess.
        let total = sad_density_sp(4, &[(0, 4, 4.0)]);
        let mut scaled = total.clone();
        for v in scaled.as_mut_slice() {
            *v *= 9.0 / 4.0;
        }
        let (pa, pb) = split_by_spin(&scaled, 5, 4);
        assert!((trace(&pa) - 5.0).abs() < 1.0e-12);
        assert!((trace(&pb) - 4.0).abs() < 1.0e-12);
        assert!(pa.rms_difference(&pb) > 1.0e-3);
    }

    #[test]
    fn the_spin_split_reproduces_hunds_rule_for_a_free_atom() {
        // Not a fitted rule: weighting the excess spin by each AO's capacity
        // `min(P, 2-P)` gives the spherically averaged maximum-multiplicity
        // configuration of every free atom. If this ever stops holding, the
        // weight is no longer the physical capacity.
        //
        //   (valence electrons, 2S, expected alpha/beta on s, on each p)
        for (zc, unpaired, s_ab, p_ab) in [
            (4.0, 2.0, (1.0, 1.0), (2.0 / 3.0, 0.0)), // C: s2 px1 py1
            (5.0, 3.0, (1.0, 1.0), (1.0, 0.0)),       // N: s2 px1 py1 pz1
            (6.0, 2.0, (1.0, 1.0), (1.0, 1.0 / 3.0)), // O: s2 px2 py1 pz1
            (7.0, 1.0, (1.0, 1.0), (1.0, 2.0 / 3.0)), // F: s2 px2 py2 pz1
        ] {
            let total = sad_density_sp(4, &[(0, 4, zc)]);
            let n_beta = ((zc - unpaired) / 2.0) as usize;
            let n_alpha = n_beta + unpaired as usize;
            let (pa, pb) = split_by_spin(&total, n_alpha, n_beta);
            assert!(
                (pa[(0, 0)] - s_ab.0).abs() < 1.0e-12 && (pb[(0, 0)] - s_ab.1).abs() < 1.0e-12,
                "Z_v={zc}: s channel is ({}, {}), wanted {s_ab:?}",
                pa[(0, 0)],
                pb[(0, 0)]
            );
            for q in 1..4 {
                assert!(
                    (pa[(q, q)] - p_ab.0).abs() < 1.0e-12 && (pb[(q, q)] - p_ab.1).abs() < 1.0e-12,
                    "Z_v={zc}: p channel is ({}, {}), wanted {p_ab:?}",
                    pa[(q, q)],
                    pb[(q, q)]
                );
            }
            assert!((trace(&pa) - n_alpha as f64).abs() < 1.0e-12, "Z_v={zc}");
            assert!((trace(&pb) - n_beta as f64).abs() < 1.0e-12, "Z_v={zc}");
        }
    }

    #[test]
    fn no_excess_spin_reaches_a_doubly_occupied_orbital() {
        // The defect this rule replaced: weighting by `P` put the largest share
        // of the unpaired spin on the *most* occupied AO. Carbon's 2s is full in
        // the guess, so it must carry none.
        let total = sad_density_sp(4, &[(0, 4, 4.0)]);
        let (pa, pb) = split_by_spin(&total, 3, 1);
        assert!(
            (pa[(0, 0)] - pb[(0, 0)]).abs() < 1.0e-12,
            "the doubly occupied s picked up spin: {} vs {}",
            pa[(0, 0)],
            pb[(0, 0)]
        );
        assert!(pa[(1, 1)] - pb[(1, 1)] > 0.1, "the p shell carries none");
    }

    #[test]
    fn the_spin_split_never_leaves_a_channel_outside_its_bounds() {
        // Per AO a spin channel holds between 0 and 1 electron. Capacity
        // weighting is supposed to guarantee that without a separate clamp, so
        // push it: more unpaired electrons than the guess can hold.
        let total = sad_density_sp(8, &[(0, 4, 4.0), (4, 4, 1.0)]);
        for (n_alpha, n_beta) in [(5, 0), (4, 1), (3, 2), (1, 4)] {
            let (pa, pb) = split_by_spin(&total, n_alpha, n_beta);
            for i in 0..8 {
                for (label, m) in [("alpha", &pa), ("beta", &pb)] {
                    assert!(
                        m[(i, i)] >= -1.0e-12 && m[(i, i)] <= 1.0 + 1.0e-12,
                        "{label}[{i}] = {} outside [0, 1] for ({n_alpha}, {n_beta})",
                        m[(i, i)]
                    );
                }
            }
            // The total is preserved whatever the split does.
            assert!((trace(&pa) + trace(&pb) - trace(&total)).abs() < 1.0e-12);
        }
    }

    #[test]
    fn a_closed_shell_split_is_exactly_half_and_half() {
        let total = sad_density_sp(8, &[(0, 4, 6.0), (4, 4, 4.0)]);
        let (pa, pb) = split_by_spin(&total, 5, 5);
        assert!(pa.rms_difference(&pb) < 1.0e-15);
        for i in 0..8 {
            assert!((pa[(i, i)] - 0.5 * total[(i, i)]).abs() < 1.0e-15);
        }
    }
}

/// Bounded proof (`cargo kani`): the DIIS memory arithmetic. (A proof of the
/// atomic spin-sign choice ran out of the verifier's memory even for two
/// atoms; `tests::high_spin_start_reaches_the_spin_without_overfilling`
/// covers it.)
#[cfg(kani)]
mod proofs {
    use super::*;

    /// For every basis size, slot size and budget the DIIS depth is between
    /// 2 and the cap, without overflow.
    #[kani::proof]
    fn diis_depth_is_bounded() {
        let nao: usize = kani::any();
        let per_slot: usize = kani::any();
        let budget: usize = kani::any();
        let depth = diis_depth(nao, per_slot, budget);
        assert!(depth <= MAX_DIIS_DEPTH);
        assert!(budget == 0 || slot_bytes(nao, per_slot) == 0 || depth >= 2);
        let _ = diis_depth_fits(nao, per_slot, budget);
    }
}
