// SPDX-License-Identifier: GPL-3.0-or-later

//! Zerner INDO/S (ZINDO/S) spectroscopic Hamiltonian.
//!
//! The parameter table is extracted from OpenMOPAC v23.2.5's
//! `parameters_for_INDO_C.F90`.  OpenMOPAC's `INDO` keyword is INDO/S (also
//! known as ZINDO/S), not the original Pople ground-state INDO model.
//!
//! This implementation covers both of OpenMOPAC's branches: the 1-AO/4-AO s/p
//! path of the main-group elements and the 9-AO s/p/d path of the transition
//! metals (Ca, Sc-Cu, Y-Rh, Ag, Au), with its contracted double-zeta d
//! functions, one-centre Slater-Condon integrals and channel-resolved gammas.
//! It provides RHF/UHF ground states, vertical spin-adapted singlet/triplet
//! RHF-CIS, and spin-orbital UCIS. In addition to energies and oscillator
//! strengths, the spectrum API reports transition/permanent dipoles,
//! state-specific NDO charges, hole/particle populations and centroids, and a
//! simple charge-transfer distance. Analytic RHF/UHF ground-state
//! gradients/Hessians and state-specific RHF-CIS/UCIS gradients/Hessians are
//! available for every supported element. As in OpenMOPAC, the transition-metal
//! model is not rotationally invariant (`tests/data/ORACLE_NOTES.md` item 27).
//! Excited-state optimization and nonadiabatic derivative couplings are not
//! provided.
//!
//! PROVENANCE: derived from MOPAC (Molecular Orbital PACkage) v23.2.5,
//! Copyright 2021 Virginia Polytechnic Institute and State University,
//! licensed under the Apache License, Version 2.0.
//! UPSTREAM: src/INDO/scf.F90, integral.F90, ovlp.F90, ci.F90, reimers_C.F90, parameters_for_INDO_C.F90.
//! MODIFIED for xndo-rs v0.3.0 on 2026-09-14:
//! the two-centre exchange integral is zero under ZDO, corrected from an
//! earlier transcription; the CIS is built from a co-density factorisation
//! rather than upstream's element-wise transform.
//! Retained notices: NOTICE; per-file record: THIRD_PARTY_NOTICES.md.

// AO, state, and Cartesian indices are intentionally explicit in the
// response-equation matrix contractions below.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::data_tables::{self, CsvTable};
use crate::dual::{Dual, Scalar};
use crate::dual2::Dual2;
use crate::error::{Result, XndoError};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::orbitals::OrbitalEnergies;
use crate::scf::Reference;
use crate::scf_accel::{
    open_shell_accelerators, open_shell_starts, rhf_instability_escape, sad_density_sp,
    self_consistent, stable_lowest_solution, uhf_instability_escape, Accelerator, OpenShellSearch,
    OpenShellStart, PathControls, ScfAccelerator, ScfSettings,
};
use crate::system::Molecule;
use crate::zdo_gradient::{
    solve_rhf_responses, solve_rhf_second_response, solve_uhf_responses, solve_uhf_second_response,
    spin_densities, RhfResponse, UhfResponse, UhfSecondResponse,
};

/// Historical constants used by the OpenMOPAC INDO/S implementation.
/// These are kept method-local instead of using the NDDO CODATA constants so
/// the spectroscopic model follows the published/reference implementation.
pub const ZINDO_AU2EV: f64 = 27.2114;
pub const ZINDO_AU2ANG: f64 = 0.529_177;
pub const ZINDO_TOMK: f64 = 1.2;
pub const EV_NM: f64 = 1_239.841_984_332_002_6;
pub const EV_TO_WAVENUMBER_CM1: f64 = 8_065.544_005;
/// Dipole conversion for the INDO/S model, in Debye per electron-Bohr.
///
/// MOPAC's INDO module does not use either of the constant sets in
/// \conref_C.F90\; it carries \debye = 4.80294\ privately
/// (\src/INDO/reimers_C.F90:93\), which is the *historical* electron-Angstrom
/// conversion rounded to six figures, 5.5e-5 below the CODATA value. Its dipole
/// matrix is built in eA (\dipol\, \integral.F90:621\), so the factor that
/// reaches an internal electron-Bohr dipole is that value times the CODATA Bohr
/// radius. Using the CODATA conversion instead left a 5.5e-5 relative offset on
/// every ZINDO/S dipole.
pub const DEBYE_PER_E_BOHR: f64 = crate::constants::BOHR_TO_ANGSTROM * 4.80294;

/// The ground-state SCF dipole ([`ZindoResult::dipole_debye`]) is not computed
/// by MOPAC's INDO module but by its general `properties/dipole.F90`, which
/// converts with the 2018 CODATA constants like every other method. Using the
/// INDO module's 4.80294 there left every ground dipole 5.5e-5 relative below
/// what MOPAC prints (5.5e-4 D on NaCl). The CIS state, difference and
/// transition dipoles, and [`ZindoSpectrum::ground_dipole_debye`] that the
/// CIS listing prints beside them, keep [`DEBYE_PER_E_BOHR`].
pub const GROUND_DEBYE_PER_E_BOHR: f64 = crate::constants::AU_DIPOLE_TO_DEBYE;

/// OpenMOPAC stores FG14..FG21 multiplied by these integer convention factors
/// and divides them on entry to INDO/S (`switch.F90`).  FG22..FG24 are unscaled.
const FG_SCALE_14_24: [f64; 11] = [
    3.0, 25.0, 5.0, 15.0, 35.0, 245.0, 49.0, 441.0, 1.0, 1.0, 1.0,
];

/// Per-element Zerner INDO/S parameters.
#[derive(Clone, Debug)]
pub struct ZindoElement {
    pub z: u8,
    pub n_orb: usize,
    pub core_charge: f64,
    pub zeta_sp: f64,
    pub zeta_d: [f64; 2],
    pub zeta_weight: [f64; 2],
    pub beta: [f64; 3],
    /// Zerner FG parameters, index 1..=24 (index 0 unused).  FG14..FG21 are
    /// stored in their *runtime* OpenMOPAC convention after division by the
    /// integer factors documented above.
    pub fg: [f64; 25],
    pub n_s: u8,
    pub n_p: u8,
    pub n_d: u8,
    pub mass: f64,
}

impl ZindoElement {
    #[inline]
    fn beta_for_orb(&self, orb: usize) -> f64 {
        match orb {
            0 => self.beta[0],
            1..=3 => self.beta[1],
            _ => self.beta[2],
        }
    }

    #[inline]
    fn is_sp_supported(&self) -> bool {
        self.n_orb == 1 || self.n_orb == 4
    }
}

#[derive(Clone, Debug, Default)]
pub struct ZindoParameters {
    pub elements: HashMap<u8, ZindoElement>,
}

impl ZindoParameters {
    /// Return the process-wide parsed parameter table.
    pub fn cached() -> Result<&'static Self> {
        static PARAMS: OnceLock<ZindoParameters> = OnceLock::new();
        if let Some(params) = PARAMS.get() {
            return Ok(params);
        }
        let parsed = Self::standard()?;
        let _ = PARAMS.set(parsed);
        Ok(PARAMS.get().expect("ZINDO/S parameter cache initialized"))
    }

    pub fn standard() -> Result<Self> {
        let t = CsvTable::parse(data_tables::ZINDO_S_PARAM_CSV)
            .ok_or_else(|| XndoError::InvalidInput("empty ZINDO/S parameter table".into()))?;
        let col = |name: &str| -> Result<usize> {
            t.col(name).ok_or_else(|| {
                XndoError::MissingParameter(format!("ZINDO/S parameter column {name}"))
            })
        };
        let c_z = col("z")?;
        let c_norb = col("norb")?;
        let c_zcore = col("zcore")?;
        let c_zsp = col("zeta_sp")?;
        let c_zd1 = col("zeta_d1")?;
        let c_zd2 = col("zeta_d2")?;
        let c_zw1 = col("zeta_w1")?;
        let c_zw2 = col("zeta_w2")?;
        let c_bs = col("beta_s")?;
        let c_bp = col("beta_p")?;
        let c_bd = col("beta_d")?;
        let mut c_fg = [0usize; 25];
        for (i, slot) in c_fg.iter_mut().enumerate().skip(1) {
            *slot = col(&format!("fg{i}"))?;
        }
        let edata = data_tables::element_data();
        let mut elements = HashMap::new();
        for row in &t.rows {
            let z = t.f64_at(row, c_z) as u8;
            if z == 0 || z as usize >= edata.len() {
                continue;
            }
            let mut fg = [0.0; 25];
            for i in 1..=24 {
                fg[i] = t.f64_at(row, c_fg[i]);
            }
            // Mirror OpenMOPAC `switch`: the parameter source contains the
            // spectroscopic convention numerators for these integrals.
            for i in 14..=24 {
                fg[i] /= FG_SCALE_14_24[i - 14];
            }
            let ed = edata[z as usize];
            elements.insert(
                z,
                ZindoElement {
                    z,
                    n_orb: t.f64_at(row, c_norb) as usize,
                    core_charge: t.f64_at(row, c_zcore),
                    zeta_sp: t.f64_at(row, c_zsp),
                    zeta_d: [t.f64_at(row, c_zd1), t.f64_at(row, c_zd2)],
                    zeta_weight: [t.f64_at(row, c_zw1), t.f64_at(row, c_zw2)],
                    beta: [
                        t.f64_at(row, c_bs),
                        t.f64_at(row, c_bp),
                        t.f64_at(row, c_bd),
                    ],
                    fg,
                    n_s: ed.npq_s.max(1),
                    n_p: ed.npq_p.max(2),
                    n_d: ed.npq_d,
                    mass: ed.mass,
                },
            );
        }
        if elements.is_empty() {
            return Err(XndoError::InvalidInput(
                "no ZINDO/S elements parsed from embedded table".into(),
            ));
        }
        Ok(Self { elements })
    }

    pub fn element(&self, z: u8) -> Result<&ZindoElement> {
        self.elements.get(&z).ok_or(XndoError::MissingElement(z))
    }

    /// Elements of the embedded Zerner table on the s/p branch (H-like one-AO
    /// or s+p four-AO atoms). Kept for compatibility; every element of the
    /// table is supported, see [`Self::supported_elements`].
    pub fn supported_sp_elements(&self) -> Vec<u8> {
        let mut z: Vec<u8> = self
            .elements
            .values()
            .filter(|e| e.is_sp_supported())
            .map(|e| e.z)
            .collect();
        z.sort_unstable();
        z
    }
}

impl ZindoParameters {
    /// Every element of the embedded Zerner table: the s/p branch and the
    /// 9-AO transition-metal branch.
    pub fn supported_elements(&self) -> Vec<u8> {
        let mut z: Vec<u8> = self
            .elements
            .values()
            .filter(|e| e.is_sp_supported() || e.has_d())
            .map(|e| e.z)
            .collect();
        z.sort_unstable();
        z
    }
}

#[derive(Clone, Debug)]
pub struct ZindoOptions {
    pub charge: f64,
    pub multiplicity: usize,
    pub reference: Reference,
    pub max_scf: usize,
    pub e_tol_ev: f64,
    pub p_tol: f64,
    /// Density damping, `P_next = (1 - damping) P_new + damping P_old`, in
    /// `[0, 1)`. It applies with or without an accelerator. Zero means none,
    /// except with `ScfAccelerator::None`, where the plain iteration takes 0.20.
    pub damping: f64,
    /// Virtual-space level shift in eV, `F + shift (I - P/n)`, RHF and UHF. It
    /// changes only the path: the converged solution and the orbital energies
    /// reported are those of the unshifted Fock matrix.
    pub level_shift_ev: f64,
    /// Penalty in eV added to the diagonal of every transition-metal d orbital
    /// at the first iteration and annealed linearly to zero over
    /// `d_penalty_iters`; no iteration with the penalty on is accepted as
    /// converged, so the solution is a true one of the unpenalised Fock
    /// matrix. It keeps electrons off the metal d shell early on, as the NDDO
    /// driver's option of the same name does.
    pub d_penalty_start: f64,
    /// Iterations over which `d_penalty_start` anneals to zero.
    pub d_penalty_iters: usize,
    /// SCF convergence accelerator. Defaults to A-DIIS then CDIIS, as the NDDO
    /// driver does.
    ///
    /// Without one, this engine is a plain damped Roothaan iteration, which on a
    /// system with degenerate frontier orbitals settles on whichever member of
    /// the degenerate pair the aufbau happened to occupy. That is what made BH
    /// converge to a solution 7.3 eV above the correct one when its bond lay
    /// along z, and what stopped benzene converging at all
    /// (`tests/data/ORACLE_NOTES.md` items 18 and 19).
    pub accelerator: ScfAccelerator,
    /// How widely an open-shell SCF searches for the lowest solution;
    /// `Standard` (the default) or `Extended`. See [`OpenShellSearch`].
    pub open_shell_search: OpenShellSearch,
    /// Commutator norm below which A-DIIS hands over to CDIIS.
    pub adiis_switch: f64,
    /// Memory budget for the accelerator history, in MiB.
    pub scf_memory_mb: usize,
    pub n_states: usize,
    /// Optional number of occupied orbitals nearest the HOMO retained in CIS.
    pub active_occupied: Option<usize>,
    /// Optional number of virtual orbitals nearest the LUMO retained in CIS.
    pub active_virtual: Option<usize>,
}

impl Default for ZindoOptions {
    fn default() -> Self {
        Self {
            charge: 0.0,
            multiplicity: 1,
            reference: Reference::Auto,
            max_scf: 300,
            e_tol_ev: 1.0e-8,
            p_tol: 1.0e-7,
            damping: 0.0,
            level_shift_ev: 0.0,
            d_penalty_start: 0.0,
            d_penalty_iters: 0,
            accelerator: ScfAccelerator::AdiisCdiis,
            open_shell_search: OpenShellSearch::Standard,
            adiis_switch: 0.1,
            scf_memory_mb: 512,
            n_states: 10,
            active_occupied: None,
            active_virtual: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ZindoResult {
    pub density: Matrix,
    pub fock: Matrix,
    pub fock_beta: Option<Matrix>,
    pub mo_coeff: Matrix,
    pub mo_coeff_beta: Option<Matrix>,
    pub mo_energies_ev: Vec<f64>,
    pub mo_energies_beta_ev: Option<Vec<f64>>,
    pub n_occ: usize,
    pub n_alpha: usize,
    pub n_beta: usize,
    pub spin_density: Option<Matrix>,
    pub unrestricted: bool,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub total_ev: f64,
    pub charges: Vec<f64>,
    /// Permanent electric dipole in Debye: the atom-centred point-charge term
    /// plus the one-centre s-p hybridisation term, the same decomposition
    /// `NddoResult::dipole_debye` uses and the same one MOPAC prints as
    /// POINT-CHG. + HYBRID.
    pub dipole_debye: [f64; 3],
    pub dipole_magnitude_debye: f64,
    pub iterations: usize,
    pub converged: bool,
}

impl ZindoResult {
    /// The orbital energies and the frontier quantities read off them.
    pub fn orbitals(&self) -> OrbitalEnergies {
        OrbitalEnergies::new(
            self.mo_energies_ev.clone(),
            self.n_alpha,
            self.mo_energies_beta_ev.clone(),
            self.n_beta,
        )
    }

    /// Highest occupied spin orbital over both channels, in eV.
    pub fn homo_ev(&self) -> Option<f64> {
        self.orbitals().homo_ev()
    }

    /// Lowest unoccupied spin orbital over both channels, in eV.
    pub fn lumo_ev(&self) -> Option<f64> {
        self.orbitals().lumo_ev()
    }

    /// HOMO-LUMO gap in eV; `None` unless both frontier orbitals exist.
    ///
    /// ZINDO/S is a spectroscopic parameterisation, so this gap is not an
    /// estimate of the lowest excitation energy: that is what
    /// [`crate::zindo_s_cis`] is for, and the two differ by the CIS coupling.
    pub fn homo_lumo_gap_ev(&self) -> Option<f64> {
        self.orbitals().gap_ev()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CisSpin {
    Singlet,
    Triplet,
    /// Spin-orbital, spin-conserving CIS on an unrestricted reference.
    Unrestricted,
}

impl CisSpin {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
            Self::Unrestricted => "unrestricted",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "singlet" | "s" | "1" => Some(Self::Singlet),
            "triplet" | "t" | "3" => Some(Self::Triplet),
            "unrestricted" | "ucis" | "u" => Some(Self::Unrestricted),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CiContribution {
    /// 1-based occupied MO index.
    pub occupied: usize,
    /// 1-based virtual MO index.
    pub virtual_orbital: usize,
    pub coefficient: f64,
    /// The spin channel of a UCIS excitation, `Some("alpha")` or
    /// `Some("beta")`; `None` for a spin-adapted RHF-CIS configuration.
    /// Without it, alpha 4->5 and beta 4->5 read the same.
    pub channel: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct ExcitedState {
    /// Spin-adapted CIS sector used for this root.
    pub spin: CisSpin,
    /// Exact spin multiplicity of the spin-adapted CIS sector (1 or 3) and
    /// corresponding S(S+1) expectation value (0 or 2).
    pub spin_multiplicity: usize,
    pub s2_expectation: f64,
    /// Excitation energy relative to the selected ground-state reference.
    pub energy_ev: f64,
    /// Approximate absolute CIS-state electronic + core energy obtained as
    /// E_ground + omega.  This is useful for state-to-state bookkeeping; it
    /// does not imply an excited-state geometry relaxation.
    pub state_total_energy_ev: f64,
    pub state_total_energy_hartree: f64,
    pub energy_cm1: f64,
    pub wavelength_nm: Option<f64>,
    /// Electric-dipole oscillator strength. Triplet values are exactly zero in
    /// the nonrelativistic spin-free model.
    pub oscillator_strength: f64,
    /// Ground-to-excited transition dipole in e*bohr and Debye.
    pub transition_dipole_au: [f64; 3],
    pub transition_dipole_debye: [f64; 3],
    pub transition_dipole_magnitude_au: f64,
    pub dipole_strength_au2: f64,
    /// Excited-state permanent dipole from the CIS one-particle density.
    pub permanent_dipole_au: [f64; 3],
    pub permanent_dipole_debye: [f64; 3],
    pub permanent_dipole_magnitude_debye: f64,
    /// Excited-state minus ground-state permanent dipole.  Unlike an absolute
    /// dipole of a charged molecule, this difference is origin independent
    /// because both states carry the same total charge.
    pub difference_dipole_au: [f64; 3],
    pub difference_dipole_debye: [f64; 3],
    pub difference_dipole_magnitude_debye: f64,
    /// State-specific NDO net atomic charges.
    pub charges: Vec<f64>,
    /// Hole/electron populations associated with the CIS transition. Each set
    /// sums to approximately one electron for a normalized single-excitation
    /// vector in the orthogonal NDO AO basis.
    pub hole_population: Vec<f64>,
    pub electron_population: Vec<f64>,
    pub hole_centroid_angstrom: [f64; 3],
    pub electron_centroid_angstrom: [f64; 3],
    pub charge_transfer_distance_angstrom: f64,
    pub dominant: Vec<CiContribution>,
}

#[derive(Clone, Debug)]
pub struct ZindoSpectrum {
    pub ground: ZindoResult,
    pub spin: CisSpin,
    pub ground_dipole_au: [f64; 3],
    pub ground_dipole_debye: [f64; 3],
    pub states: Vec<ExcitedState>,
}

#[derive(Clone, Debug)]
pub struct ExcitedStateGradient {
    /// One-based root index in the selected spin-adapted CIS sector.
    pub root: usize,
    pub spin: CisSpin,
    pub excitation_energy_ev: f64,
    pub state_total_energy_ev: f64,
    /// Derivative of the vertical excitation energy, eV/Bohr.
    pub excitation_gradient: Vec<Vec3>,
    /// Derivative of `E_ground + excitation_energy`, eV/Bohr.
    pub state_gradient: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub struct ZindoCisGradientResult {
    pub ground: ZindoResult,
    pub ground_gradient: Vec<Vec3>,
    pub spin: CisSpin,
    pub states: Vec<ExcitedStateGradient>,
}

#[derive(Clone, Debug)]
pub struct ExcitedStateHessian {
    pub root: usize,
    pub spin: CisSpin,
    pub excitation_energy_ev: f64,
    pub state_total_energy_ev: f64,
    pub excitation_gradient: Vec<Vec3>,
    pub state_gradient: Vec<Vec3>,
    pub excitation_hessian: Matrix,
    pub state_hessian: Matrix,
}

#[derive(Clone, Debug)]
pub struct ZindoCisHessianResult {
    pub ground: ZindoResult,
    pub ground_gradient: Vec<Vec3>,
    pub ground_hessian: Matrix,
    pub spin: CisSpin,
    pub states: Vec<ExcitedStateHessian>,
}

#[derive(Clone, Copy, Debug)]
struct ZAo {
    atom: usize,
    orb: usize,
}

#[derive(Clone, Debug)]
struct ZBasis {
    aos: Vec<ZAo>,
    atom_offset: Vec<usize>,
    atom_norb: Vec<usize>,
}

impl ZBasis {
    fn build(mol: &Molecule, params: &ZindoParameters) -> Result<Self> {
        let mut aos = Vec::new();
        let mut atom_offset = Vec::with_capacity(mol.atoms.len());
        let mut atom_norb = Vec::with_capacity(mol.atoms.len());
        for (ia, atom) in mol.atoms.iter().enumerate() {
            let e = params.element(atom.z)?;
            if !(e.is_sp_supported() || e.has_d()) {
                return Err(XndoError::InvalidInput(format!(
                    "ZINDO/S element Z={} has an unsupported basis of {} AOs",
                    atom.z, e.n_orb
                )));
            }
            atom_offset.push(aos.len());
            atom_norb.push(e.n_orb);
            for orb in 0..e.n_orb {
                aos.push(ZAo { atom: ia, orb });
            }
        }
        Ok(Self {
            aos,
            atom_offset,
            atom_norb,
        })
    }

    fn nao(&self) -> usize {
        self.aos.len()
    }
}

/// OpenMOPAC INDO/S two-centre gamma function (eV), with distance in A.
#[inline]
pub fn gamma1(g1: f64, g2: f64, r_ang: f64) -> f64 {
    gamma1_g(g1, g2, r_ang)
}

#[inline]
fn gamma1_g<S: Scalar>(g1: f64, g2: f64, r_ang: S) -> S {
    if g1 <= 0.0 || g2 <= 0.0 {
        return S::cst(0.0);
    }
    let denom = r_ang / ZINDO_AU2ANG + ZINDO_TOMK * 2.0 * ZINDO_AU2EV / (g1 + g2);
    denom.recip() * (ZINDO_TOMK * ZINDO_AU2EV)
}

fn transpose4<S: Scalar>(a: [[S; 4]; 4]) -> [[S; 4]; 4] {
    let mut b = [[S::cst(0.0); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            b[j][i] = a[i][j];
        }
    }
    b
}

/// Zerner's INDO/S weighting of the p-p sigma component of the resonance
/// overlap.
///
/// PROVENANCE: openmopac/mopac v23.2.5 (Apache-2.0),
///   Copyright 2021 Virginia Polytechnic Institute and State University.
///   `src/INDO/reimers_C.F90:120` declares
///   `data fintfa / 1.D0, 1.267D0, 0.585D0, 3*1.D0 /`, equivalenced at `:133-135`
///   to `(fssig, fpsig, fppi, fdsig, fdpi, fddel)`. `src/INDO/ovlp.F90:139-147`
///   loads them into `fspdf`, which its own comment at `:134` calls the
///   weighting factor, and applies them to **same-l pairs only**.
const F_P_SIGMA: f64 = 1.267;
/// Zerner's INDO/S weighting of the p-p pi component. See [`F_P_SIGMA`].
const F_P_PI: f64 = 0.585;

/// s/p Slater overlap block using the same orientation/sign convention as the
/// generic NDDO overlap kernel.  ZINDO/S uses one common exponent for s and p.
///
/// The returned block is the **resonance-weighted** overlap, not the plain
/// Slater overlap: Zerner's sigma/pi factors are folded in (see [`F_P_SIGMA`]).
/// In this engine the overlap is consumed only by the resonance integral
/// (`build_core`, and the `beta * S * P` terms of the derivative paths), which
/// is exactly where MOPAC applies them, so the weighting belongs here. Any
/// future consumer that needs a true overlap - a population analysis, a Loewdin
/// orthogonalisation, a wavefunction export - must build its own.
fn sp_overlap_block_g<S: Scalar>(ei: &ZindoElement, ej: &ZindoElement, d: [S; 3]) -> [[S; 4]; 4] {
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r.val() < 1.0e-14 {
        return [[S::cst(0.0); 4]; 4];
    }
    let inv_r = r.recip();
    let dir = [d[0] * inv_r, d[1] * inv_r, d[2] * inv_r];
    let (ea, eb, direction, swap) = if ei.n_s >= ej.n_s {
        (ei, ej, dir, false)
    } else {
        (ej, ei, [-dir[0], -dir[1], -dir[2]], true)
    };
    let (s111, s211, s121, s221, s222) = crate::overlap_numeric::slater_locals_numeric(
        ea.n_s, ea.n_p, ea.zeta_sp, ea.zeta_sp, eb.n_s, eb.n_p, eb.zeta_sp, eb.zeta_sp, r,
    );
    // Zerner's sigma/pi weighting, applied in the diatomic local frame before
    // the rotation, exactly as MOPAC does. MOPAC weights same-l pairs only and
    // averages the two centres' factors, so for an s/p basis:
    //   s111 (s-s sigma)      -> (fssig + fssig) / 2 = 1
    //   s211, s121 (s-p sigma)-> cross-l, weight 1
    //   s221 (p-p sigma)      -> (fpsig + fpsig) / 2 = F_P_SIGMA
    //   s222 (p-p pi)         -> (fppi  + fppi ) / 2 = F_P_PI
    let di = crate::overlap::build_di_g::<S>(
        [s111, s211, s121, s221 * F_P_SIGMA, s222 * F_P_PI],
        direction,
    );
    if swap {
        transpose4(di)
    } else {
        di
    }
}

// ---------------------------------------------------------------------------
// Transition metals: the 9-AO (s, p, d) branch of OpenMOPAC's INDO/S.
//
// PROVENANCE: openmopac/mopac v23.2.5 (Apache-2.0), Copyright 2021 Virginia
// Polytechnic Institute and State University. `src/INDO/integral.F90`
// (`replsn`, `uform`, `dipol`) and `src/INDO/ovlp.F90` (`ovlap`).
//
// ZINDO/S AO order on a 9-AO atom is OpenMOPAC's INDO order:
//   s, px, py, pz, d(z2), d(x2-y2), d(xy), d(xz), d(yz).
// Every AO is the standard real Slater function with positive phase
// (d(z2) ~ 3z^2 - r^2), which is the convention MOPAC's dipole table
// (`dipol`) assumes. Rotational-invariance ("irregular") one-centre integrals
// are not included, exactly as in OpenMOPAC's default (`ifroti = 0`), so a
// transition-metal energy depends weakly on the molecule's orientation
// (tests/data/ORACLE_NOTES.md item 27, docs/methods.md).
// ---------------------------------------------------------------------------

/// Angular momentum of each ZINDO/S AO slot.
const ZINDO_L: [u8; 9] = [0, 1, 1, 1, 2, 2, 2, 2, 2];
/// Signed magnetic number of each slot of the *local* diatomic frame used by
/// [`crate::rotations::Rotation`] (s, p0, p+1, p-1, d0, d+1, d-1, d+2, d-2).
const LOCAL_M: [i8; 9] = [0, 0, 1, -1, 0, 1, -1, 2, -2];
/// For each ZINDO/S AO, the index of the same real function in the global
/// AO order of [`crate::rotations::Rotation`] (s, px, py, pz, x2-y2, xz, z2,
/// yz, xy).
const ZINDO_TO_ROTATION: [usize; 9] = [0, 1, 2, 3, 6, 4, 8, 5, 7];
/// Phase that turns each Rotation-convention function into the standard
/// positive-phase real function. Fixed by brute-force quadrature in
/// `tests::spd_overlap_matches_brute_force_quadrature`.
const ZINDO_PHASE: [f64; 9] = [1.0; 9];

/// Index of the d channel in the two-centre gamma matrices (0 = s/p, 1 = d).
#[inline]
fn zindo_channel(orb: usize) -> usize {
    usize::from(orb >= 4)
}

impl ZindoElement {
    /// True for the 9-AO transition-metal branch.
    #[inline]
    fn has_d(&self) -> bool {
        self.n_orb == 9
    }

    /// Mataga-Nishimoto one-centre parameter of a gamma channel:
    /// F0(ss) for s/p, F0(dd) for d.
    #[inline]
    fn channel_f0(&self, channel: usize) -> f64 {
        if channel == 0 {
            self.fg[11]
        } else {
            self.fg[13]
        }
    }

    /// Share of the core charge assigned to each gamma channel, `Z * w`.
    /// OpenMOPAC `replsn`: `fracs = (fg(mic1) + 2 fg(mic2)) / zcore`, the
    /// expected number of s electrons of the neutral atom over its core charge.
    fn channel_core(&self) -> [f64; 2] {
        if self.has_d() && self.core_charge > 0.0 {
            let fracs = (self.fg[9] + 2.0 * self.fg[8]) / self.core_charge;
            [self.core_charge * fracs, self.core_charge * (1.0 - fracs)]
        } else {
            [self.core_charge, 0.0]
        }
    }

    /// Principal quantum number and contracted radial exponents of shell `l`.
    fn shell(&self, l: u8) -> (u8, [(f64, f64); 2], usize) {
        match l {
            0 => (self.n_s, [(self.zeta_sp, 1.0), (0.0, 0.0)], 1),
            1 => (self.n_p, [(self.zeta_sp, 1.0), (0.0, 0.0)], 1),
            _ => {
                // MOPAC `ovlap` skips a primitive whose exponent is below 1e-4.
                let mut terms = [(0.0, 0.0); 2];
                let mut count = 0;
                for k in 0..2 {
                    if self.zeta_d[k] >= 1.0e-4 {
                        terms[count] = (self.zeta_d[k], self.zeta_weight[k]);
                        count += 1;
                    }
                }
                (self.n_s.saturating_sub(1).max(1), terms, count)
            }
        }
    }
}

/// Two-centre gamma matrix of an atom pair, `G[a][b]` for channel `a` on A and
/// channel `b` on B (eV). OpenMOPAC `replsn` uses F0(ss) for every s/p AO and
/// F0(dd) for every d AO of the two atoms, so a d AO on A meeting an s/p AO
/// on B uses `gamma1(F0dd_A, F0ss_B)`. Entries for a channel an atom does not
/// have are zero.
fn pair_gammas<S: Scalar>(ea: &ZindoElement, eb: &ZindoElement, r_ang: S) -> [[S; 2]; 2] {
    let mut g = [[S::cst(0.0); 2]; 2];
    let na = if ea.has_d() { 2 } else { 1 };
    let nb = if eb.has_d() { 2 } else { 1 };
    for (a, row) in g.iter_mut().enumerate().take(na) {
        for (b, slot) in row.iter_mut().enumerate().take(nb) {
            *slot = gamma1_g(ea.channel_f0(a), eb.channel_f0(b), r_ang);
        }
    }
    g
}

/// Core-core repulsion of a pair from its gamma matrix: `sum_ab Zw_a Zw_b G_ab`.
fn pair_core<S: Scalar>(ea: &ZindoElement, eb: &ZindoElement, g: &[[S; 2]; 2]) -> S {
    let za = ea.channel_core();
    let zb = eb.channel_core();
    let mut v = S::cst(0.0);
    for a in 0..2 {
        for b in 0..2 {
            if za[a] != 0.0 && zb[b] != 0.0 {
                v = v + g[a][b] * (za[a] * zb[b]);
            }
        }
    }
    v
}

/// Zerner's resonance weighting factor of a local sigma/pi/delta component.
/// MOPAC weights same-l pairs only, averaging the two centres' factors; for d
/// all three factors are 1.
#[inline]
fn resonance_weight(la: u8, lb: u8, m: u8) -> f64 {
    if la != lb {
        return 1.0;
    }
    match (la, m) {
        (1, 0) => F_P_SIGMA,
        (1, 1) => F_P_PI,
        _ => 1.0,
    }
}

/// Diatomic overlap block between an atom with at least one d shell and any
/// other atom, in ZINDO/S AO order, row-major `ni x nj`. With `weighted`, the
/// Zerner sigma/pi factors are folded in, which is the quantity the resonance
/// integral consumes (see [`sp_overlap_block_g`]).
fn spd_overlap_block_g<S: Scalar>(
    ei: &ZindoElement,
    ej: &ZindoElement,
    d: [S; 3],
    weighted: bool,
) -> Vec<S> {
    let ni = ei.n_orb;
    let nj = ej.n_orb;
    let mut out = vec![S::cst(0.0); ni * nj];
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r.val() < 1.0e-14 {
        return out;
    }
    let rot = crate::rotations::Rotation::build(d, true);
    let mut local = [[S::cst(0.0); 9]; 9];
    for (a, row) in local.iter_mut().enumerate().take(ni) {
        for (b, slot) in row.iter_mut().enumerate().take(nj) {
            if LOCAL_M[a] != LOCAL_M[b] {
                continue;
            }
            let (la, lb) = (ZINDO_L[a], ZINDO_L[b]);
            let m = LOCAL_M[a].unsigned_abs();
            let (na, ta, ca) = ei.shell(la);
            let (nb, tb, cb) = ej.shell(lb);
            let mut acc = S::cst(0.0);
            for &(za, wa) in ta.iter().take(ca) {
                for &(zb, wb) in tb.iter().take(cb) {
                    acc = acc
                        + crate::overlap_numeric::overlap_sto(na, za, la, m, nb, zb, lb, r)
                            * (wa * wb);
                }
            }
            let w = if weighted {
                resonance_weight(la, lb, m)
            } else {
                1.0
            };
            *slot = acc * w;
        }
    }
    // Global (Rotation order) block, then reorder to ZINDO/S AO order.
    let mut global = [[S::cst(0.0); 9]; 9];
    for (g, grow) in global.iter_mut().enumerate().take(ni) {
        for (h, slot) in grow.iter_mut().enumerate().take(nj) {
            let mut acc = S::cst(0.0);
            for (a, lrow) in local.iter().enumerate().take(ni) {
                let ra = rot.coeff(g, a);
                for (b, &l) in lrow.iter().enumerate().take(nj) {
                    acc = acc + ra * rot.coeff(h, b) * l;
                }
            }
            *slot = acc;
        }
    }
    for i in 0..ni {
        let gi = if ni == 9 { ZINDO_TO_ROTATION[i] } else { i };
        let pi = if ni == 9 { ZINDO_PHASE[i] } else { 1.0 };
        for j in 0..nj {
            let gj = if nj == 9 { ZINDO_TO_ROTATION[j] } else { j };
            let pj = if nj == 9 { ZINDO_PHASE[j] } else { 1.0 };
            out[i * nj + j] = global[gi][gj] * (pi * pj);
        }
    }
    out
}

/// Resonance-weighted overlap block of any ZINDO/S atom pair, row-major
/// `ni x nj`. s/p pairs keep the closed s/p kernel the oracle suite was built
/// on; pairs with a d shell take the general spd kernel.
fn overlap_block_g<S: Scalar>(ei: &ZindoElement, ej: &ZindoElement, d: [S; 3]) -> Vec<S> {
    if ei.has_d() || ej.has_d() {
        return spd_overlap_block_g(ei, ej, d, true);
    }
    let block = sp_overlap_block_g(ei, ej, d);
    let (ni, nj) = (ei.n_orb, ej.n_orb);
    let mut out = Vec::with_capacity(ni * nj);
    for row in block.iter().take(ni) {
        out.extend(row.iter().take(nj).copied());
    }
    out
}

/// One-centre Coulomb `(aa|bb)` and exchange `(ab|ab)` integrals between AO
/// slots `a` and `b` of one atom (eV), OpenMOPAC `replsn` with `ifroti = 0`.
/// FG14..FG21 are already in their runtime convention (divided by
/// `FG_SCALE_14_24`), so the integer coefficients are MOPAC's own.
fn one_centre_jk(e: &ZindoElement, a: usize, b: usize) -> (f64, f64) {
    let f = &e.fg;
    let (f0ss, f0sd, f0dd) = (f[11], f[12], f[13]);
    let (g1sp, f2pp, g2sd) = (f[14], f[15], f[16]);
    let (g1pd, f2pd, g3pd) = (f[17], f[18], f[19]);
    let (f2dd, f4dd) = (f[20], f[21]);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let (la, lb) = (ZINDO_L[lo], ZINDO_L[hi]);
    if lo == hi {
        let j = match la {
            0 => f0ss,
            1 => f0ss + 4.0 * f2pp,
            _ => f0dd + 4.0 * f2dd + 36.0 * f4dd,
        };
        return (j, j);
    }
    match (la, lb) {
        (0, 1) => (f0ss, g1sp),
        (1, 1) => (f0ss - 2.0 * f2pp, 3.0 * f2pp),
        (0, 2) => (f0sd, g2sd),
        (1, 2) => {
            // p = x, y, z (1..=3); d = z2, x2-y2, xy, xz, yz (4..=8).
            let p = lo - 1;
            let d = hi - 4;
            const J: [[f64; 3]; 5] = [
                [-2.0, -2.0, 4.0],
                [2.0, 2.0, -4.0],
                [2.0, 2.0, -4.0],
                [2.0, -4.0, 2.0],
                [-4.0, 2.0, 2.0],
            ];
            let big = 3.0 * g1pd + 24.0 * g3pd;
            let small = 15.0 * g3pd;
            let k = match (d, p) {
                (0, 0) | (0, 1) => g1pd + 18.0 * g3pd,
                (0, 2) => 4.0 * g1pd + 27.0 * g3pd,
                (1, 2) | (2, 2) | (3, 1) | (4, 0) => small,
                _ => big,
            };
            (f0sd + J[d][p] * f2pd, k)
        }
        _ => {
            // d-d, lo < hi: 4 z2, 5 x2-y2, 6 xy, 7 xz, 8 yz.
            match (lo, hi) {
                (4, 5) | (4, 6) => (f0dd - 4.0 * f2dd + 6.0 * f4dd, 4.0 * f2dd + 15.0 * f4dd),
                (5, 6) => (f0dd + 4.0 * f2dd - 34.0 * f4dd, 35.0 * f4dd),
                (4, 7) | (4, 8) => (f0dd + 2.0 * f2dd - 24.0 * f4dd, f2dd + 30.0 * f4dd),
                _ => (f0dd - 2.0 * f2dd - 4.0 * f4dd, 3.0 * f2dd + 20.0 * f4dd),
            }
        }
    }
}

/// Zerner U-form one-centre diagonal energy of a 9-AO atom (eV), OpenMOPAC
/// `uform` (`nbeta = 5`, `nbf = 9`). The three neutral-atom configurations
/// d(n-2)s2, d(n-1)s1 and d(n)s0 are weighted by FG8, FG9 and FG10; s and p
/// have no d(n)s0 entry and are renormalised by FG8 + FG9.
fn uform_d(e: &ZindoElement, orb: usize) -> f64 {
    let f = &e.fg;
    let (f0ss, f0sd, f0dd) = (f[11], f[12], f[13]);
    let (g1sp, f2pp, g2sd) = (f[14], f[15], f[16]);
    let (g1pd, g3pd, f2dd, f4dd) = (f[17], f[19], f[20], f[21]);
    let icore = e.core_charge.round();
    let weight = |ic: usize| f[8 + (2 - ic)];
    match ZINDO_L[orb] {
        0 => {
            let mut v = 0.0;
            for ic in [2usize, 1] {
                let is = ic as f64;
                let id = icore - is;
                let u = f[1 + (2 - ic)] - (is - 1.0) * f0ss - id * (f0sd - 0.5 * g2sd);
                v += u * weight(ic);
            }
            v / (f[8] + f[9])
        }
        1 => {
            let mut v = 0.0;
            for ic in [2usize, 1] {
                let ip = 1.0;
                // "ZINDO has d->p for Ca and s->p for all else" (uform).
                let (is, id) = if e.z != 20 {
                    (ic as f64 - ip, icore - ic as f64)
                } else {
                    (ic as f64, icore - ic as f64 - 1.0)
                };
                let u = f[3 + (2 - ic)]
                    - (ip - 1.0) * (f0ss - 2.0 * f2pp)
                    - is * (f0ss - 0.5 * g1sp)
                    - id * (f0sd - g1pd - 10.5 * g3pd);
                v += u * weight(ic);
            }
            v / (f[8] + f[9])
        }
        _ => {
            let mut v = 0.0;
            for ic in [2usize, 1, 0] {
                let is = ic as f64;
                let id = icore - is;
                let u = f[5 + (2 - ic)]
                    - (id - 1.0) * (f0dd - f2dd * 14.0 / 9.0 - f4dd * 14.0)
                    - is * (f0sd - 0.5 * g2sd);
                v += u * weight(ic);
            }
            v
        }
    }
}

/// One-centre `<p|r|d>` radial factor of a 9-AO atom (Bohr), OpenMOPAC
/// `dipol`: `sum_k w_k t(zeta_sp, zeta_d,k)` with the angular factor 1/sqrt(5)
/// folded in, so that `<px|x|d(x2-y2)> = pd`.
fn pd_radial(e: &ZindoElement) -> f64 {
    let n = e.n_s as i32;
    let fact = |k: i32| -> f64 { (1..=k).map(f64::from).product() };
    let a = e.zeta_sp;
    let mut pd = 0.0;
    for k in 0..2 {
        let b = e.zeta_d[k];
        if b <= 0.0 {
            continue;
        }
        let t = ((2.0 * a).powi(2 * n + 1) * (2.0 * b).powi(2 * n - 1)
            / (fact(2 * n) * fact(2 * n - 2) * 5.0))
            .sqrt()
            * fact(2 * n)
            / (a + b).powi(2 * n + 1);
        pd += t * e.zeta_weight[k];
    }
    pd
}

/// `<p_axis | r_dir | d>` angular coefficient (multiplies [`pd_radial`]) for
/// the standard positive-phase real functions; `p` and `dir` are 0..3
/// (x, y, z), `d` is 0..5 (z2, x2-y2, xy, xz, yz). Equivalent to OpenMOPAC's
/// `dipol` table, which stores `-<mu|r|nu>`.
fn pd_angular(p: usize, d: usize, dir: usize) -> f64 {
    let s3 = 3.0_f64.sqrt();
    match (d, p, dir) {
        (0, 0, 0) | (0, 1, 1) => -1.0 / s3,
        (0, 2, 2) => 2.0 / s3,
        (1, 0, 0) => 1.0,
        (1, 1, 1) => -1.0,
        (2, 0, 1) | (2, 1, 0) => 1.0,
        (3, 0, 2) | (3, 2, 0) => 1.0,
        (4, 1, 2) | (4, 2, 1) => 1.0,
        _ => 0.0,
    }
}

fn build_overlap(mol: &Molecule, params: &ZindoParameters, basis: &ZBasis) -> Result<Matrix> {
    let n = basis.nao();
    let mut s = Matrix::identity(n);
    for ia in 0..mol.atoms.len() {
        let ei = params.element(mol.atoms[ia].z)?;
        let oi = basis.atom_offset[ia];
        let ni = basis.atom_norb[ia];
        for ja in (ia + 1)..mol.atoms.len() {
            let ej = params.element(mol.atoms[ja].z)?;
            let oj = basis.atom_offset[ja];
            let nj = basis.atom_norb[ja];
            let d = mol.atoms[ja].position - mol.atoms[ia].position;
            let block = overlap_block_g(ei, ej, [d.x, d.y, d.z]);
            for li in 0..ni {
                for lj in 0..nj {
                    s[(oi + li, oj + lj)] = block[li * nj + lj];
                    s[(oj + lj, oi + li)] = block[li * nj + lj];
                }
            }
        }
    }
    Ok(s)
}

/// Zerner U-form one-centre diagonal energy for the s/p path (eV).
fn uform_sp(e: &ZindoElement, orb: usize) -> f64 {
    let f0 = e.fg[11];
    let g1 = e.fg[14];
    let f2 = e.fg[15];
    let zc = e.core_charge.max(0.0);
    // The two spectroscopic atomic configurations and their mixing weights are
    // FG1/FG2 (s) or FG3/FG4 (p), with FG8/FG9 probabilities.  FG10 is the d
    // configuration weight and is irrelevant for the s/p branch.
    let weights = [e.fg[8], e.fg[9]];
    let wsum = (weights[0] + weights[1]).max(1.0e-30);
    let mut value = 0.0;
    if orb == 0 {
        let is = zc.min(2.0);
        let ip = zc - is;
        let ips = [e.fg[1], e.fg[2]];
        for k in 0..2 {
            if weights[k] == 0.0 {
                continue;
            }
            let u = ips[k] - (is - 1.0).max(0.0) * f0 - ip * (f0 - 0.5 * g1);
            value += weights[k] * u;
        }
    } else {
        let ip = (zc - 2.0).max(1.0);
        let is = zc - ip;
        let ipp = [e.fg[3], e.fg[4]];
        for k in 0..2 {
            if weights[k] == 0.0 {
                continue;
            }
            let u = ipp[k] - (ip - 1.0).max(0.0) * (f0 - 2.0 * f2) - is * (f0 - 0.5 * g1);
            value += weights[k] * u;
        }
    }
    value / wsum
}

/// Build the INDO/S Coulomb (J) and exchange (K) AO-pair kernels used by the
/// closed-shell SCF and by the CIS integral transformation.
///
/// `j[mu][nu]` is the Coulomb integral `(mu mu|nu nu)`: `gamma_AB` when the two
/// AOs sit on different atoms, the one-centre Slater-Condon combination when
/// they share an atom.
///
/// `k[mu][nu]` is the *exchange integral* `(mu nu|mu nu)`, which under ZDO
/// exists **only within one atom** - differential overlap between AOs on
/// different atoms is zero by construction, so `k` is zero off-atom. INDO's
/// defining feature over CNDO is precisely that it keeps these one-centre
/// exchange terms (`G1`, `3*F2`).
///
/// The `-0.5 * P_mu_nu * gamma_AB` term in the two-centre Fock element is *not*
/// a two-centre exchange integral: it is the Coulomb integral `(mu mu|nu nu)`
/// appearing in the exchange contraction `sum_lambda_sigma P_lambda_sigma
/// (mu lambda|nu sigma)` at `lambda = mu`, `sigma = nu`. The Fock builders
/// therefore read `j` there, not `k`.
fn build_jk(
    mol: &Molecule,
    params: &ZindoParameters,
    basis: &ZBasis,
) -> Result<(Matrix, Matrix, f64)> {
    let n = basis.nao();
    let mut j = Matrix::zeros(n, n);
    let mut k = Matrix::zeros(n, n);
    for mu in 0..n {
        let am = basis.aos[mu];
        let em = params.element(mol.atoms[am.atom].z)?;
        for nu in 0..n {
            let an = basis.aos[nu];
            let en = params.element(mol.atoms[an.atom].z)?;
            if am.atom != an.atom {
                let r_ang = (mol.atoms[am.atom].position - mol.atoms[an.atom].position).norm()
                    * ZINDO_AU2ANG;
                let g = gamma1(
                    em.channel_f0(zindo_channel(am.orb)),
                    en.channel_f0(zindo_channel(an.orb)),
                    r_ang,
                );
                j[(mu, nu)] = g;
                // k stays zero: (mu nu|mu nu) vanishes across atoms under ZDO.
                continue;
            }
            if em.has_d() {
                let (jv, kv) = one_centre_jk(em, am.orb, an.orb);
                j[(mu, nu)] = jv;
                k[(mu, nu)] = kv;
                continue;
            }
            let f0 = em.fg[11];
            let g1 = em.fg[14];
            let f2 = em.fg[15];
            match (am.orb, an.orb) {
                (a, b) if a == b => {
                    j[(mu, nu)] = if a == 0 { f0 } else { f0 + 4.0 * f2 };
                    k[(mu, nu)] = j[(mu, nu)];
                }
                (0, 1..=3) | (1..=3, 0) => {
                    j[(mu, nu)] = f0;
                    k[(mu, nu)] = g1;
                }
                (1..=3, 1..=3) => {
                    j[(mu, nu)] = f0 - 2.0 * f2;
                    k[(mu, nu)] = 3.0 * f2;
                }
                _ => {}
            }
        }
    }
    let mut ecore = 0.0;
    for ia in 0..mol.atoms.len() {
        let ei = params.element(mol.atoms[ia].z)?;
        for ja in (ia + 1)..mol.atoms.len() {
            let ej = params.element(mol.atoms[ja].z)?;
            let r_ang = (mol.atoms[ia].position - mol.atoms[ja].position).norm() * ZINDO_AU2ANG;
            ecore += pair_core(ei, ej, &pair_gammas(ei, ej, r_ang));
        }
    }
    Ok((j, k, ecore))
}

fn build_core(
    mol: &Molecule,
    params: &ZindoParameters,
    basis: &ZBasis,
    overlap: &Matrix,
) -> Result<Matrix> {
    let n = basis.nao();
    let mut h = Matrix::zeros(n, n);
    for mu in 0..n {
        let a = basis.aos[mu];
        let ea = params.element(mol.atoms[a.atom].z)?;
        let mut diag = if ea.has_d() {
            uform_d(ea, a.orb)
        } else {
            uform_sp(ea, a.orb)
        };
        let ca = zindo_channel(a.orb);
        for ib in 0..mol.atoms.len() {
            if ib == a.atom {
                continue;
            }
            let eb = params.element(mol.atoms[ib].z)?;
            let r_ang = (mol.atoms[a.atom].position - mol.atoms[ib].position).norm() * ZINDO_AU2ANG;
            let g = pair_gammas(ea, eb, r_ang);
            let zb = eb.channel_core();
            diag -= zb[0] * g[ca][0] + zb[1] * g[ca][1];
        }
        h[(mu, mu)] = diag;
        for nu in 0..mu {
            let b = basis.aos[nu];
            let eb = params.element(mol.atoms[b.atom].z)?;
            let hij = 0.5 * (ea.beta_for_orb(a.orb) + eb.beta_for_orb(b.orb)) * overlap[(mu, nu)];
            h[(mu, nu)] = hij;
            h[(nu, mu)] = hij;
        }
    }
    Ok(h)
}

fn build_fock_closed(h: &Matrix, p: &Matrix, j: &Matrix, k: &Matrix, basis: &ZBasis) -> Matrix {
    let n = basis.nao();
    let mut f = h.clone();
    for mu in 0..n {
        let am = basis.aos[mu];
        let mut d = h[(mu, mu)];
        for nu in 0..n {
            let an = basis.aos[nu];
            if mu == nu {
                d += 0.5 * p[(nu, nu)] * j[(mu, nu)];
            } else if am.atom == an.atom {
                d += p[(nu, nu)] * (j[(mu, nu)] - 0.5 * k[(mu, nu)]);
            } else {
                d += p[(nu, nu)] * j[(mu, nu)];
            }
        }
        f[(mu, mu)] = d;
        for nu in 0..mu {
            let an = basis.aos[nu];
            let v = if am.atom == an.atom {
                h[(mu, nu)] + (1.5 * k[(mu, nu)] - 0.5 * j[(mu, nu)]) * p[(mu, nu)]
            } else {
                // Coulomb integral in the exchange position, not a two-centre
                // exchange integral - see build_jk.
                h[(mu, nu)] - 0.5 * j[(mu, nu)] * p[(mu, nu)]
            };
            f[(mu, nu)] = v;
            f[(nu, mu)] = v;
        }
    }
    f
}

/// Spin-resolved INDO/S Fock matrices. The equations reduce exactly to the
/// closed-shell form when `P_alpha = P_beta = P / 2`.
fn build_fock_uhf(
    h: &Matrix,
    pa: &Matrix,
    pb: &Matrix,
    j: &Matrix,
    k: &Matrix,
    basis: &ZBasis,
) -> (Matrix, Matrix) {
    let n = basis.nao();
    let pt = add_matrix(pa, pb);
    let mut fa = h.clone();
    let mut fb = h.clone();
    for mu in 0..n {
        let am = basis.aos[mu];
        let mut da = h[(mu, mu)];
        let mut db = h[(mu, mu)];
        for nu in 0..n {
            let an = basis.aos[nu];
            if mu == nu || am.atom == an.atom {
                da += pt[(nu, nu)] * j[(mu, nu)] - pa[(nu, nu)] * k[(mu, nu)];
                db += pt[(nu, nu)] * j[(mu, nu)] - pb[(nu, nu)] * k[(mu, nu)];
            } else {
                da += pt[(nu, nu)] * j[(mu, nu)];
                db += pt[(nu, nu)] * j[(mu, nu)];
            }
        }
        fa[(mu, mu)] = da;
        fb[(mu, mu)] = db;
        for nu in 0..mu {
            let an = basis.aos[nu];
            let (va, vb) = if am.atom == an.atom {
                (
                    h[(mu, nu)] + 2.0 * k[(mu, nu)] * pt[(mu, nu)]
                        - (j[(mu, nu)] + k[(mu, nu)]) * pa[(mu, nu)],
                    h[(mu, nu)] + 2.0 * k[(mu, nu)] * pt[(mu, nu)]
                        - (j[(mu, nu)] + k[(mu, nu)]) * pb[(mu, nu)],
                )
            } else {
                // As in build_fock_closed: the two-centre exchange position is
                // fed by the Coulomb integral gamma_AB, which lives in j.
                (
                    h[(mu, nu)] - j[(mu, nu)] * pa[(mu, nu)],
                    h[(mu, nu)] - j[(mu, nu)] * pb[(mu, nu)],
                )
            };
            fa[(mu, nu)] = va;
            fa[(nu, mu)] = va;
            fb[(mu, nu)] = vb;
            fb[(nu, mu)] = vb;
        }
    }
    (fa, fb)
}

fn atomic_density(mol: &Molecule, params: &ZindoParameters, basis: &ZBasis) -> Result<Matrix> {
    let mut p = sad_density_sp(basis.nao(), &valence_shells(mol, params, basis)?);
    // A 9-AO atom starts from its own neutral-atom configuration mixture: the
    // expected s population FG9 + 2 FG8 in s, the rest spread over the five d
    // AOs, and the 4p shell empty -- not s2 p(n-2)/3, which is what the
    // shared s/p guess would make of a transition metal.
    for (ia, atom) in mol.atoms.iter().enumerate() {
        let e = params.element(atom.z)?;
        if !e.has_d() {
            continue;
        }
        let o = basis.atom_offset[ia];
        let zc = e.core_charge.max(0.0);
        let ns = (e.fg[9] + 2.0 * e.fg[8]).clamp(0.0, zc.min(2.0));
        let nd = (zc - ns).max(0.0) / 5.0;
        p[(o, o)] = ns;
        for q in 1..4 {
            p[(o + q, o + q)] = 0.0;
        }
        for q in 4..9 {
            p[(o + q, o + q)] = nd;
        }
    }
    Ok(p)
}

/// `(first AO index, AO count, core charge)` per atom, the shape the shared
/// guess builders in [`crate::scf_accel`] take.
fn valence_shells(
    mol: &Molecule,
    params: &ZindoParameters,
    basis: &ZBasis,
) -> Result<Vec<(usize, usize, f64)>> {
    (0..mol.atoms.len())
        .map(|ia| -> Result<(usize, usize, f64)> {
            let e = params.element(mol.atoms[ia].z)?;
            Ok((basis.atom_offset[ia], e.n_orb, e.core_charge))
        })
        .collect()
}

fn electron_count(mol: &Molecule, params: &ZindoParameters, charge: f64) -> Result<usize> {
    let q = charge.round();
    if (charge - q).abs() > 1.0e-8 {
        return Err(XndoError::InvalidInput(
            "ZINDO/S charge must be an integer number of electrons".into(),
        ));
    }
    let mut ne = -q as i64;
    for atom in &mol.atoms {
        ne += params.element(atom.z)?.core_charge.round() as i64;
    }
    if ne < 0 {
        return Err(XndoError::InvalidInput(
            "negative ZINDO/S electron count".into(),
        ));
    }
    Ok(ne as usize)
}

fn electron_partition(ne: usize, multiplicity: usize) -> Result<(usize, usize)> {
    if multiplicity == 0 {
        return Err(XndoError::InvalidInput(
            "ZINDO/S multiplicity must be at least one".into(),
        ));
    }
    let unpaired = multiplicity - 1;
    if unpaired > ne || !(ne - unpaired).is_multiple_of(2) {
        return Err(XndoError::InvalidInput(format!(
            "ZINDO/S electron count {ne} is incompatible with multiplicity {multiplicity}"
        )));
    }
    let n_beta = (ne - unpaired) / 2;
    Ok((n_beta + unpaired, n_beta))
}

fn sub_matrix(a: &Matrix, b: &Matrix) -> Matrix {
    let mut result = Matrix::zeros(a.rows, a.cols);
    for index in 0..result.as_slice().len() {
        result.as_mut_slice()[index] = a.as_slice()[index] - b.as_slice()[index];
    }
    result
}

fn charges(
    mol: &Molecule,
    params: &ZindoParameters,
    basis: &ZBasis,
    p: &Matrix,
) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(mol.atoms.len());
    for ia in 0..mol.atoms.len() {
        let e = params.element(mol.atoms[ia].z)?;
        let o = basis.atom_offset[ia];
        let mut pop = 0.0;
        for q in 0..basis.atom_norb[ia] {
            pop += p[(o + q, o + q)];
        }
        out.push(e.core_charge - pop);
    }
    Ok(out)
}

/// Zerner INDO/S RHF or UHF SCF for fixed molecular geometry.
pub fn run_zindo_s(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<ZindoResult> {
    mol.validate_geometry()?;
    let basis = ZBasis::build(mol, params)?;
    let n = basis.nao();
    if n == 0 {
        return Err(XndoError::InvalidInput(
            "ZINDO/S molecule has no basis functions".into(),
        ));
    }
    let (charge, multiplicity) =
        crate::system::resolve_charge_multiplicity(mol, options.charge, options.multiplicity)?;
    let ne = electron_count(mol, params, charge)?;
    let (n_alpha, n_beta) = electron_partition(ne, multiplicity)?;
    if n_alpha > n || n_beta > n {
        return Err(XndoError::InvalidInput(format!(
            "ZINDO/S has {ne} electrons but only {n} spatial orbitals"
        )));
    }
    let reference = match options.reference {
        Reference::Auto => {
            if n_alpha == n_beta {
                Reference::Rhf
            } else {
                Reference::Uhf
            }
        }
        value => value,
    };
    if reference == Reference::Rhf && n_alpha != n_beta {
        return Err(XndoError::InvalidInput(format!(
            "ZINDO/S RHF is incompatible with {n_alpha} alpha and {n_beta} beta electrons; use UHF or Auto"
        )));
    }
    let overlap = build_overlap(mol, params, &basis)?;
    let h = build_core(mol, params, &basis, &overlap)?;
    let (j, k, core_ev) = build_jk(mol, params, &basis)?;
    let guess = atomic_density(mol, params, &basis)?;
    // The metal d orbitals the optional d penalty raises.
    let d_aos: Vec<usize> = basis
        .aos
        .iter()
        .enumerate()
        .filter(|(_, ao)| ao.orb >= 4)
        .map(|(i, _)| i)
        .collect();
    let controls = PathControls::new(
        &ScfSettings {
            e_tol_ev: options.e_tol_ev,
            p_tol: options.p_tol,
            max_scf: options.max_scf,
            adiis_switch: options.adiis_switch,
            level_shift_ev: options.level_shift_ev,
            damping: options.damping,
            penalty_start_ev: options.d_penalty_start,
            penalty_iters: options.d_penalty_iters,
        },
        options.accelerator,
        d_aos,
    )?;
    // Start from the superposition of atomic densities itself.
    //
    // This used to diagonalise the SAD matrix and take its leading columns. That
    // is wrong twice over. `symmetric_eigen` returns eigenvalues in *ascending*
    // order, so the leading columns are the orbitals with the **smallest**
    // atomic populations: for BH the guess is diag(2, 1/3, 1/3, 1/3, 1) and the
    // first two columns are two of the three degenerate p orbitals, so the
    // iteration began with all four electrons in p and none in s. And because
    // the AO basis is fixed to the global axes while the molecule is not, which
    // p orbitals those are depends on the molecule's orientation -- putting the
    // electrons in pi orbitals for a bond along z and in a sigma orbital for a
    // bond along x. That is what made the converged energy orientation-dependent
    // (`tests/data/ORACLE_NOTES.md` item 19).
    //
    // `atomic_density` already returns a total density with the right trace, so
    // it is the guess; the NDDO driver uses its own SAD the same way.
    if reference == Reference::Rhf {
        let n_occ = n_alpha;
        let solve = |start: Matrix| -> Result<ZindoResult> {
            let mut p = start;
            let mut last_e = f64::INFINITY;
            let mut last_err = f64::INFINITY;
            let mut accel = Accelerator::new(
                basis.nao(),
                options.accelerator,
                options.adiis_switch,
                options.scf_memory_mb,
            );
            for iter in 1..=options.max_scf {
                let f = build_fock_closed(&h, &p, &j, &k, &basis);
                // The energy belongs to the density that built this Fock, so it
                // is evaluated here rather than from a second Fock build after
                // the update -- which is also what removes the duplicate build
                // this loop used to do every iteration.
                let e = 0.5 * p.frobenius_dot(&add_matrix(&h, &f));
                let f_use = controls.fock_to_diagonalise(accel.step(f, &p), &p, 2.0, iter - 1);
                let (_, c) = symmetric_eigen(&f_use)?;
                let raw = c.leading_columns_gram(n_occ, 2.0);
                let p_err = raw.rms_difference(&p);
                let p_next = controls.damp(raw, &p);
                let e_err = (e - last_e).abs();
                p = p_next;
                last_e = e;
                last_err = p_err;
                if iter > 1
                    && !controls.penalty_active(iter - 1)
                    && p_err < options.p_tol
                    && e_err < options.e_tol_ev
                    && self_consistent(
                        &build_fock_closed(&h, &p, &j, &k, &basis),
                        &p,
                        options.p_tol,
                    )
                {
                    let f0 = build_fock_closed(&h, &p, &j, &k, &basis);
                    let (eps, c) = symmetric_eigen(&f0)?;
                    let p_final = c.leading_columns_gram(n_occ, 2.0);
                    let f_final = build_fock_closed(&h, &p_final, &j, &k, &basis);
                    let electronic_ev = 0.5 * p_final.frobenius_dot(&add_matrix(&h, &f_final));
                    let dipole = scale3(
                        permanent_dipole_au(
                            mol,
                            params,
                            &basis,
                            &p_final,
                            &ao_position_matrices(mol, params, &basis)?,
                        )?,
                        GROUND_DEBYE_PER_E_BOHR,
                    );
                    return Ok(ZindoResult {
                        density: p_final.clone(),
                        fock: f_final,
                        fock_beta: None,
                        mo_coeff: c,
                        mo_coeff_beta: None,
                        mo_energies_ev: eps,
                        mo_energies_beta_ev: None,
                        n_occ,
                        n_alpha,
                        n_beta,
                        spin_density: None,
                        unrestricted: false,
                        electronic_ev,
                        core_ev,
                        total_ev: electronic_ev + core_ev,
                        charges: charges(mol, params, &basis, &p_final)?,
                        dipole_debye: dipole,
                        dipole_magnitude_debye: norm3(dipole),
                        iterations: iter,
                        converged: true,
                    });
                }
            }
            Err(XndoError::ScfNotConverged {
                iterations: options.max_scf,
                error: last_err,
            })
        };
        // A closed shell can converge onto a saddle of the RHF energy: a
        // transition-metal complex with near-degenerate d levels settles on
        // the more symmetric of two solutions when the lower one breaks the
        // symmetry of the start. Test the converged solution for an RHF ->
        // RHF instability and, if there is one, reconverge from below it.
        stable_lowest_solution(
            vec![guess],
            solve,
            |r| r.total_ev,
            |_| true,
            |r| {
                let fock = |p: &Matrix| -> Result<(Matrix, f64)> {
                    let f = build_fock_closed(&h, p, &j, &k, &basis);
                    let e = 0.5 * p.frobenius_dot(&add_matrix(&h, &f));
                    Ok((f, e))
                };
                rhf_instability_escape(&r.density, n_occ, &fock)
            },
            false,
        )
    } else {
        // One SCF per candidate start, keeping the lowest: an open shell's
        // unpaired electron is assigned by the *first* Fock matrix, which a guess
        // can order wrongly in a way converging harder never undoes. See
        // `scf_accel::open_shell_starts`.
        let solve = |start: OpenShellStart| -> Result<ZindoResult> {
            let (mut pa, mut pb, mode) = start;
            let mut last_e = f64::INFINITY;
            let mut last_err = f64::INFINITY;
            // One accelerator for both spin channels, as on the RHF path above and
            // in the other three engines. This loop had none at all, so the UHF
            // ZINDO/S path was the one place the A-DIIS/CDIIS default did not apply.
            let mut accel = Accelerator::new_uhf(
                basis.nao(),
                mode,
                options.adiis_switch,
                options.scf_memory_mb,
            );
            for iter in 1..=options.max_scf {
                let (fa, fb) = build_fock_uhf(&h, &pa, &pb, &j, &k, &basis);
                let (fa_use, fb_use) = accel.step_uhf(fa, fb, &pa, &pb);
                let fa_use = controls.fock_to_diagonalise(fa_use, &pa, 1.0, iter - 1);
                let fb_use = controls.fock_to_diagonalise(fb_use, &pb, 1.0, iter - 1);
                let (_, ca) = symmetric_eigen(&fa_use)?;
                let (_, cb) = symmetric_eigen(&fb_use)?;
                let pa_raw = ca.leading_columns_gram(n_alpha, 1.0);
                let pb_raw = cb.leading_columns_gram(n_beta, 1.0);
                let raw_err = pa_raw.rms_difference(&pa).max(pb_raw.rms_difference(&pb));
                let pa_next = controls.damp(pa_raw, &pa);
                let pb_next = controls.damp(pb_raw, &pb);
                let (fa_next, fb_next) = build_fock_uhf(&h, &pa_next, &pb_next, &j, &k, &basis);
                let total_next = add_matrix(&pa_next, &pb_next);
                let e = 0.5
                    * (total_next.frobenius_dot(&h)
                        + pa_next.frobenius_dot(&fa_next)
                        + pb_next.frobenius_dot(&fb_next));
                let p_err = raw_err;
                let e_err = (e - last_e).abs();
                pa = pa_next;
                pb = pb_next;
                last_e = e;
                last_err = p_err;
                let consistent = |pa: &Matrix, pb: &Matrix| {
                    let (fa, fb) = build_fock_uhf(&h, pa, pb, &j, &k, &basis);
                    self_consistent(&fa, pa, options.p_tol)
                        && self_consistent(&fb, pb, options.p_tol)
                };
                if !controls.penalty_active(iter - 1)
                    && p_err < options.p_tol
                    && e_err < options.e_tol_ev
                    && consistent(&pa, &pb)
                {
                    let (fa0, fb0) = build_fock_uhf(&h, &pa, &pb, &j, &k, &basis);
                    let (eps_a, ca) = symmetric_eigen(&fa0)?;
                    let (eps_b, cb) = symmetric_eigen(&fb0)?;
                    let pa_final = ca.leading_columns_gram(n_alpha, 1.0);
                    let pb_final = cb.leading_columns_gram(n_beta, 1.0);
                    let density = add_matrix(&pa_final, &pb_final);
                    let (fa_final, fb_final) =
                        build_fock_uhf(&h, &pa_final, &pb_final, &j, &k, &basis);
                    let electronic_ev = 0.5
                        * (density.frobenius_dot(&h)
                            + pa_final.frobenius_dot(&fa_final)
                            + pb_final.frobenius_dot(&fb_final));
                    let dipole = scale3(
                        permanent_dipole_au(
                            mol,
                            params,
                            &basis,
                            &density,
                            &ao_position_matrices(mol, params, &basis)?,
                        )?,
                        GROUND_DEBYE_PER_E_BOHR,
                    );
                    return Ok(ZindoResult {
                        density: density.clone(),
                        fock: fa_final,
                        fock_beta: Some(fb_final),
                        mo_coeff: ca,
                        mo_coeff_beta: Some(cb),
                        mo_energies_ev: eps_a,
                        mo_energies_beta_ev: Some(eps_b),
                        n_occ: n_alpha,
                        n_alpha,
                        n_beta,
                        spin_density: Some(sub_matrix(&pa_final, &pb_final)),
                        unrestricted: true,
                        electronic_ev,
                        core_ev,
                        total_ev: electronic_ev + core_ev,
                        charges: charges(mol, params, &basis, &density)?,
                        dipole_debye: dipole,
                        dipole_magnitude_debye: norm3(dipole),
                        iterations: iter,
                        converged: true,
                    });
                }
            }
            Err(XndoError::ScfNotConverged {
                iterations: options.max_scf,
                error: last_err,
            })
        };
        stable_lowest_solution(
            open_shell_starts(
                &guess,
                &valence_shells(mol, params, &basis)?,
                n_alpha,
                n_beta,
                &open_shell_accelerators(options.accelerator, options.open_shell_search),
                options.open_shell_search,
            ),
            solve,
            |r| r.total_ev,
            |_| true,
            |r| match r.spin_density.as_ref() {
                Some(s) => {
                    let mut pa = r.density.clone();
                    let mut pb = r.density.clone();
                    for ((a, b), s) in pa
                        .as_mut_slice()
                        .iter_mut()
                        .zip(pb.as_mut_slice().iter_mut())
                        .zip(s.as_slice())
                    {
                        *a = 0.5 * (*a + s);
                        *b = 0.5 * (*b - s);
                    }
                    let fock = |pa: &Matrix, pb: &Matrix| -> Result<(Matrix, Matrix, f64)> {
                        let (fa, fb) = build_fock_uhf(&h, pa, pb, &j, &k, &basis);
                        let pt = add_matrix(pa, pb);
                        let e = 0.5
                            * (pt.frobenius_dot(&h)
                                + pa.frobenius_dot(&fa)
                                + pb.frobenius_dot(&fb));
                        Ok((fa, fb, e))
                    };
                    Ok(uhf_instability_escape(&pa, &pb, n_alpha, n_beta, &fock)?
                        .map(|(pa, pb)| (pa, pb, options.accelerator)))
                }
                None => Ok(None),
            },
            options.open_shell_search == OpenShellSearch::Extended,
        )
    }
}

/// Analytic Cartesian RHF/UHF ground-state gradient in eV/Bohr.
pub(crate) fn analytic_ground_gradient(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<(ZindoResult, Vec<Vec3>)> {
    let result = run_zindo_s(mol, params, options)?;
    let basis = ZBasis::build(mol, params)?;
    let spin = result
        .spin_density
        .as_ref()
        .map(|density| spin_densities(&result.density, density));
    let mut gradient = vec![Vec3::zero(); mol.atoms.len()];
    for ia in 0..mol.atoms.len() {
        let ea = params.element(mol.atoms[ia].z)?;
        let oa = basis.atom_offset[ia];
        let na = basis.atom_norb[ia];
        let pop_a = channel_populations(&result.density, oa, na);
        for ib in (ia + 1)..mol.atoms.len() {
            let eb = params.element(mol.atoms[ib].z)?;
            let ob = basis.atom_offset[ib];
            let nb = basis.atom_norb[ib];
            let pop_b = channel_populations(&result.density, ob, nb);
            let d = mol.atoms[ib].position - mol.atoms[ia].position;
            if d.norm() < 1.0e-12 {
                return Err(XndoError::InvalidInput(
                    "coincident atoms in ZINDO/S".into(),
                ));
            }
            let dv = [Dual::var(d.x, 0), Dual::var(d.y, 1), Dual::var(d.z, 2)];
            let r_bohr = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
            let gamma = pair_gammas(ea, eb, r_bohr * ZINDO_AU2ANG);
            let overlap = overlap_block_g(ea, eb, dv);
            let mut resonance = Dual::constant(0.0);
            for i in 0..na {
                for j in 0..nb {
                    let beta = 0.5 * (ea.beta_for_orb(i) + eb.beta_for_orb(j));
                    resonance =
                        resonance + overlap[i * nb + j] * (result.density[(oa + i, ob + j)] * beta);
                }
            }
            let exchange = match &spin {
                Some((alpha, beta)) => exchange_channels_uhf(alpha, beta, oa, na, ob, nb),
                None => exchange_channels_rhf(&result.density, oa, na, ob, nb),
            };
            let core = pair_core(ea, eb, &gamma);
            let pair_derivative = pair_energy_channels(
                &gamma,
                core,
                ea.channel_core(),
                eb.channel_core(),
                pop_a,
                pop_b,
                exchange,
                resonance,
            );
            let dg = Vec3::new(
                pair_derivative.d[0],
                pair_derivative.d[1],
                pair_derivative.d[2],
            );
            gradient[ia] -= dg;
            gradient[ib] += dg;
        }
    }
    Ok((result, gradient))
}

/// AO populations of one atom by gamma channel: `[s/p, d]`.
fn channel_populations(density: &Matrix, offset: usize, norb: usize) -> [f64; 2] {
    let mut p = [0.0; 2];
    for q in 0..norb {
        p[zindo_channel(q)] += density[(offset + q, offset + q)];
    }
    p
}

/// RHF two-centre exchange weights `sum 0.5 P_mu_nu^2` by channel pair.
fn exchange_channels_rhf(
    density: &Matrix,
    oa: usize,
    na: usize,
    ob: usize,
    nb: usize,
) -> [[f64; 2]; 2] {
    let mut x = [[0.0; 2]; 2];
    for i in 0..na {
        for q in 0..nb {
            let p = density[(oa + i, ob + q)];
            x[zindo_channel(i)][zindo_channel(q)] += 0.5 * p * p;
        }
    }
    x
}

/// UHF two-centre exchange weights `sum (Pa^2 + Pb^2)` by channel pair.
fn exchange_channels_uhf(
    alpha: &Matrix,
    beta: &Matrix,
    oa: usize,
    na: usize,
    ob: usize,
    nb: usize,
) -> [[f64; 2]; 2] {
    let mut x = [[0.0; 2]; 2];
    for i in 0..na {
        for q in 0..nb {
            let pa = alpha[(oa + i, ob + q)];
            let pb = beta[(oa + i, ob + q)];
            x[zindo_channel(i)][zindo_channel(q)] += pa * pa + pb * pb;
        }
    }
    x
}

/// Geometry-dependent energy of one atom pair at a fixed density, summed over
/// gamma channels: `sum_ab G_ab [(P_a - Zw_a)(P_b - Zw_b) - X_ab] + 2 res`,
/// the channel-resolved form of `zdo_gradient::pair_energy` (the core-core term is
/// passed once, as `core`).
#[allow(clippy::too_many_arguments)]
fn pair_energy_channels<S: Scalar>(
    gamma: &[[S; 2]; 2],
    core: S,
    core_a: [f64; 2],
    core_b: [f64; 2],
    population_a: [f64; 2],
    population_b: [f64; 2],
    exchange: [[f64; 2]; 2],
    resonance: S,
) -> S {
    let mut e = core + resonance * 2.0;
    for a in 0..2 {
        for b in 0..2 {
            let weight = -core_b[b] * population_a[a] - core_a[a] * population_b[b]
                + population_a[a] * population_b[b]
                - exchange[a][b];
            if weight != 0.0 {
                e = e + gamma[a][b] * weight;
            }
        }
    }
    e
}

/// Everything about one atom pair that the derivative paths need, with the
/// geometry dependence carried to second order.
struct ZindoPairDerivatives {
    ia: usize,
    ib: usize,
    oa: usize,
    ob: usize,
    na: usize,
    nb: usize,
    /// Two-centre gammas by channel, `gamma[channel on A][channel on B]`.
    gamma: [[Dual2; 2]; 2],
    /// Resonance-weighted overlap, row-major `na x nb`.
    overlap: Vec<Dual2>,
    /// Averaged resonance parameter `(beta_mu + beta_nu) / 2`, row-major.
    beta: Vec<f64>,
    core: Dual2,
    core_a: [f64; 2],
    core_b: [f64; 2],
    exchange: [[f64; 2]; 2],
    population_a: [f64; 2],
    population_b: [f64; 2],
}

impl ZindoPairDerivatives {
    fn new(
        mol: &Molecule,
        params: &ZindoParameters,
        basis: &ZBasis,
        (ia, ib): (usize, usize),
        density: &Matrix,
        exchange: [[f64; 2]; 2],
    ) -> Result<Self> {
        let ea = params.element(mol.atoms[ia].z)?;
        let eb = params.element(mol.atoms[ib].z)?;
        let (oa, ob) = (basis.atom_offset[ia], basis.atom_offset[ib]);
        let (na, nb) = (basis.atom_norb[ia], basis.atom_norb[ib]);
        let d = mol.atoms[ib].position - mol.atoms[ia].position;
        let dv = [Dual2::var(d.x, 0), Dual2::var(d.y, 1), Dual2::var(d.z, 2)];
        let r_bohr = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
        let gamma = pair_gammas(ea, eb, r_bohr * ZINDO_AU2ANG);
        let overlap = overlap_block_g(ea, eb, dv);
        let mut beta = Vec::with_capacity(na * nb);
        for i in 0..na {
            for q in 0..nb {
                beta.push(0.5 * (ea.beta_for_orb(i) + eb.beta_for_orb(q)));
            }
        }
        Ok(Self {
            ia,
            ib,
            oa,
            ob,
            na,
            nb,
            core: pair_core(ea, eb, &gamma),
            gamma,
            overlap,
            beta,
            core_a: ea.channel_core(),
            core_b: eb.channel_core(),
            exchange,
            population_a: channel_populations(density, oa, na),
            population_b: channel_populations(density, ob, nb),
        })
    }

    #[inline]
    fn gamma_ao(&self, i: usize, q: usize) -> &Dual2 {
        &self.gamma[zindo_channel(i)][zindo_channel(q)]
    }

    /// Pair energy at the fixed density `density` (value, gradient, Hessian
    /// with respect to the displacement `R_B - R_A`).
    fn fixed_energy(&self, density: &Matrix) -> Dual2 {
        let mut resonance = Dual2::constant(0.0);
        for i in 0..self.na {
            for q in 0..self.nb {
                let k = i * self.nb + q;
                resonance = resonance
                    + self.overlap[k] * (density[(self.oa + i, self.ob + q)] * self.beta[k]);
            }
        }
        pair_energy_channels(
            &self.gamma,
            self.core,
            self.core_a,
            self.core_b,
            self.population_a,
            self.population_b,
            self.exchange,
            resonance,
        )
    }

    /// First-order skeleton Fock derivative of this pair, added into
    /// `skeleton[coordinate]`. `exchange_density` and `exchange_scale` set the
    /// two-centre exchange term: the total density and 1/2 for RHF, a spin
    /// density and 1 for one UHF channel.
    fn add_skeleton(
        &self,
        exchange_density: &Matrix,
        exchange_scale: f64,
        skeleton: &mut [Matrix],
    ) {
        for axis in 0..3 {
            for &(atom, sign) in &[(self.ia, -1.0), (self.ib, 1.0)] {
                let coordinate = 3 * atom + axis;
                let out = &mut skeleton[coordinate];
                for i in 0..self.na {
                    let a = zindo_channel(i);
                    let mut v = 0.0;
                    for b in 0..2 {
                        v += (self.population_b[b] - self.core_b[b]) * self.gamma[a][b].g[axis];
                    }
                    out[(self.oa + i, self.oa + i)] += sign * v;
                }
                for q in 0..self.nb {
                    let b = zindo_channel(q);
                    let mut v = 0.0;
                    for a in 0..2 {
                        v += (self.population_a[a] - self.core_a[a]) * self.gamma[a][b].g[axis];
                    }
                    out[(self.ob + q, self.ob + q)] += sign * v;
                }
                for i in 0..self.na {
                    for q in 0..self.nb {
                        let (mu, nu) = (self.oa + i, self.ob + q);
                        let k = i * self.nb + q;
                        let value = self.beta[k] * self.overlap[k].g[axis]
                            - exchange_scale
                                * exchange_density[(mu, nu)]
                                * self.gamma_ao(i, q).g[axis];
                        out[(mu, nu)] += sign * value;
                        out[(nu, mu)] += sign * value;
                    }
                }
            }
        }
    }

    /// `dJ/dx` of this pair (the two-centre Coulomb block); `dK/dx` is zero.
    fn add_jk_derivative(&self, coordinate: usize, jx: &mut Matrix) {
        let Some((axis, sign)) = pair_coordinate(self, coordinate) else {
            return;
        };
        for i in 0..self.na {
            for q in 0..self.nb {
                let value = sign * self.gamma_ao(i, q).g[axis];
                jx[(self.oa + i, self.ob + q)] = value;
                jx[(self.ob + q, self.oa + i)] = value;
            }
        }
    }

    /// `d2J/dx dy` of this pair.
    fn add_jk_second_derivative(&self, coordinate_x: usize, coordinate_y: usize, jxy: &mut Matrix) {
        let (Some((axis_x, sign_x)), Some((axis_y, sign_y))) = (
            pair_coordinate(self, coordinate_x),
            pair_coordinate(self, coordinate_y),
        ) else {
            return;
        };
        for i in 0..self.na {
            for q in 0..self.nb {
                let value = sign_x * sign_y * self.gamma_ao(i, q).h[axis_x][axis_y];
                jxy[(self.oa + i, self.ob + q)] = value;
                jxy[(self.ob + q, self.oa + i)] = value;
            }
        }
    }

    /// Response contribution of this pair to Hessian row `3 atom + axis`,
    /// column `coordinate`: `sum_ab dG_ab/daxis dW_ab + 2 sum dP beta dS/daxis`.
    fn response_term(&self, dpt: &Matrix, dexchange: [[f64; 2]; 2], axis: usize) -> f64 {
        let dpa = channel_populations(dpt, self.oa, self.na);
        let dpb = channel_populations(dpt, self.ob, self.nb);
        let mut value = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                let dweight = -self.core_b[b] * dpa[a] - self.core_a[a] * dpb[b]
                    + dpa[a] * self.population_b[b]
                    + self.population_a[a] * dpb[b]
                    - dexchange[a][b];
                value += self.gamma[a][b].g[axis] * dweight;
            }
        }
        for i in 0..self.na {
            for q in 0..self.nb {
                let k = i * self.nb + q;
                value +=
                    2.0 * dpt[(self.oa + i, self.ob + q)] * self.beta[k] * self.overlap[k].g[axis];
            }
        }
        value
    }

    /// Second-order known (non-response) Fock derivative of this pair, added
    /// into `out`. `dpt_*` are total response densities; `spin`, `dspin_*`
    /// and `exchange_scale` play the roles they play in [`Self::add_skeleton`].
    #[allow(clippy::too_many_arguments)]
    fn add_known_fock_second(
        &self,
        coordinate_x: usize,
        coordinate_y: usize,
        dpt_x: &Matrix,
        dpt_y: &Matrix,
        spin: &Matrix,
        dspin_x: &Matrix,
        dspin_y: &Matrix,
        exchange_scale: f64,
        out: &mut Matrix,
    ) {
        let x = pair_coordinate(self, coordinate_x);
        let y = pair_coordinate(self, coordinate_y);
        let dg = |g: &Dual2, c: Option<(usize, f64)>| {
            c.map(|(axis, sign)| sign * g.g[axis]).unwrap_or(0.0)
        };
        let dgxy = |g: &Dual2| match (x, y) {
            (Some((ax, sx)), Some((ay, sy))) => sx * sy * g.h[ax][ay],
            _ => 0.0,
        };
        let dpa_x = channel_populations(dpt_x, self.oa, self.na);
        let dpb_x = channel_populations(dpt_x, self.ob, self.nb);
        let dpa_y = channel_populations(dpt_y, self.oa, self.na);
        let dpb_y = channel_populations(dpt_y, self.ob, self.nb);
        for i in 0..self.na {
            let a = zindo_channel(i);
            let mut v = 0.0;
            for b in 0..2 {
                let g = &self.gamma[a][b];
                v += (self.population_b[b] - self.core_b[b]) * dgxy(g)
                    + dpb_y[b] * dg(g, x)
                    + dpb_x[b] * dg(g, y);
            }
            out[(self.oa + i, self.oa + i)] += v;
        }
        for q in 0..self.nb {
            let b = zindo_channel(q);
            let mut v = 0.0;
            for a in 0..2 {
                let g = &self.gamma[a][b];
                v += (self.population_a[a] - self.core_a[a]) * dgxy(g)
                    + dpa_y[a] * dg(g, x)
                    + dpa_x[a] * dg(g, y);
            }
            out[(self.ob + q, self.ob + q)] += v;
        }
        for i in 0..self.na {
            for q in 0..self.nb {
                let (mu, nu) = (self.oa + i, self.ob + q);
                let k = i * self.nb + q;
                let g = self.gamma_ao(i, q);
                let value = self.beta[k] * dgxy(&self.overlap[k])
                    - exchange_scale
                        * (spin[(mu, nu)] * dgxy(g)
                            + dspin_y[(mu, nu)] * dg(g, x)
                            + dspin_x[(mu, nu)] * dg(g, y));
                out[(mu, nu)] += value;
                out[(nu, mu)] += value;
            }
        }
    }
}

struct ZindoResponseData {
    basis: ZBasis,
    pairs: Vec<ZindoPairDerivatives>,
    responses: Vec<RhfResponse>,
}

struct ZindoUhfResponseData {
    basis: ZBasis,
    pairs: Vec<ZindoPairDerivatives>,
    responses: Vec<UhfResponse>,
    density_alpha: Matrix,
    density_beta: Matrix,
}

fn zindo_uhf_response_data(
    mol: &Molecule,
    params: &ZindoParameters,
    ground: &ZindoResult,
) -> Result<ZindoUhfResponseData> {
    if !ground.unrestricted {
        return Err(XndoError::InvalidInput(
            "UCIS response requires a ZINDO/S UHF reference".into(),
        ));
    }
    let basis = ZBasis::build(mol, params)?;
    let (j0, k0, _) = build_jk(mol, params, &basis)?;
    let spin = ground
        .spin_density
        .as_ref()
        .expect("UHF spin density must be present");
    let (density_alpha, density_beta) = spin_densities(&ground.density, spin);
    let ncoord = 3 * mol.atoms.len();
    let nao = basis.nao();
    let zero = Matrix::zeros(nao, nao);
    let mut skeleton_alpha = (0..ncoord)
        .map(|_| Matrix::zeros(nao, nao))
        .collect::<Vec<_>>();
    let mut skeleton_beta = (0..ncoord)
        .map(|_| Matrix::zeros(nao, nao))
        .collect::<Vec<_>>();
    let mut pairs = Vec::new();
    for ia in 0..mol.atoms.len() {
        for ib in (ia + 1)..mol.atoms.len() {
            let (oa, na) = (basis.atom_offset[ia], basis.atom_norb[ia]);
            let (ob, nb) = (basis.atom_offset[ib], basis.atom_norb[ib]);
            let pair = ZindoPairDerivatives::new(
                mol,
                params,
                &basis,
                (ia, ib),
                &ground.density,
                exchange_channels_uhf(&density_alpha, &density_beta, oa, na, ob, nb),
            )?;
            pair.add_skeleton(&density_alpha, 1.0, &mut skeleton_alpha);
            pair.add_skeleton(&density_beta, 1.0, &mut skeleton_beta);
            pairs.push(pair);
        }
    }
    let coefficients_beta = ground
        .mo_coeff_beta
        .as_ref()
        .expect("UHF beta coefficients");
    let energies_beta = ground
        .mo_energies_beta_ev
        .as_ref()
        .expect("UHF beta energies");
    let responses = solve_uhf_responses(
        &ground.mo_coeff,
        coefficients_beta,
        &ground.mo_energies_ev,
        energies_beta,
        ground.n_alpha,
        ground.n_beta,
        &skeleton_alpha,
        &skeleton_beta,
        |dpa, dpb| Ok(build_fock_uhf(&zero, dpa, dpb, &j0, &k0, &basis)),
    )?;
    Ok(ZindoUhfResponseData {
        basis,
        pairs,
        responses,
        density_alpha,
        density_beta,
    })
}

fn zindo_response_data(
    mol: &Molecule,
    params: &ZindoParameters,
    ground: &ZindoResult,
) -> Result<ZindoResponseData> {
    let basis = ZBasis::build(mol, params)?;
    let (j0, k0, _) = build_jk(mol, params, &basis)?;
    let ncoord = 3 * mol.atoms.len();
    let nao = basis.nao();
    let zero = Matrix::zeros(nao, nao);
    let mut skeleton = (0..ncoord)
        .map(|_| Matrix::zeros(nao, nao))
        .collect::<Vec<_>>();
    let mut pairs = Vec::new();
    for ia in 0..mol.atoms.len() {
        for ib in (ia + 1)..mol.atoms.len() {
            let (oa, na) = (basis.atom_offset[ia], basis.atom_norb[ia]);
            let (ob, nb) = (basis.atom_offset[ib], basis.atom_norb[ib]);
            let pair = ZindoPairDerivatives::new(
                mol,
                params,
                &basis,
                (ia, ib),
                &ground.density,
                exchange_channels_rhf(&ground.density, oa, na, ob, nb),
            )?;
            pair.add_skeleton(&ground.density, 0.5, &mut skeleton);
            pairs.push(pair);
        }
    }
    let responses = solve_rhf_responses(
        &ground.mo_coeff,
        &ground.mo_energies_ev,
        ground.n_occ,
        &skeleton,
        |dp| Ok(build_fock_closed(&zero, dp, &j0, &k0, &basis)),
    )?;
    Ok(ZindoResponseData {
        basis,
        pairs,
        responses,
    })
}

fn pair_coordinate(pair: &ZindoPairDerivatives, coordinate: usize) -> Option<(usize, f64)> {
    let atom = coordinate / 3;
    let axis = coordinate % 3;
    if atom == pair.ia {
        Some((axis, -1.0))
    } else if atom == pair.ib {
        Some((axis, 1.0))
    } else {
        None
    }
}

fn zindo_jk_derivative(data: &ZindoResponseData, coordinate: usize) -> (Matrix, Matrix) {
    pairs_jk_derivative(&data.pairs, data.basis.nao(), coordinate)
}

/// `dJ/dx` from every pair; `dK/dx` is zero because the exchange integral
/// `(mu nu|mu nu)` is one-centre only, and one-centre integrals do not depend
/// on geometry.
fn pairs_jk_derivative(
    pairs: &[ZindoPairDerivatives],
    nao: usize,
    coordinate: usize,
) -> (Matrix, Matrix) {
    let mut jx = Matrix::zeros(nao, nao);
    for pair in pairs {
        pair.add_jk_derivative(coordinate, &mut jx);
    }
    (jx, Matrix::zeros(nao, nao))
}

/// `d2J/dx dy` from every pair; `d2K` is zero (see [`pairs_jk_derivative`]).
fn pairs_jk_second_derivative(
    pairs: &[ZindoPairDerivatives],
    nao: usize,
    coordinate_x: usize,
    coordinate_y: usize,
) -> (Matrix, Matrix) {
    let mut jxy = Matrix::zeros(nao, nao);
    for pair in pairs {
        pair.add_jk_second_derivative(coordinate_x, coordinate_y, &mut jxy);
    }
    (jxy, Matrix::zeros(nao, nao))
}

fn zindo_jk_second_derivative(
    data: &ZindoResponseData,
    coordinate_x: usize,
    coordinate_y: usize,
) -> (Matrix, Matrix) {
    pairs_jk_second_derivative(&data.pairs, data.basis.nao(), coordinate_x, coordinate_y)
}

fn zindo_known_fock_second(
    ground: &ZindoResult,
    data: &ZindoResponseData,
    coordinate_x: usize,
    coordinate_y: usize,
) -> Result<Matrix> {
    let basis = &data.basis;
    let dpx = &data.responses[coordinate_x].density;
    let dpy = &data.responses[coordinate_y].density;
    let mut fxy = Matrix::zeros(basis.nao(), basis.nao());
    for pair in &data.pairs {
        pair.add_known_fock_second(
            coordinate_x,
            coordinate_y,
            dpx,
            dpy,
            &ground.density,
            dpx,
            dpy,
            0.5,
            &mut fxy,
        );
    }
    Ok(fxy)
}

fn zindo_known_fock_second_uhf(
    data: &ZindoUhfResponseData,
    coordinate_x: usize,
    coordinate_y: usize,
) -> Result<(Matrix, Matrix)> {
    let basis = &data.basis;
    let response_x = &data.responses[coordinate_x];
    let response_y = &data.responses[coordinate_y];
    let dpt_x = add_matrix(&response_x.density_alpha, &response_x.density_beta);
    let dpt_y = add_matrix(&response_y.density_alpha, &response_y.density_beta);
    let mut alpha = Matrix::zeros(basis.nao(), basis.nao());
    let mut beta_spin = Matrix::zeros(basis.nao(), basis.nao());
    for pair in &data.pairs {
        pair.add_known_fock_second(
            coordinate_x,
            coordinate_y,
            &dpt_x,
            &dpt_y,
            &data.density_alpha,
            &response_x.density_alpha,
            &response_y.density_alpha,
            1.0,
            &mut alpha,
        );
        pair.add_known_fock_second(
            coordinate_x,
            coordinate_y,
            &dpt_x,
            &dpt_y,
            &data.density_beta,
            &response_x.density_beta,
            &response_y.density_beta,
            1.0,
            &mut beta_spin,
        );
    }
    Ok((alpha, beta_spin))
}

fn analytic_ground_hessian_uhf(
    mol: &Molecule,
    params: &ZindoParameters,
    ground: ZindoResult,
) -> Result<(ZindoResult, Vec<Vec3>, Matrix)> {
    let data = zindo_uhf_response_data(mol, params, &ground)?;
    let (pa, pb) = (&data.density_alpha, &data.density_beta);
    let ncoord = 3 * mol.atoms.len();
    let mut gradient = vec![Vec3::zero(); mol.atoms.len()];
    let mut hessian = Matrix::zeros(ncoord, ncoord);
    for pair in &data.pairs {
        let fixed = pair.fixed_energy(&ground.density);
        let pair_gradient = Vec3::new(fixed.g[0], fixed.g[1], fixed.g[2]);
        gradient[pair.ia] -= pair_gradient;
        gradient[pair.ib] += pair_gradient;
        add_pair_fixed_hessian(&mut hessian, pair, &fixed);
        for (coordinate, response) in data.responses.iter().enumerate() {
            let dpt = add_matrix(&response.density_alpha, &response.density_beta);
            let mut dexchange = [[0.0; 2]; 2];
            for i in 0..pair.na {
                for q in 0..pair.nb {
                    let (mu, nu) = (pair.oa + i, pair.ob + q);
                    dexchange[zindo_channel(i)][zindo_channel(q)] += 2.0
                        * (pa[(mu, nu)] * response.density_alpha[(mu, nu)]
                            + pb[(mu, nu)] * response.density_beta[(mu, nu)]);
                }
            }
            for axis in 0..3 {
                let value = pair.response_term(&dpt, dexchange, axis);
                hessian[(3 * pair.ia + axis, coordinate)] -= value;
                hessian[(3 * pair.ib + axis, coordinate)] += value;
            }
        }
    }
    symmetrize(&mut hessian);
    Ok((ground, gradient, hessian))
}

/// Add the fixed-density second derivative of one pair energy to `hessian`.
fn add_pair_fixed_hessian(hessian: &mut Matrix, pair: &ZindoPairDerivatives, fixed: &Dual2) {
    for row_axis in 0..3 {
        for column_axis in 0..3 {
            for &(row_atom, row_sign) in &[(pair.ia, -1.0), (pair.ib, 1.0)] {
                for &(column_atom, column_sign) in &[(pair.ia, -1.0), (pair.ib, 1.0)] {
                    hessian[(3 * row_atom + row_axis, 3 * column_atom + column_axis)] +=
                        row_sign * column_sign * fixed.h[row_axis][column_axis];
                }
            }
        }
    }
}

fn symmetrize(hessian: &mut Matrix) {
    for row in 0..hessian.rows {
        for column in 0..row {
            let value = 0.5 * (hessian[(row, column)] + hessian[(column, row)]);
            hessian[(row, column)] = value;
            hessian[(column, row)] = value;
        }
    }
}

/// Fully analytic Cartesian ZINDO/S RHF/UHF ground-state Hessian in eV/Bohr^2.
pub fn analytic_ground_hessian(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<(ZindoResult, Vec<Vec3>, Matrix)> {
    let ground = run_zindo_s(mol, params, options)?;
    if ground.unrestricted {
        return analytic_ground_hessian_uhf(mol, params, ground);
    }
    let response_data = zindo_response_data(mol, params, &ground)?;
    let ncoord = 3 * mol.atoms.len();
    let mut gradient = vec![Vec3::zero(); mol.atoms.len()];
    let mut hessian = Matrix::zeros(ncoord, ncoord);
    for pair in &response_data.pairs {
        let fixed = pair.fixed_energy(&ground.density);
        let gpair = Vec3::new(fixed.g[0], fixed.g[1], fixed.g[2]);
        gradient[pair.ia] -= gpair;
        gradient[pair.ib] += gpair;
        add_pair_fixed_hessian(&mut hessian, pair, &fixed);
        for (coord, response) in response_data.responses.iter().enumerate() {
            let dpt = &response.density;
            let mut dexchange = [[0.0; 2]; 2];
            for i in 0..pair.na {
                for q in 0..pair.nb {
                    let (mu, nu) = (pair.oa + i, pair.ob + q);
                    dexchange[zindo_channel(i)][zindo_channel(q)] +=
                        ground.density[(mu, nu)] * dpt[(mu, nu)];
                }
            }
            for axis in 0..3 {
                let value = pair.response_term(dpt, dexchange, axis);
                hessian[(3 * pair.ia + axis, coord)] -= value;
                hessian[(3 * pair.ib + axis, coord)] += value;
            }
        }
    }
    symmetrize(&mut hessian);
    Ok((ground, gradient, hessian))
}

fn add_matrix(a: &Matrix, b: &Matrix) -> Matrix {
    debug_assert_eq!(a.rows, b.rows);
    debug_assert_eq!(a.cols, b.cols);
    let mut out = Matrix::zeros(a.rows, a.cols);
    for i in 0..out.as_slice().len() {
        out.as_mut_slice()[i] = a.as_slice()[i] + b.as_slice()[i];
    }
    out
}

/// NDO AO integral transformed to four MOs.  Only `(|)` and `(|)`
/// survive; J and K contain those two classes respectively.
fn mo_eri(c: &Matrix, j: &Matrix, k: &Matrix, p: usize, q: usize, r: usize, s: usize) -> f64 {
    let n = c.rows;
    let mut v = 0.0;
    for mu in 0..n {
        let pq = c[(mu, p)] * c[(mu, q)];
        if pq == 0.0 {
            continue;
        }
        for nu in 0..n {
            v += pq * c[(nu, r)] * c[(nu, s)] * j[(mu, nu)];
        }
    }
    // The exchange-like surviving integrals have  != .  Grouping the four
    // symmetry-related ordered products in these two symmetric coefficients is
    // both cheaper and less error-prone than enumerating the AO quartet.
    for mu in 0..n {
        for nu in (mu + 1)..n {
            let a = c[(mu, p)] * c[(nu, q)] + c[(nu, p)] * c[(mu, q)];
            let b = c[(mu, r)] * c[(nu, s)] + c[(nu, r)] * c[(mu, s)];
            v += k[(mu, nu)] * a * b;
        }
    }
    v
}

fn mo_eri_mixed(coefficients: [&Matrix; 4], j: &Matrix, k: &Matrix, orbitals: [usize; 4]) -> f64 {
    let n = coefficients[0].rows;
    let [p, q, r, s] = orbitals;
    let mut result = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            result += coefficients[0][(mu, p)]
                * coefficients[1][(mu, q)]
                * coefficients[2][(nu, r)]
                * coefficients[3][(nu, s)]
                * j[(mu, nu)];
        }
    }
    for mu in 0..n {
        for nu in (mu + 1)..n {
            for ao in [
                [mu, nu, mu, nu],
                [mu, nu, nu, mu],
                [nu, mu, mu, nu],
                [nu, mu, nu, mu],
            ] {
                result += coefficients[0][(ao[0], p)]
                    * coefficients[1][(ao[1], q)]
                    * coefficients[2][(ao[2], r)]
                    * coefficients[3][(ao[3], s)]
                    * k[(mu, nu)];
            }
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn mo_eri_mixed_derivative(
    coefficients: [&Matrix; 4],
    derivatives: [&Matrix; 4],
    j: &Matrix,
    jx: &Matrix,
    k: &Matrix,
    kx: &Matrix,
    orbitals: [usize; 4],
) -> f64 {
    let n = coefficients[0].rows;
    let mut result = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            let ao = [mu, mu, nu, nu];
            let values: [f64; 4] =
                std::array::from_fn(|index| coefficients[index][(ao[index], orbitals[index])]);
            let xs: [f64; 4] =
                std::array::from_fn(|index| derivatives[index][(ao[index], orbitals[index])]);
            let zeros = [0.0; 4];
            let (value, x, _, _) = product_derivatives(&values, &xs, &zeros, &zeros);
            result += x * j[(mu, nu)] + value * jx[(mu, nu)];
        }
    }
    for mu in 0..n {
        for nu in (mu + 1)..n {
            for ao in [
                [mu, nu, mu, nu],
                [mu, nu, nu, mu],
                [nu, mu, mu, nu],
                [nu, mu, nu, mu],
            ] {
                let values: [f64; 4] =
                    std::array::from_fn(|index| coefficients[index][(ao[index], orbitals[index])]);
                let xs: [f64; 4] =
                    std::array::from_fn(|index| derivatives[index][(ao[index], orbitals[index])]);
                let zeros = [0.0; 4];
                let (value, x, _, _) = product_derivatives(&values, &xs, &zeros, &zeros);
                result += x * k[(mu, nu)] + value * kx[(mu, nu)];
            }
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn mo_eri_mixed_second_derivative(
    coefficients: [&Matrix; 4],
    derivatives_x: [&Matrix; 4],
    derivatives_y: [&Matrix; 4],
    derivatives_xy: [&Matrix; 4],
    j: &Matrix,
    jx: &Matrix,
    jy: &Matrix,
    jxy: &Matrix,
    k: &Matrix,
    kx: &Matrix,
    ky: &Matrix,
    kxy: &Matrix,
    orbitals: [usize; 4],
) -> f64 {
    let n = coefficients[0].rows;
    let contribution = |ao: [usize; 4], integral: f64, ix: f64, iy: f64, ixy: f64| {
        let values: [f64; 4] =
            std::array::from_fn(|index| coefficients[index][(ao[index], orbitals[index])]);
        let xs: [f64; 4] =
            std::array::from_fn(|index| derivatives_x[index][(ao[index], orbitals[index])]);
        let ys: [f64; 4] =
            std::array::from_fn(|index| derivatives_y[index][(ao[index], orbitals[index])]);
        let xys: [f64; 4] =
            std::array::from_fn(|index| derivatives_xy[index][(ao[index], orbitals[index])]);
        let (value, x, y, xy) = product_derivatives(&values, &xs, &ys, &xys);
        xy * integral + x * iy + y * ix + value * ixy
    };
    let mut result = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            result += contribution(
                [mu, mu, nu, nu],
                j[(mu, nu)],
                jx[(mu, nu)],
                jy[(mu, nu)],
                jxy[(mu, nu)],
            );
        }
    }
    for mu in 0..n {
        for nu in (mu + 1)..n {
            for ao in [
                [mu, nu, mu, nu],
                [mu, nu, nu, mu],
                [nu, mu, mu, nu],
                [nu, mu, nu, mu],
            ] {
                result += contribution(ao, k[(mu, nu)], kx[(mu, nu)], ky[(mu, nu)], kxy[(mu, nu)]);
            }
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn mo_eri_derivative(
    c: &Matrix,
    cx: &Matrix,
    j: &Matrix,
    jx: &Matrix,
    k: &Matrix,
    kx: &Matrix,
    p: usize,
    q: usize,
    r: usize,
    s: usize,
) -> f64 {
    let n = c.rows;
    let mut value = 0.0;
    for mu in 0..n {
        let pq = c[(mu, p)] * c[(mu, q)];
        let pqx = cx[(mu, p)] * c[(mu, q)] + c[(mu, p)] * cx[(mu, q)];
        for nu in 0..n {
            let rs = c[(nu, r)] * c[(nu, s)];
            let rsx = cx[(nu, r)] * c[(nu, s)] + c[(nu, r)] * cx[(nu, s)];
            value += pqx * rs * j[(mu, nu)] + pq * rsx * j[(mu, nu)] + pq * rs * jx[(mu, nu)];
        }
    }
    for mu in 0..n {
        for nu in (mu + 1)..n {
            let a = c[(mu, p)] * c[(nu, q)] + c[(nu, p)] * c[(mu, q)];
            let ax = cx[(mu, p)] * c[(nu, q)]
                + c[(mu, p)] * cx[(nu, q)]
                + cx[(nu, p)] * c[(mu, q)]
                + c[(nu, p)] * cx[(mu, q)];
            let b = c[(mu, r)] * c[(nu, s)] + c[(nu, r)] * c[(mu, s)];
            let bx = cx[(mu, r)] * c[(nu, s)]
                + c[(mu, r)] * cx[(nu, s)]
                + cx[(nu, r)] * c[(mu, s)]
                + c[(nu, r)] * cx[(mu, s)];
            value += kx[(mu, nu)] * a * b + k[(mu, nu)] * (ax * b + a * bx);
        }
    }
    value
}

fn product_derivatives(value: &[f64], dx: &[f64], dy: &[f64], dxy: &[f64]) -> (f64, f64, f64, f64) {
    let n = value.len();
    let product_except = |skip_a: usize, skip_b: usize| {
        let mut product = 1.0;
        for (idx, &item) in value.iter().enumerate() {
            if idx != skip_a && idx != skip_b {
                product *= item;
            }
        }
        product
    };
    let product = value.iter().product::<f64>();
    let mut x = 0.0;
    let mut y = 0.0;
    let mut xy = 0.0;
    for i in 0..n {
        let rest = product_except(i, i);
        x += dx[i] * rest;
        y += dy[i] * rest;
        xy += dxy[i] * rest;
        for j in 0..n {
            if i != j {
                xy += dx[i] * dy[j] * product_except(i, j);
            }
        }
    }
    (product, x, y, xy)
}

#[allow(clippy::too_many_arguments)]
fn mo_eri_second_derivative(
    c: &Matrix,
    cx: &Matrix,
    cy: &Matrix,
    cxy: &Matrix,
    j: &Matrix,
    jx: &Matrix,
    jy: &Matrix,
    jxy: &Matrix,
    k: &Matrix,
    kx: &Matrix,
    ky: &Matrix,
    kxy: &Matrix,
    p: usize,
    q: usize,
    r: usize,
    s: usize,
) -> f64 {
    let n = c.rows;
    let mut result = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            let indices = [(mu, p), (mu, q), (nu, r), (nu, s)];
            let values = indices.map(|idx| c[idx]);
            let xs = indices.map(|idx| cx[idx]);
            let ys = indices.map(|idx| cy[idx]);
            let xys = indices.map(|idx| cxy[idx]);
            let (v, vx, vy, vxy) = product_derivatives(&values, &xs, &ys, &xys);
            result += vxy * j[(mu, nu)] + vx * jy[(mu, nu)] + vy * jx[(mu, nu)] + v * jxy[(mu, nu)];
        }
    }
    for mu in 0..n {
        for nu in (mu + 1)..n {
            let pair = |left: usize, right: usize| {
                let indices = [(mu, left), (nu, right)];
                let values = indices.map(|idx| c[idx]);
                let xs = indices.map(|idx| cx[idx]);
                let ys = indices.map(|idx| cy[idx]);
                let xys = indices.map(|idx| cxy[idx]);
                product_derivatives(&values, &xs, &ys, &xys)
            };
            let a1 = pair(p, q);
            let a2 = {
                let indices = [(nu, p), (mu, q)];
                product_derivatives(
                    &indices.map(|idx| c[idx]),
                    &indices.map(|idx| cx[idx]),
                    &indices.map(|idx| cy[idx]),
                    &indices.map(|idx| cxy[idx]),
                )
            };
            let b1 = pair(r, s);
            let b2 = {
                let indices = [(nu, r), (mu, s)];
                product_derivatives(
                    &indices.map(|idx| c[idx]),
                    &indices.map(|idx| cx[idx]),
                    &indices.map(|idx| cy[idx]),
                    &indices.map(|idx| cxy[idx]),
                )
            };
            let a = (a1.0 + a2.0, a1.1 + a2.1, a1.2 + a2.2, a1.3 + a2.3);
            let b = (b1.0 + b2.0, b1.1 + b2.1, b1.2 + b2.2, b1.3 + b2.3);
            let ab = a.0 * b.0;
            let abx = a.1 * b.0 + a.0 * b.1;
            let aby = a.2 * b.0 + a.0 * b.2;
            let abxy = a.3 * b.0 + a.1 * b.2 + a.2 * b.1 + a.0 * b.3;
            result +=
                kxy[(mu, nu)] * ab + kx[(mu, nu)] * aby + ky[(mu, nu)] * abx + k[(mu, nu)] * abxy;
        }
    }
    result
}

fn ao_position_matrices(
    mol: &Molecule,
    params: &ZindoParameters,
    basis: &ZBasis,
) -> Result<[Matrix; 3]> {
    let n = basis.nao();
    let mut r = [
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
        Matrix::zeros(n, n),
    ];
    for mu in 0..n {
        let a = basis.aos[mu];
        let pos = mol.atoms[a.atom].position;
        r[0][(mu, mu)] = pos.x;
        r[1][(mu, mu)] = pos.y;
        r[2][(mu, mu)] = pos.z;
    }
    for ia in 0..mol.atoms.len() {
        let e = params.element(mol.atoms[ia].z)?;
        if e.n_orb < 4 || e.zeta_sp <= 0.0 {
            continue;
        }
        // OpenMOPAC `dipole`: <ns|r|np> = (2n+1)/(2 zeta sqrt(3)) in Bohr.
        let rsp = (2.0 * e.n_s as f64 + 1.0) / (2.0 * e.zeta_sp * 3.0_f64.sqrt());
        let o = basis.atom_offset[ia];
        for axis in 0..3 {
            let pidx = o + 1 + axis;
            r[axis][(o, pidx)] = rsp;
            r[axis][(pidx, o)] = rsp;
        }
        if e.has_d() {
            // OpenMOPAC `dipol`: one-centre p-d polarisation terms.
            let pd = pd_radial(e);
            for (dir, rm) in r.iter_mut().enumerate() {
                for p in 0..3 {
                    for d in 0..5 {
                        let v = pd * pd_angular(p, d, dir);
                        if v != 0.0 {
                            rm[(o + 1 + p, o + 4 + d)] = v;
                            rm[(o + 4 + d, o + 1 + p)] = v;
                        }
                    }
                }
            }
        }
    }
    Ok(r)
}

fn mo_position(c: &Matrix, r: &Matrix, i: usize, a: usize) -> f64 {
    let n = c.rows;
    let mut v = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            v += c[(mu, i)] * r[(mu, nu)] * c[(nu, a)];
        }
    }
    v
}

fn mo_to_ao_density(c: &Matrix, p_mo: &Matrix) -> Matrix {
    // AO density = C P_MO C^T. An explicit contraction keeps this helper
    // independent of storage/layout choices in the linalg wrapper.
    let nao = c.rows;
    let nmo = c.cols;
    let mut p_ao = Matrix::zeros(nao, nao);
    for mu in 0..nao {
        for nu in 0..nao {
            let mut v = 0.0;
            for i in 0..nmo {
                let cmi = c[(mu, i)];
                if cmi == 0.0 {
                    continue;
                }
                for j in 0..nmo {
                    v += cmi * p_mo[(i, j)] * c[(nu, j)];
                }
            }
            p_ao[(mu, nu)] = v;
        }
    }
    p_ao
}

fn permanent_dipole_au(
    mol: &Molecule,
    params: &ZindoParameters,
    basis: &ZBasis,
    density: &Matrix,
    r_ao: &[Matrix; 3],
) -> Result<[f64; 3]> {
    let mut mu = [0.0; 3];
    for (ia, atom) in mol.atoms.iter().enumerate() {
        let zc = params.element(atom.z)?.core_charge;
        let r = mol.atoms[ia].position;
        mu[0] += zc * r.x;
        mu[1] += zc * r.y;
        mu[2] += zc * r.z;
    }
    let n = basis.nao();
    for axis in 0..3 {
        let mut electronic = 0.0;
        for mu_idx in 0..n {
            for nu_idx in 0..n {
                electronic += density[(mu_idx, nu_idx)] * r_ao[axis][(nu_idx, mu_idx)];
            }
        }
        mu[axis] -= electronic;
    }
    // About the centre of mass, so an ion's dipole does not depend on where the
    // coordinate origin is (net charge = cores minus the density's trace).
    let mut net = 0.0;
    for atom in &mol.atoms {
        net += params.element(atom.z)?.core_charge;
    }
    for i in 0..n {
        net -= density[(i, i)];
    }
    let c = crate::system::dipole_about_center_of_mass(mol, net, Vec3::new(mu[0], mu[1], mu[2]));
    Ok([c.x, c.y, c.z])
}

/// `n_states = 0` asks for nothing; refuse it rather than return an empty list
/// that looks like a molecule with no excited states.
fn ensure_states_requested(options: &ZindoOptions) -> Result<()> {
    if options.n_states == 0 {
        return Err(XndoError::InvalidInput(
            "n_states must be at least 1".to_string(),
        ));
    }
    // An active space with no occupied or no virtual orbitals has no single
    // excitation, and an empty list would read as a molecule with no excited
    // states -- the same reason a zero root count is refused.
    for (name, value) in [
        ("active_occupied", options.active_occupied),
        ("active_virtual", options.active_virtual),
    ] {
        if value == Some(0) {
            return Err(XndoError::InvalidInput(format!(
                "{name} must be at least 1 when given"
            )));
        }
    }
    Ok(())
}

/// The spin-adapted RHF-CIS builders take a singlet or triplet sector;
/// `CisSpin::Unrestricted` names the UCIS sector, which has its own functions.
fn ensure_rhf_cis_spin(spin: CisSpin) -> Result<()> {
    if spin == CisSpin::Unrestricted {
        return Err(XndoError::InvalidInput(
            "CisSpin::Unrestricted is the UCIS sector; use zindo_s_ucis, zindo_s_ucis_gradients \
             or zindo_s_ucis_hessians"
                .to_string(),
        ));
    }
    Ok(())
}

/// Spin-adapted RHF-CIS needs a restricted closed-shell reference. Built on a
/// UHF ground state it would use the alpha orbitals alone and return singlets
/// and triplets of a state that is neither.
fn ensure_rhf_cis_reference(ground: &ZindoResult) -> Result<()> {
    if ground.unrestricted {
        return Err(XndoError::InvalidInput(
            "spin-adapted RHF-CIS needs an RHF reference; this one is UHF (reference Uhf or \
             multiplicity > 1), whose excited states come from the UCIS functions"
                .to_string(),
        ));
    }
    Ok(())
}

/// The error for a reference with no single excitation at all: no electrons,
/// or no virtual orbital to promote one into.
fn no_single_excitations() -> XndoError {
    XndoError::InvalidInput(
        "this reference has no single excitation (no occupied or no virtual orbital), \
         so it has no CIS states"
            .to_string(),
    )
}

/// Refuse a CIS/UCIS spectrum whose lowest root is not a positive excitation.
///
/// A CIS eigenvalue at or below zero means the reference determinant is not a
/// minimum of the energy with respect to that excitation: an RHF reference with
/// a triplet instability, or a UHF reference on the wrong solution. Such a root
/// used to be dropped silently, so the "lowest triplet" reported was really the
/// next one up, and the state-property and state-derivative APIs counted roots
/// differently. Every CIS path now stops here instead, naming the root.
fn ensure_positive_excitations(omega: &[f64], what: &str) -> Result<()> {
    // Roots are in ascending order, so the first one decides.
    match omega.first() {
        Some(&e) if e.is_nan() || e < -CIS_ZERO_EV => Err(XndoError::InvalidInput(format!(
            "{what}: the lowest excitation energy is {e:.6} eV; the reference \
             determinant is unstable with respect to this excitation, so no \
             excited states are reported"
        ))),
        _ => Ok(()),
    }
}

/// Width (eV) of the band around zero excitation energy. A root inside it is the
/// other component of a degenerate ground state (the pi_x -> pi_y root of OH),
/// not an excited state, and is skipped by every CIS path alike. A root below it
/// is an instability of the reference and is an error.
pub(crate) const CIS_ZERO_EV: f64 = 1.0e-6;

fn scale3(v: [f64; 3], factor: f64) -> [f64; 3] {
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn atom_diagonal_population(basis: &ZBasis, p: &Matrix) -> Vec<f64> {
    let mut out = vec![0.0; basis.atom_offset.len()];
    for ia in 0..basis.atom_offset.len() {
        let o = basis.atom_offset[ia];
        for q in 0..basis.atom_norb[ia] {
            out[ia] += p[(o + q, o + q)];
        }
    }
    out
}

fn population_centroid_angstrom(mol: &Molecule, population: &[f64]) -> [f64; 3] {
    let total = population.iter().sum::<f64>();
    if total.abs() < 1.0e-14 {
        return [f64::NAN; 3];
    }
    let mut c = [0.0; 3];
    for (atom, &w) in mol.atoms.iter().zip(population.iter()) {
        c[0] += w * atom.position.x * ZINDO_AU2ANG;
        c[1] += w * atom.position.y * ZINDO_AU2ANG;
        c[2] += w * atom.position.z * ZINDO_AU2ANG;
    }
    [c[0] / total, c[1] / total, c[2] / total]
}

fn state_density_and_attachment(
    c: &Matrix,
    singles: &[(usize, usize)],
    x: &Matrix,
    state: usize,
    nocc: usize,
) -> (Matrix, Matrix, Matrix) {
    let nmo = c.cols;
    let mut hole_mo = Matrix::zeros(nmo, nmo);
    let mut particle_mo = Matrix::zeros(nmo, nmo);
    for pidx in 0..singles.len() {
        let (i, a) = singles[pidx];
        let cp = x[(pidx, state)];
        for qidx in 0..singles.len() {
            let (j, b) = singles[qidx];
            let w = cp * x[(qidx, state)];
            if a == b {
                hole_mo[(i, j)] += w;
            }
            if i == j {
                particle_mo[(a, b)] += w;
            }
        }
    }
    let mut state_mo = Matrix::zeros(nmo, nmo);
    for i in 0..nocc {
        state_mo[(i, i)] = 2.0;
    }
    for i in 0..nmo {
        for j in 0..nmo {
            state_mo[(i, j)] += particle_mo[(i, j)] - hole_mo[(i, j)];
        }
    }
    (
        mo_to_ao_density(c, &state_mo),
        mo_to_ao_density(c, &hole_mo),
        mo_to_ao_density(c, &particle_mo),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpinChannel {
    Alpha,
    Beta,
}

#[derive(Clone, Copy, Debug)]
struct UcisSingle {
    spin: SpinChannel,
    occupied: usize,
    virtual_orbital: usize,
}

const STATE_SPECIFIC_ROOT_ISOLATION_EV: f64 = 1.0e-4;

fn ensure_state_specific_roots_are_isolated(
    energies: &[f64],
    requested_states: usize,
    sector: &str,
) -> Result<()> {
    let requested = energies
        .iter()
        .enumerate()
        .filter(|(_, energy)| energy.is_finite() && **energy > CIS_ZERO_EV)
        .take(requested_states)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    for &state in &requested {
        for (other, energy) in energies.iter().enumerate() {
            if state == other || !energy.is_finite() {
                continue;
            }
            let separation = (energies[state] - energy).abs();
            if separation < STATE_SPECIFIC_ROOT_ISOLATION_EV {
                return Err(XndoError::LinearAlgebra(format!(
                    "state-specific {sector} derivative is not unique: roots {} and {} are separated by {separation:.3e} eV; use a state-averaged or diabatic model",
                    state + 1,
                    other + 1,
                )));
            }
        }
    }
    Ok(())
}

/// Orbital energies closer than this (eV) are treated as one degenerate set
/// when an active window is cut.
const WINDOW_DEGENERACY_EV: f64 = 1.0e-4;

/// The CIS active window `occupied_start..nocc` x `nocc..virtual_end` for one
/// spin channel, refused when an edge would split a degenerate set.
///
/// A window that keeps one partner of a degenerate pair and drops the other
/// keeps whichever mixture the diagonalizer happened to return, so the
/// excitation energies and intensities change when the molecule is rotated
/// (4.3 meV on benzene's S1 with `active_occupied = active_virtual = 1`).
fn active_window(
    energies_ev: &[f64],
    nocc: usize,
    nmo: usize,
    options: &ZindoOptions,
) -> Result<(usize, usize)> {
    match window_bounds(
        energies_ev,
        nocc,
        nmo,
        options.active_occupied,
        options.active_virtual,
    ) {
        Ok(bounds) => Ok(bounds),
        Err(WindowSplit::Occupied { given, whole }) => Err(XndoError::InvalidInput(format!(
            "active_occupied = {given} splits a set of degenerate occupied orbitals, which makes \
             the excited states depend on the molecule's orientation; use {whole} to include \
             the whole set"
        ))),
        Err(WindowSplit::Virtual { given, whole }) => Err(XndoError::InvalidInput(format!(
            "active_virtual = {given} splits a set of degenerate virtual orbitals, which makes \
             the excited states depend on the molecule's orientation; use {whole} to include \
             the whole set"
        ))),
    }
}

/// A CIS window edge that splits a degenerate set: the count given and the
/// count that includes the whole set.
#[derive(Debug, PartialEq, Eq)]
enum WindowSplit {
    Occupied { given: usize, whole: usize },
    Virtual { given: usize, whole: usize },
}

/// The index arithmetic of [`active_window`], kept apart from its messages
/// so that it can be proved (see `proofs` below). Saturating: a window count
/// near `usize::MAX` means "everything", and must not wrap around.
fn window_bounds(
    energies_ev: &[f64],
    nocc: usize,
    nmo: usize,
    active_occupied: Option<usize>,
    active_virtual: Option<usize>,
) -> std::result::Result<(usize, usize), WindowSplit> {
    let occupied_start = active_occupied
        .map(|n| nocc.saturating_sub(n.min(nocc)))
        .unwrap_or(0);
    let virtual_end = active_virtual
        .map(|n| nocc.saturating_add(n).min(nmo))
        .unwrap_or(nmo);
    let degenerate = |a: usize, b: usize| {
        b < energies_ev.len() && (energies_ev[a] - energies_ev[b]).abs() < WINDOW_DEGENERACY_EV
    };
    if occupied_start > 0 && occupied_start < nocc && degenerate(occupied_start - 1, occupied_start)
    {
        let mut start = occupied_start;
        while start > 0 && degenerate(start - 1, start) {
            start -= 1;
        }
        return Err(WindowSplit::Occupied {
            given: nocc - occupied_start,
            whole: nocc - start,
        });
    }
    if virtual_end < nmo && virtual_end > nocc && degenerate(virtual_end - 1, virtual_end) {
        let mut end = virtual_end;
        while end < nmo && degenerate(end - 1, end) {
            end += 1;
        }
        return Err(WindowSplit::Virtual {
            given: virtual_end - nocc,
            whole: end - nocc,
        });
    }
    Ok((occupied_start, virtual_end))
}

fn ucis_singles(ground: &ZindoResult, options: &ZindoOptions) -> Result<Vec<UcisSingle>> {
    let nmo_alpha = ground.mo_coeff.cols;
    let nmo_beta = ground
        .mo_coeff_beta
        .as_ref()
        .map(|coefficients| coefficients.cols)
        .unwrap_or(0);
    let mut singles = Vec::new();
    let beta_energies = ground.mo_energies_beta_ev.as_deref().unwrap_or(&[]);
    for (spin, nocc, nmo, energies) in [
        (
            SpinChannel::Alpha,
            ground.n_alpha,
            nmo_alpha,
            &ground.mo_energies_ev[..],
        ),
        (SpinChannel::Beta, ground.n_beta, nmo_beta, beta_energies),
    ] {
        let (occupied_start, virtual_end) = active_window(energies, nocc, nmo, options)?;
        for occupied in occupied_start..nocc {
            for virtual_orbital in nocc..virtual_end {
                singles.push(UcisSingle {
                    spin,
                    occupied,
                    virtual_orbital,
                });
            }
        }
    }
    Ok(singles)
}

fn channel_coefficients(ground: &ZindoResult, spin: SpinChannel) -> &Matrix {
    match spin {
        SpinChannel::Alpha => &ground.mo_coeff,
        SpinChannel::Beta => ground
            .mo_coeff_beta
            .as_ref()
            .expect("UHF beta coefficients"),
    }
}

fn channel_energies(ground: &ZindoResult, spin: SpinChannel) -> &[f64] {
    match spin {
        SpinChannel::Alpha => &ground.mo_energies_ev,
        SpinChannel::Beta => ground
            .mo_energies_beta_ev
            .as_deref()
            .expect("UHF beta energies"),
    }
}

fn response_coefficients(response: &UhfResponse, spin: SpinChannel) -> &Matrix {
    match spin {
        SpinChannel::Alpha => &response.mo_coeff_alpha,
        SpinChannel::Beta => &response.mo_coeff_beta,
    }
}

fn response_energies(response: &UhfResponse, spin: SpinChannel) -> &[f64] {
    match spin {
        SpinChannel::Alpha => &response.mo_energies_alpha,
        SpinChannel::Beta => &response.mo_energies_beta,
    }
}

fn build_ucis_matrix(
    ground: &ZindoResult,
    singles: &[UcisSingle],
    j: &Matrix,
    k: &Matrix,
) -> Matrix {
    let mut matrix = Matrix::zeros(singles.len(), singles.len());
    for pidx in 0..singles.len() {
        let p = singles[pidx];
        let cp = channel_coefficients(ground, p.spin);
        for qidx in 0..=pidx {
            let q = singles[qidx];
            let cq = channel_coefficients(ground, q.spin);
            let direct = mo_eri_mixed(
                [cp, cp, cq, cq],
                j,
                k,
                [p.occupied, p.virtual_orbital, q.occupied, q.virtual_orbital],
            );
            let exchange = if p.spin == q.spin {
                mo_eri_mixed(
                    [cp, cp, cp, cp],
                    j,
                    k,
                    [p.occupied, q.occupied, p.virtual_orbital, q.virtual_orbital],
                )
            } else {
                0.0
            };
            let mut value = direct - exchange;
            if p.spin == q.spin
                && p.occupied == q.occupied
                && p.virtual_orbital == q.virtual_orbital
            {
                let energies = channel_energies(ground, p.spin);
                value += energies[p.virtual_orbital] - energies[p.occupied];
            }
            matrix[(pidx, qidx)] = value;
            matrix[(qidx, pidx)] = value;
        }
    }
    matrix
}

fn build_ucis_matrix_derivative(
    ground: &ZindoResult,
    response: &UhfResponse,
    singles: &[UcisSingle],
    j: &Matrix,
    jx: &Matrix,
    k: &Matrix,
    kx: &Matrix,
) -> Matrix {
    let mut matrix = Matrix::zeros(singles.len(), singles.len());
    for pidx in 0..singles.len() {
        let p = singles[pidx];
        let cp = channel_coefficients(ground, p.spin);
        let cpx = response_coefficients(response, p.spin);
        for qidx in 0..=pidx {
            let q = singles[qidx];
            let cq = channel_coefficients(ground, q.spin);
            let cqx = response_coefficients(response, q.spin);
            let direct = mo_eri_mixed_derivative(
                [cp, cp, cq, cq],
                [cpx, cpx, cqx, cqx],
                j,
                jx,
                k,
                kx,
                [p.occupied, p.virtual_orbital, q.occupied, q.virtual_orbital],
            );
            let exchange = if p.spin == q.spin {
                mo_eri_mixed_derivative(
                    [cp, cp, cp, cp],
                    [cpx, cpx, cpx, cpx],
                    j,
                    jx,
                    k,
                    kx,
                    [p.occupied, q.occupied, p.virtual_orbital, q.virtual_orbital],
                )
            } else {
                0.0
            };
            let mut value = direct - exchange;
            if p.spin == q.spin
                && p.occupied == q.occupied
                && p.virtual_orbital == q.virtual_orbital
            {
                let energies = response_energies(response, p.spin);
                value += energies[p.virtual_orbital] - energies[p.occupied];
            }
            matrix[(pidx, qidx)] = value;
            matrix[(qidx, pidx)] = value;
        }
    }
    matrix
}

fn second_response_coefficients(response: &UhfSecondResponse, spin: SpinChannel) -> &Matrix {
    match spin {
        SpinChannel::Alpha => &response.mo_coeff_alpha,
        SpinChannel::Beta => &response.mo_coeff_beta,
    }
}

fn second_response_energies(response: &UhfSecondResponse, spin: SpinChannel) -> &[f64] {
    match spin {
        SpinChannel::Alpha => &response.mo_energies_alpha,
        SpinChannel::Beta => &response.mo_energies_beta,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ucis_matrix_second_derivative(
    ground: &ZindoResult,
    response_x: &UhfResponse,
    response_y: &UhfResponse,
    response_xy: &UhfSecondResponse,
    singles: &[UcisSingle],
    j: &Matrix,
    jx: &Matrix,
    jy: &Matrix,
    jxy: &Matrix,
    k: &Matrix,
    kx: &Matrix,
    ky: &Matrix,
    kxy: &Matrix,
) -> Matrix {
    let mut matrix = Matrix::zeros(singles.len(), singles.len());
    for pidx in 0..singles.len() {
        let p = singles[pidx];
        let cp = channel_coefficients(ground, p.spin);
        let cpx = response_coefficients(response_x, p.spin);
        let cpy = response_coefficients(response_y, p.spin);
        let cpxy = second_response_coefficients(response_xy, p.spin);
        for qidx in 0..=pidx {
            let q = singles[qidx];
            let cq = channel_coefficients(ground, q.spin);
            let cqx = response_coefficients(response_x, q.spin);
            let cqy = response_coefficients(response_y, q.spin);
            let cqxy = second_response_coefficients(response_xy, q.spin);
            let direct = mo_eri_mixed_second_derivative(
                [cp, cp, cq, cq],
                [cpx, cpx, cqx, cqx],
                [cpy, cpy, cqy, cqy],
                [cpxy, cpxy, cqxy, cqxy],
                j,
                jx,
                jy,
                jxy,
                k,
                kx,
                ky,
                kxy,
                [p.occupied, p.virtual_orbital, q.occupied, q.virtual_orbital],
            );
            let exchange = if p.spin == q.spin {
                mo_eri_mixed_second_derivative(
                    [cp, cp, cp, cp],
                    [cpx, cpx, cpx, cpx],
                    [cpy, cpy, cpy, cpy],
                    [cpxy, cpxy, cpxy, cpxy],
                    j,
                    jx,
                    jy,
                    jxy,
                    k,
                    kx,
                    ky,
                    kxy,
                    [p.occupied, q.occupied, p.virtual_orbital, q.virtual_orbital],
                )
            } else {
                0.0
            };
            let mut value = direct - exchange;
            if p.spin == q.spin
                && p.occupied == q.occupied
                && p.virtual_orbital == q.virtual_orbital
            {
                let energies = second_response_energies(response_xy, p.spin);
                value += energies[p.virtual_orbital] - energies[p.occupied];
            }
            matrix[(pidx, qidx)] = value;
            matrix[(qidx, pidx)] = value;
        }
    }
    matrix
}

fn zindo_uhf_jk_derivative(data: &ZindoUhfResponseData, coordinate: usize) -> (Matrix, Matrix) {
    pairs_jk_derivative(&data.pairs, data.basis.nao(), coordinate)
}

fn zindo_uhf_jk_second_derivative(
    data: &ZindoUhfResponseData,
    coordinate_x: usize,
    coordinate_y: usize,
) -> (Matrix, Matrix) {
    pairs_jk_second_derivative(&data.pairs, data.basis.nao(), coordinate_x, coordinate_y)
}

fn zindo_uhf_ground_gradient(
    mol: &Molecule,
    ground: &ZindoResult,
    data: &ZindoUhfResponseData,
) -> Result<Vec<Vec3>> {
    Ok(pairs_ground_gradient(mol, ground, &data.pairs))
}

/// Ground-state gradient assembled from the pair energies at the converged
/// density (Hellmann-Feynman plus the SCF stationarity).
fn pairs_ground_gradient(
    mol: &Molecule,
    ground: &ZindoResult,
    pairs: &[ZindoPairDerivatives],
) -> Vec<Vec3> {
    let mut gradient = vec![Vec3::zero(); mol.atoms.len()];
    for pair in pairs {
        let fixed = pair.fixed_energy(&ground.density);
        let value = Vec3::new(fixed.g[0], fixed.g[1], fixed.g[2]);
        gradient[pair.ia] -= value;
        gradient[pair.ib] += value;
    }
    gradient
}

/// Spin-orbital CIS gradients on a ZINDO/S UHF reference.
pub fn zindo_s_ucis_gradients(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<ZindoCisGradientResult> {
    ensure_states_requested(options)?;
    let ground = run_zindo_s(mol, params, options)?;
    if !ground.unrestricted {
        return Err(XndoError::InvalidInput(
            "zindo_s_ucis_gradients requires reference=UHF".into(),
        ));
    }
    if mol.atoms.len() == 2 {
        return Err(XndoError::LinearAlgebra(
            "UCIS state gradients are refused for every open-shell diatomic: in a degenerate (Pi, Delta) state they are not unique without a state-averaged or diabatic model, and degeneracy is not detected, so a non-degenerate diatomic such as H2+ is refused too"
                .into(),
        ));
    }
    let data = zindo_uhf_response_data(mol, params, &ground)?;
    // State derivatives are built on canonical orbitals, which need the
    // derivative a degenerate pair coupled by the geometry does not have.
    for response in &data.responses {
        response.orbital_derivatives()?;
    }
    let (j, k, _) = build_jk(mol, params, &data.basis)?;
    let singles = ucis_singles(&ground, options)?;
    let ground_gradient = zindo_uhf_ground_gradient(mol, &ground, &data)?;
    if singles.is_empty() {
        return Err(no_single_excitations());
    }
    let matrix = build_ucis_matrix(&ground, &singles, &j, &k);
    let (omega, vectors) = symmetric_eigen(&matrix)?;
    ensure_positive_excitations(&omega, "ZINDO/S CIS")?;
    ensure_state_specific_roots_are_isolated(&omega, options.n_states, "UCIS")?;
    let ncoord = 3 * mol.atoms.len();
    let mut derivatives = vec![vec![0.0; ncoord]; omega.len()];
    for coordinate in 0..ncoord {
        let (jx, kx) = zindo_uhf_jk_derivative(&data, coordinate);
        let first = build_ucis_matrix_derivative(
            &ground,
            &data.responses[coordinate],
            &singles,
            &j,
            &jx,
            &k,
            &kx,
        );
        for state in 0..omega.len() {
            for p in 0..singles.len() {
                for q in 0..singles.len() {
                    derivatives[state][coordinate] +=
                        vectors[(p, state)] * first[(p, q)] * vectors[(q, state)];
                }
            }
        }
    }
    let mut states = Vec::new();
    for state in 0..omega.len() {
        if !omega[state].is_finite() || omega[state] <= CIS_ZERO_EV {
            continue;
        }
        if states.len() >= options.n_states {
            break;
        }
        let excitation_gradient = (0..mol.atoms.len())
            .map(|atom| {
                Vec3::new(
                    derivatives[state][3 * atom],
                    derivatives[state][3 * atom + 1],
                    derivatives[state][3 * atom + 2],
                )
            })
            .collect::<Vec<_>>();
        let state_gradient = ground_gradient
            .iter()
            .zip(&excitation_gradient)
            .map(|(ground_value, excitation)| *ground_value + *excitation)
            .collect();
        states.push(ExcitedStateGradient {
            root: state + 1,
            spin: CisSpin::Unrestricted,
            excitation_energy_ev: omega[state],
            state_total_energy_ev: ground.total_ev + omega[state],
            excitation_gradient,
            state_gradient,
        });
    }
    Ok(ZindoCisGradientResult {
        ground,
        ground_gradient,
        spin: CisSpin::Unrestricted,
        states,
    })
}

/// Fully analytic state Hessians for spin-orbital CIS on a ZINDO/S UHF
/// reference. Coupled first- and second-order alpha/beta orbital response is
/// evaluated without displaced SCF or CIS calculations.
pub fn zindo_s_ucis_hessians(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<ZindoCisHessianResult> {
    ensure_states_requested(options)?;
    // The ground-state UHF Hessian of a diatomic is well defined, but a
    // state-specific UCIS Hessian is not, for the same reason as the UCIS
    // gradient (`zindo_s_ucis_gradients`).
    if mol.atoms.len() == 2 {
        return Err(XndoError::LinearAlgebra(
            "UCIS state hessians are refused for every open-shell diatomic: in a degenerate (Pi, Delta) state they are not unique without a state-averaged or diabatic model, and degeneracy is not detected, so a non-degenerate diatomic such as H2+ is refused too"
                .into(),
        ));
    }
    let (ground, ground_gradient, ground_hessian) = analytic_ground_hessian(mol, params, options)?;
    if !ground.unrestricted {
        return Err(XndoError::InvalidInput(
            "zindo_s_ucis_hessians requires reference=UHF".into(),
        ));
    }
    let data = zindo_uhf_response_data(mol, params, &ground)?;
    // State derivatives are built on canonical orbitals, which need the
    // derivative a degenerate pair coupled by the geometry does not have.
    for response in &data.responses {
        response.orbital_derivatives()?;
    }
    let basis = &data.basis;
    let (j, k, _) = build_jk(mol, params, basis)?;
    let singles = ucis_singles(&ground, options)?;
    if singles.is_empty() {
        return Err(no_single_excitations());
    }
    let matrix = build_ucis_matrix(&ground, &singles, &j, &k);
    let (omega, vectors) = symmetric_eigen(&matrix)?;
    ensure_positive_excitations(&omega, "ZINDO/S CIS")?;
    ensure_state_specific_roots_are_isolated(&omega, options.n_states, "UCIS")?;
    let ncoord = 3 * mol.atoms.len();
    let jk_first = (0..ncoord)
        .map(|coordinate| zindo_uhf_jk_derivative(&data, coordinate))
        .collect::<Vec<_>>();
    let a_first = (0..ncoord)
        .map(|coordinate| {
            let (jx, kx) = &jk_first[coordinate];
            build_ucis_matrix_derivative(
                &ground,
                &data.responses[coordinate],
                &singles,
                &j,
                jx,
                &k,
                kx,
            )
        })
        .collect::<Vec<_>>();
    let coefficients_beta = ground
        .mo_coeff_beta
        .as_ref()
        .expect("UHF beta coefficients");
    let energies_beta = ground
        .mo_energies_beta_ev
        .as_ref()
        .expect("UHF beta energies");
    let zero = Matrix::zeros(basis.nao(), basis.nao());
    let mut excitation_hessians = (0..omega.len())
        .map(|_| Matrix::zeros(ncoord, ncoord))
        .collect::<Vec<_>>();
    for coordinate_x in 0..ncoord {
        for coordinate_y in 0..=coordinate_x {
            let (known_alpha, known_beta) =
                zindo_known_fock_second_uhf(&data, coordinate_x, coordinate_y)?;
            let second = solve_uhf_second_response(
                &ground.mo_coeff,
                coefficients_beta,
                &ground.mo_energies_ev,
                energies_beta,
                ground.n_alpha,
                ground.n_beta,
                &data.responses[coordinate_x],
                &data.responses[coordinate_y],
                &known_alpha,
                &known_beta,
                |dpa, dpb| Ok(build_fock_uhf(&zero, dpa, dpb, &j, &k, basis)),
            )?;
            let (jxy, kxy) = zindo_uhf_jk_second_derivative(&data, coordinate_x, coordinate_y);
            let (jx, kx) = &jk_first[coordinate_x];
            let (jy, ky) = &jk_first[coordinate_y];
            let a_second = build_ucis_matrix_second_derivative(
                &ground,
                &data.responses[coordinate_x],
                &data.responses[coordinate_y],
                &second,
                &singles,
                &j,
                jx,
                jy,
                &jxy,
                &k,
                kx,
                ky,
                &kxy,
            );
            for state in 0..omega.len() {
                let mut value = 0.0;
                for p in 0..singles.len() {
                    for q in 0..singles.len() {
                        value += vectors[(p, state)] * a_second[(p, q)] * vectors[(q, state)];
                    }
                }
                for other in 0..omega.len() {
                    if other == state {
                        continue;
                    }
                    let gap = omega[state] - omega[other];
                    if gap.abs() < 1.0e-9 {
                        continue;
                    }
                    let mut coupling_x = 0.0;
                    let mut coupling_y = 0.0;
                    for p in 0..singles.len() {
                        for q in 0..singles.len() {
                            coupling_x += vectors[(p, state)]
                                * a_first[coordinate_x][(p, q)]
                                * vectors[(q, other)];
                            coupling_y += vectors[(p, state)]
                                * a_first[coordinate_y][(p, q)]
                                * vectors[(q, other)];
                        }
                    }
                    value += 2.0 * coupling_x * coupling_y / gap;
                }
                excitation_hessians[state][(coordinate_x, coordinate_y)] = value;
                excitation_hessians[state][(coordinate_y, coordinate_x)] = value;
            }
        }
    }
    let mut states = Vec::new();
    for state in 0..omega.len() {
        if !omega[state].is_finite() || omega[state] <= CIS_ZERO_EV {
            continue;
        }
        if states.len() >= options.n_states {
            break;
        }
        let excitation_gradient = (0..mol.atoms.len())
            .map(|atom| {
                let component = |coordinate: usize| {
                    let mut value = 0.0;
                    for p in 0..singles.len() {
                        for q in 0..singles.len() {
                            value += vectors[(p, state)]
                                * a_first[coordinate][(p, q)]
                                * vectors[(q, state)];
                        }
                    }
                    value
                };
                Vec3::new(
                    component(3 * atom),
                    component(3 * atom + 1),
                    component(3 * atom + 2),
                )
            })
            .collect::<Vec<_>>();
        let state_gradient = ground_gradient
            .iter()
            .zip(&excitation_gradient)
            .map(|(ground_value, excitation)| *ground_value + *excitation)
            .collect();
        let mut state_hessian = ground_hessian.clone();
        for index in 0..state_hessian.as_slice().len() {
            state_hessian.as_mut_slice()[index] += excitation_hessians[state].as_slice()[index];
        }
        states.push(ExcitedStateHessian {
            root: state + 1,
            spin: CisSpin::Unrestricted,
            excitation_energy_ev: omega[state],
            state_total_energy_ev: ground.total_ev + omega[state],
            excitation_gradient,
            state_gradient,
            excitation_hessian: excitation_hessians[state].clone(),
            state_hessian,
        });
    }
    Ok(ZindoCisHessianResult {
        ground,
        ground_gradient,
        ground_hessian,
        spin: CisSpin::Unrestricted,
        states,
    })
}

fn ucis_state_density_and_attachment(
    ground: &ZindoResult,
    singles: &[UcisSingle],
    vectors: &Matrix,
    state: usize,
) -> (Matrix, Matrix, Matrix) {
    let nmo_alpha = ground.mo_coeff.cols;
    let nmo_beta = ground
        .mo_coeff_beta
        .as_ref()
        .expect("UHF beta coefficients")
        .cols;
    let mut hole_alpha = Matrix::zeros(nmo_alpha, nmo_alpha);
    let mut particle_alpha = Matrix::zeros(nmo_alpha, nmo_alpha);
    let mut hole_beta = Matrix::zeros(nmo_beta, nmo_beta);
    let mut particle_beta = Matrix::zeros(nmo_beta, nmo_beta);
    for pidx in 0..singles.len() {
        let p = singles[pidx];
        for qidx in 0..singles.len() {
            let q = singles[qidx];
            if p.spin != q.spin {
                continue;
            }
            let weight = vectors[(pidx, state)] * vectors[(qidx, state)];
            let (hole, particle) = match p.spin {
                SpinChannel::Alpha => (&mut hole_alpha, &mut particle_alpha),
                SpinChannel::Beta => (&mut hole_beta, &mut particle_beta),
            };
            if p.virtual_orbital == q.virtual_orbital {
                hole[(p.occupied, q.occupied)] += weight;
            }
            if p.occupied == q.occupied {
                particle[(p.virtual_orbital, q.virtual_orbital)] += weight;
            }
        }
    }
    let cb = ground
        .mo_coeff_beta
        .as_ref()
        .expect("UHF beta coefficients");
    let hole = add_matrix(
        &mo_to_ao_density(&ground.mo_coeff, &hole_alpha),
        &mo_to_ao_density(cb, &hole_beta),
    );
    let particle = add_matrix(
        &mo_to_ao_density(&ground.mo_coeff, &particle_alpha),
        &mo_to_ao_density(cb, &particle_beta),
    );
    let mut state_density = ground.density.clone();
    for index in 0..state_density.as_slice().len() {
        state_density.as_mut_slice()[index] += particle.as_slice()[index] - hole.as_slice()[index];
    }
    (state_density, hole, particle)
}

/// Spin-conserving spin-orbital CIS spectrum on a ZINDO/S UHF reference.
pub fn zindo_s_ucis(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<ZindoSpectrum> {
    ensure_states_requested(options)?;
    let ground = run_zindo_s(mol, params, options)?;
    if !ground.unrestricted {
        return Err(XndoError::InvalidInput(
            "zindo_s_ucis requires reference=UHF".into(),
        ));
    }
    let basis = ZBasis::build(mol, params)?;
    let (j, k, _) = build_jk(mol, params, &basis)?;
    let r_ao = ao_position_matrices(mol, params, &basis)?;
    let ground_dipole_au = permanent_dipole_au(mol, params, &basis, &ground.density, &r_ao)?;
    let ground_dipole_debye = scale3(ground_dipole_au, DEBYE_PER_E_BOHR);
    let singles = ucis_singles(&ground, options)?;
    if singles.is_empty() {
        return Err(no_single_excitations());
    }
    let matrix = build_ucis_matrix(&ground, &singles, &j, &k);
    let (omega, vectors) = symmetric_eigen(&matrix)?;
    ensure_positive_excitations(&omega, "ZINDO/S CIS")?;
    let mut transition_integrals = vec![[0.0; 3]; singles.len()];
    for (index, single) in singles.iter().enumerate() {
        let coefficients = channel_coefficients(&ground, single.spin);
        for axis in 0..3 {
            transition_integrals[index][axis] = mo_position(
                coefficients,
                &r_ao[axis],
                single.occupied,
                single.virtual_orbital,
            );
        }
    }
    let mut states = Vec::new();
    for state in 0..omega.len() {
        let energy = omega[state];
        if !energy.is_finite() || energy <= CIS_ZERO_EV {
            continue;
        }
        if states.len() >= options.n_states {
            break;
        }
        let mut transition = [0.0; 3];
        let mut coefficients = Vec::with_capacity(singles.len());
        for index in 0..singles.len() {
            let coefficient = vectors[(index, state)];
            for axis in 0..3 {
                transition[axis] += coefficient * transition_integrals[index][axis];
            }
            coefficients.push((coefficient.abs(), index, coefficient));
        }
        coefficients.sort_by(|left, right| {
            right
                .0
                .partial_cmp(&left.0)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let dominant = coefficients
            .into_iter()
            .take(5)
            .map(|(_, index, coefficient)| CiContribution {
                occupied: singles[index].occupied + 1,
                virtual_orbital: singles[index].virtual_orbital + 1,
                coefficient,
                channel: Some(match singles[index].spin {
                    SpinChannel::Alpha => "alpha",
                    SpinChannel::Beta => "beta",
                }),
            })
            .collect();
        let dipole_strength = transition.iter().map(|value| value * value).sum::<f64>();
        let oscillator_strength = ((2.0 / 3.0) * (energy / ZINDO_AU2EV) * dipole_strength).max(0.0);
        let (state_density, hole_density, particle_density) =
            ucis_state_density_and_attachment(&ground, &singles, &vectors, state);
        let state_charges = charges(mol, params, &basis, &state_density)?;
        let hole_population = atom_diagonal_population(&basis, &hole_density);
        let electron_population = atom_diagonal_population(&basis, &particle_density);
        let hole_centroid_angstrom = population_centroid_angstrom(mol, &hole_population);
        let electron_centroid_angstrom = population_centroid_angstrom(mol, &electron_population);
        let delta = [
            electron_centroid_angstrom[0] - hole_centroid_angstrom[0],
            electron_centroid_angstrom[1] - hole_centroid_angstrom[1],
            electron_centroid_angstrom[2] - hole_centroid_angstrom[2],
        ];
        let state_dipole_au = permanent_dipole_au(mol, params, &basis, &state_density, &r_ao)?;
        let state_dipole_debye = scale3(state_dipole_au, DEBYE_PER_E_BOHR);
        let difference_dipole_au = [
            state_dipole_au[0] - ground_dipole_au[0],
            state_dipole_au[1] - ground_dipole_au[1],
            state_dipole_au[2] - ground_dipole_au[2],
        ];
        let difference_dipole_debye = scale3(difference_dipole_au, DEBYE_PER_E_BOHR);
        states.push(ExcitedState {
            spin: CisSpin::Unrestricted,
            spin_multiplicity: 0,
            s2_expectation: f64::NAN,
            energy_ev: energy,
            state_total_energy_ev: ground.total_ev + energy,
            state_total_energy_hartree: (ground.total_ev + energy)
                / crate::constants::HARTREE_TO_EV,
            energy_cm1: energy * EV_TO_WAVENUMBER_CM1,
            wavelength_nm: Some(EV_NM / energy),
            oscillator_strength,
            transition_dipole_au: transition,
            transition_dipole_debye: scale3(transition, DEBYE_PER_E_BOHR),
            transition_dipole_magnitude_au: norm3(transition),
            dipole_strength_au2: dipole_strength,
            permanent_dipole_au: state_dipole_au,
            permanent_dipole_debye: state_dipole_debye,
            permanent_dipole_magnitude_debye: norm3(state_dipole_debye),
            difference_dipole_au,
            difference_dipole_debye,
            difference_dipole_magnitude_debye: norm3(difference_dipole_debye),
            charges: state_charges,
            hole_population,
            electron_population,
            hole_centroid_angstrom,
            electron_centroid_angstrom,
            charge_transfer_distance_angstrom: norm3(delta),
            dominant,
        });
    }
    Ok(ZindoSpectrum {
        ground,
        spin: CisSpin::Unrestricted,
        ground_dipole_au,
        ground_dipole_debye,
        states,
    })
}

/// Analytic gradients of spin-adapted ZINDO/S CIS roots.
///
/// The ground-state part is the variational RHF gradient. Excitation-energy
/// derivatives include AO integral derivatives and the full static CPHF
/// orbital response; no displaced-geometry SCF or CIS calculation is used.
pub fn zindo_s_cis_gradients(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
    spin: CisSpin,
) -> Result<ZindoCisGradientResult> {
    ensure_states_requested(options)?;
    ensure_rhf_cis_spin(spin)?;
    let ground = run_zindo_s(mol, params, options)?;
    ensure_rhf_cis_reference(&ground)?;
    let response_data = zindo_response_data(mol, params, &ground)?;
    // State derivatives are built on canonical orbitals, which need the
    // derivative a degenerate pair coupled by the geometry does not have.
    for response in &response_data.responses {
        response.orbital_derivatives()?;
    }
    let basis = &response_data.basis;
    let (j, k, _) = build_jk(mol, params, basis)?;
    let nmo = ground.mo_energies_ev.len();
    let nocc = ground.n_occ;
    let (occ_start, virt_end) = active_window(&ground.mo_energies_ev, nocc, nmo, options)?;
    let singles = (occ_start..nocc)
        .flat_map(|i| (nocc..virt_end).map(move |a| (i, a)))
        .collect::<Vec<_>>();
    if singles.is_empty() {
        return Err(no_single_excitations());
    }
    let ns = singles.len();
    let mut a_matrix = Matrix::zeros(ns, ns);
    for pidx in 0..ns {
        let (i, a) = singles[pidx];
        for qidx in 0..=pidx {
            let (jmo, b) = singles[qidx];
            let direct = mo_eri(&ground.mo_coeff, &j, &k, i, a, jmo, b);
            let exchange = mo_eri(&ground.mo_coeff, &j, &k, i, jmo, a, b);
            let mut value = match spin {
                CisSpin::Singlet => 2.0 * direct - exchange,
                CisSpin::Triplet => -exchange,
                CisSpin::Unrestricted => unreachable!("UCIS uses the spin-orbital builder"),
            };
            if i == jmo && a == b {
                value += ground.mo_energies_ev[a] - ground.mo_energies_ev[i];
            }
            a_matrix[(pidx, qidx)] = value;
            a_matrix[(qidx, pidx)] = value;
        }
    }
    let (omega, x) = symmetric_eigen(&a_matrix)?;
    ensure_positive_excitations(&omega, "ZINDO/S CIS")?;
    ensure_state_specific_roots_are_isolated(&omega, options.n_states, spin.as_str())?;
    let ncoord = 3 * mol.atoms.len();
    let mut omega_derivatives = vec![vec![0.0; ncoord]; omega.len()];
    for (coord, response) in response_data.responses.iter().enumerate() {
        let (jx, kx) = pairs_jk_derivative(&response_data.pairs, basis.nao(), coord);
        let mut ax = Matrix::zeros(ns, ns);
        for pidx in 0..ns {
            let (i, a) = singles[pidx];
            for qidx in 0..=pidx {
                let (jmo, b) = singles[qidx];
                let direct = mo_eri_derivative(
                    &ground.mo_coeff,
                    &response.mo_coeff,
                    &j,
                    &jx,
                    &k,
                    &kx,
                    i,
                    a,
                    jmo,
                    b,
                );
                let exchange = mo_eri_derivative(
                    &ground.mo_coeff,
                    &response.mo_coeff,
                    &j,
                    &jx,
                    &k,
                    &kx,
                    i,
                    jmo,
                    a,
                    b,
                );
                let mut value = match spin {
                    CisSpin::Singlet => 2.0 * direct - exchange,
                    CisSpin::Triplet => -exchange,
                    CisSpin::Unrestricted => unreachable!("UCIS uses the spin-orbital builder"),
                };
                if i == jmo && a == b {
                    value += response.mo_energies[a] - response.mo_energies[i];
                }
                ax[(pidx, qidx)] = value;
                ax[(qidx, pidx)] = value;
            }
        }
        for state in 0..omega.len() {
            let mut derivative = 0.0;
            for p in 0..ns {
                for q in 0..ns {
                    derivative += x[(p, state)] * ax[(p, q)] * x[(q, state)];
                }
            }
            omega_derivatives[state][coord] = derivative;
        }
    }

    let ground_gradient = pairs_ground_gradient(mol, &ground, &response_data.pairs);
    let mut states = Vec::new();
    for state in 0..omega.len() {
        if !omega[state].is_finite() || omega[state] <= CIS_ZERO_EV {
            continue;
        }
        if states.len() >= options.n_states {
            break;
        }
        let excitation_gradient = (0..mol.atoms.len())
            .map(|atom| {
                Vec3::new(
                    omega_derivatives[state][3 * atom],
                    omega_derivatives[state][3 * atom + 1],
                    omega_derivatives[state][3 * atom + 2],
                )
            })
            .collect::<Vec<_>>();
        let state_gradient = ground_gradient
            .iter()
            .zip(&excitation_gradient)
            .map(|(g, xg)| *g + *xg)
            .collect();
        states.push(ExcitedStateGradient {
            root: state + 1,
            spin,
            excitation_energy_ev: omega[state],
            state_total_energy_ev: ground.total_ev + omega[state],
            excitation_gradient,
            state_gradient,
        });
    }
    Ok(ZindoCisGradientResult {
        ground,
        ground_gradient,
        spin,
        states,
    })
}

/// Fully analytic Hessians of spin-adapted ZINDO/S CIS roots.
///
/// Mixed second-order CPHF response and the ordinary symmetric-eigenvalue
/// second-derivative expression are evaluated directly. Finite differences
/// are used only by the regression tests.
pub fn zindo_s_cis_hessians(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
    spin: CisSpin,
) -> Result<ZindoCisHessianResult> {
    ensure_states_requested(options)?;
    ensure_rhf_cis_spin(spin)?;
    let (ground, ground_gradient, ground_hessian) = analytic_ground_hessian(mol, params, options)?;
    ensure_rhf_cis_reference(&ground)?;
    let data = zindo_response_data(mol, params, &ground)?;
    // State derivatives are built on canonical orbitals, which need the
    // derivative a degenerate pair coupled by the geometry does not have.
    for response in &data.responses {
        response.orbital_derivatives()?;
    }
    let basis = &data.basis;
    let (j, k, _) = build_jk(mol, params, basis)?;
    let nmo = ground.mo_energies_ev.len();
    let nocc = ground.n_occ;
    let (occ_start, virt_end) = active_window(&ground.mo_energies_ev, nocc, nmo, options)?;
    let singles = (occ_start..nocc)
        .flat_map(|i| (nocc..virt_end).map(move |a| (i, a)))
        .collect::<Vec<_>>();
    if singles.is_empty() {
        return Err(no_single_excitations());
    }
    let ns = singles.len();
    let ncoord = 3 * mol.atoms.len();
    let mut a_matrix = Matrix::zeros(ns, ns);
    for pidx in 0..ns {
        let (i, a) = singles[pidx];
        for qidx in 0..=pidx {
            let (jmo, b) = singles[qidx];
            let direct = mo_eri(&ground.mo_coeff, &j, &k, i, a, jmo, b);
            let exchange = mo_eri(&ground.mo_coeff, &j, &k, i, jmo, a, b);
            let mut value = match spin {
                CisSpin::Singlet => 2.0 * direct - exchange,
                CisSpin::Triplet => -exchange,
                CisSpin::Unrestricted => unreachable!("UCIS uses the spin-orbital builder"),
            };
            if i == jmo && a == b {
                value += ground.mo_energies_ev[a] - ground.mo_energies_ev[i];
            }
            a_matrix[(pidx, qidx)] = value;
            a_matrix[(qidx, pidx)] = value;
        }
    }
    let (omega, x) = symmetric_eigen(&a_matrix)?;
    ensure_positive_excitations(&omega, "ZINDO/S CIS")?;
    ensure_state_specific_roots_are_isolated(&omega, options.n_states, spin.as_str())?;
    let jk_first = (0..ncoord)
        .map(|coordinate| zindo_jk_derivative(&data, coordinate))
        .collect::<Vec<_>>();
    let mut a_first = Vec::with_capacity(ncoord);
    for coordinate in 0..ncoord {
        let (jx, kx) = &jk_first[coordinate];
        let response = &data.responses[coordinate];
        let mut derivative = Matrix::zeros(ns, ns);
        for pidx in 0..ns {
            let (i, a) = singles[pidx];
            for qidx in 0..=pidx {
                let (jmo, b) = singles[qidx];
                let direct = mo_eri_derivative(
                    &ground.mo_coeff,
                    &response.mo_coeff,
                    &j,
                    jx,
                    &k,
                    kx,
                    i,
                    a,
                    jmo,
                    b,
                );
                let exchange = mo_eri_derivative(
                    &ground.mo_coeff,
                    &response.mo_coeff,
                    &j,
                    jx,
                    &k,
                    kx,
                    i,
                    jmo,
                    a,
                    b,
                );
                let mut value = match spin {
                    CisSpin::Singlet => 2.0 * direct - exchange,
                    CisSpin::Triplet => -exchange,
                    CisSpin::Unrestricted => unreachable!("UCIS uses the spin-orbital builder"),
                };
                if i == jmo && a == b {
                    value += response.mo_energies[a] - response.mo_energies[i];
                }
                derivative[(pidx, qidx)] = value;
                derivative[(qidx, pidx)] = value;
            }
        }
        a_first.push(derivative);
    }
    let zero = Matrix::zeros(basis.nao(), basis.nao());
    let mut excitation_hessians = (0..omega.len())
        .map(|_| Matrix::zeros(ncoord, ncoord))
        .collect::<Vec<_>>();
    for coordinate_x in 0..ncoord {
        for coordinate_y in 0..=coordinate_x {
            let known = zindo_known_fock_second(&ground, &data, coordinate_x, coordinate_y)?;
            let second = solve_rhf_second_response(
                &ground.mo_coeff,
                &ground.mo_energies_ev,
                ground.n_occ,
                &data.responses[coordinate_x],
                &data.responses[coordinate_y],
                &known,
                |density| Ok(build_fock_closed(&zero, density, &j, &k, basis)),
            )?;
            let (jxy, kxy) = zindo_jk_second_derivative(&data, coordinate_x, coordinate_y);
            let (jx, kx) = &jk_first[coordinate_x];
            let (jy, ky) = &jk_first[coordinate_y];
            let mut a_second = Matrix::zeros(ns, ns);
            for pidx in 0..ns {
                let (i, a) = singles[pidx];
                for qidx in 0..=pidx {
                    let (jmo, b) = singles[qidx];
                    let direct = mo_eri_second_derivative(
                        &ground.mo_coeff,
                        &data.responses[coordinate_x].mo_coeff,
                        &data.responses[coordinate_y].mo_coeff,
                        &second.mo_coeff,
                        &j,
                        jx,
                        jy,
                        &jxy,
                        &k,
                        kx,
                        ky,
                        &kxy,
                        i,
                        a,
                        jmo,
                        b,
                    );
                    let exchange = mo_eri_second_derivative(
                        &ground.mo_coeff,
                        &data.responses[coordinate_x].mo_coeff,
                        &data.responses[coordinate_y].mo_coeff,
                        &second.mo_coeff,
                        &j,
                        jx,
                        jy,
                        &jxy,
                        &k,
                        kx,
                        ky,
                        &kxy,
                        i,
                        jmo,
                        a,
                        b,
                    );
                    let mut value = match spin {
                        CisSpin::Singlet => 2.0 * direct - exchange,
                        CisSpin::Triplet => -exchange,
                        CisSpin::Unrestricted => unreachable!("UCIS uses the spin-orbital builder"),
                    };
                    if i == jmo && a == b {
                        value += second.mo_energies[a] - second.mo_energies[i];
                    }
                    a_second[(pidx, qidx)] = value;
                    a_second[(qidx, pidx)] = value;
                }
            }
            for state in 0..omega.len() {
                let mut value = 0.0;
                for p in 0..ns {
                    for q in 0..ns {
                        value += x[(p, state)] * a_second[(p, q)] * x[(q, state)];
                    }
                }
                for other in 0..omega.len() {
                    if other == state {
                        continue;
                    }
                    let gap = omega[state] - omega[other];
                    if gap.abs() < 1.0e-9 {
                        continue;
                    }
                    let mut x_coupling = 0.0;
                    let mut y_coupling = 0.0;
                    for p in 0..ns {
                        for q in 0..ns {
                            x_coupling +=
                                x[(p, state)] * a_first[coordinate_x][(p, q)] * x[(q, other)];
                            y_coupling +=
                                x[(p, state)] * a_first[coordinate_y][(p, q)] * x[(q, other)];
                        }
                    }
                    value += 2.0 * x_coupling * y_coupling / gap;
                }
                excitation_hessians[state][(coordinate_x, coordinate_y)] = value;
                excitation_hessians[state][(coordinate_y, coordinate_x)] = value;
            }
        }
    }
    let mut states = Vec::new();
    for state in 0..omega.len() {
        if !omega[state].is_finite() || omega[state] <= CIS_ZERO_EV {
            continue;
        }
        if states.len() >= options.n_states {
            break;
        }
        let excitation_gradient = (0..mol.atoms.len())
            .map(|atom| {
                let component = |coordinate: usize| {
                    let mut value = 0.0;
                    for p in 0..ns {
                        for q in 0..ns {
                            value += x[(p, state)] * a_first[coordinate][(p, q)] * x[(q, state)];
                        }
                    }
                    value
                };
                Vec3::new(
                    component(3 * atom),
                    component(3 * atom + 1),
                    component(3 * atom + 2),
                )
            })
            .collect::<Vec<_>>();
        let state_gradient = ground_gradient
            .iter()
            .zip(&excitation_gradient)
            .map(|(ground_value, excitation)| *ground_value + *excitation)
            .collect();
        let mut state_hessian = ground_hessian.clone();
        for index in 0..state_hessian.as_slice().len() {
            state_hessian.as_mut_slice()[index] += excitation_hessians[state].as_slice()[index];
        }
        states.push(ExcitedStateHessian {
            root: state + 1,
            spin,
            excitation_energy_ev: omega[state],
            state_total_energy_ev: ground.total_ev + omega[state],
            excitation_gradient,
            state_gradient,
            excitation_hessian: excitation_hessians[state].clone(),
            state_hessian,
        });
    }
    Ok(ZindoCisHessianResult {
        ground,
        ground_gradient,
        ground_hessian,
        spin,
        states,
    })
}

/// Backward-compatible singlet ZINDO/S CIS entry point.
pub fn zindo_s_cis(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<ZindoSpectrum> {
    zindo_s_cis_spin(mol, params, options, CisSpin::Singlet)
}

/// Vertical electric-dipole UV-visible stick spectrum.
///
/// This is the explicitly named spectroscopic entry point for the singlet
/// ZINDO/S CIS sector. Each state includes excitation energy, wavelength,
/// oscillator and dipole strengths, transition/permanent/difference dipoles,
/// state charges, dominant configurations, and hole/electron descriptors.
/// Line broadening and solvent shifts are deliberately not imposed.
pub fn uv_vis_spectrum(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
) -> Result<ZindoSpectrum> {
    zindo_s_cis_spin(mol, params, options, CisSpin::Singlet)
}

/// Vertical spin-adapted CIS spectrum on top of the converged ZINDO/S RHF state.
///
/// Singlet matrix: `Delta_e + 2(ia|jb) - (ij|ab)`.
/// Triplet matrix: `Delta_e - (ij|ab)`.  Electric-dipole transition moments
/// from the singlet RHF ground state are zeroed for triplets in this spin-free
/// implementation (no spin-orbit intensity borrowing).
pub fn zindo_s_cis_spin(
    mol: &Molecule,
    params: &ZindoParameters,
    options: &ZindoOptions,
    spin: CisSpin,
) -> Result<ZindoSpectrum> {
    ensure_states_requested(options)?;
    ensure_rhf_cis_spin(spin)?;
    let ground = run_zindo_s(mol, params, options)?;
    ensure_rhf_cis_reference(&ground)?;
    let basis = ZBasis::build(mol, params)?;
    let (j, k, _) = build_jk(mol, params, &basis)?;
    let r_ao = ao_position_matrices(mol, params, &basis)?;
    let ground_dipole_au = permanent_dipole_au(mol, params, &basis, &ground.density, &r_ao)?;
    let ground_dipole_debye = scale3(ground_dipole_au, DEBYE_PER_E_BOHR);
    let nmo = ground.mo_energies_ev.len();
    let nocc = ground.n_occ;
    if nocc == 0 || nocc >= nmo {
        return Err(no_single_excitations());
    }
    let (occ_start, virt_end) = active_window(&ground.mo_energies_ev, nocc, nmo, options)?;
    let singles: Vec<(usize, usize)> = (occ_start..nocc)
        .flat_map(|i| (nocc..virt_end).map(move |a| (i, a)))
        .collect();
    if singles.is_empty() {
        return Err(no_single_excitations());
    }
    let ns = singles.len();
    let mut a_mat = Matrix::zeros(ns, ns);
    for pidx in 0..ns {
        let (i, a) = singles[pidx];
        for qidx in 0..=pidx {
            let (jmo, b) = singles[qidx];
            let direct = mo_eri(&ground.mo_coeff, &j, &k, i, a, jmo, b);
            let exchange = mo_eri(&ground.mo_coeff, &j, &k, i, jmo, a, b);
            let mut v = match spin {
                CisSpin::Singlet => 2.0 * direct - exchange,
                CisSpin::Triplet => -exchange,
                CisSpin::Unrestricted => unreachable!("UCIS uses the spin-orbital builder"),
            };
            if i == jmo && a == b {
                v += ground.mo_energies_ev[a] - ground.mo_energies_ev[i];
            }
            a_mat[(pidx, qidx)] = v;
            a_mat[(qidx, pidx)] = v;
        }
    }
    let (omega, x) = symmetric_eigen(&a_mat)?;
    ensure_positive_excitations(&omega, "ZINDO/S CIS")?;
    let mut ria = vec![[0.0; 3]; ns];
    if spin == CisSpin::Singlet {
        for (idx, &(i, a)) in singles.iter().enumerate() {
            for axis in 0..3 {
                ria[idx][axis] = mo_position(&ground.mo_coeff, &r_ao[axis], i, a);
            }
        }
    }
    let mut states = Vec::new();
    for st in 0..omega.len() {
        let e = omega[st];
        if !e.is_finite() || e <= CIS_ZERO_EV {
            continue;
        }
        // Count excited states, not roots, as the state-derivative paths do,
        // so `n_states` selects the same states everywhere.
        if states.len() >= options.n_states {
            break;
        }
        let mut mu = [0.0; 3];
        let mut coeffs = Vec::with_capacity(ns);
        for idx in 0..ns {
            let coeff = x[(idx, st)];
            if spin == CisSpin::Singlet {
                for axis in 0..3 {
                    mu[axis] += 2.0_f64.sqrt() * coeff * ria[idx][axis];
                }
            }
            coeffs.push((coeff.abs(), idx, coeff));
        }
        coeffs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let dominant = coeffs
            .into_iter()
            .take(5)
            .map(|(_, idx, coefficient)| {
                let (i, a) = singles[idx];
                CiContribution {
                    occupied: i + 1,
                    virtual_orbital: a + 1,
                    coefficient,
                    channel: None,
                }
            })
            .collect();
        let mu2 = mu.iter().map(|v| v * v).sum::<f64>();
        let fosc = if spin == CisSpin::Singlet {
            ((2.0 / 3.0) * (e / ZINDO_AU2EV) * mu2).max(0.0)
        } else {
            0.0
        };
        let (state_density, hole_density, particle_density) =
            state_density_and_attachment(&ground.mo_coeff, &singles, &x, st, nocc);
        let state_charges = charges(mol, params, &basis, &state_density)?;
        let hole_population = atom_diagonal_population(&basis, &hole_density);
        let electron_population = atom_diagonal_population(&basis, &particle_density);
        let hole_centroid_angstrom = population_centroid_angstrom(mol, &hole_population);
        let electron_centroid_angstrom = population_centroid_angstrom(mol, &electron_population);
        let delta = [
            electron_centroid_angstrom[0] - hole_centroid_angstrom[0],
            electron_centroid_angstrom[1] - hole_centroid_angstrom[1],
            electron_centroid_angstrom[2] - hole_centroid_angstrom[2],
        ];
        let state_mu_au = permanent_dipole_au(mol, params, &basis, &state_density, &r_ao)?;
        let state_mu_debye = scale3(state_mu_au, DEBYE_PER_E_BOHR);
        let difference_mu_au = [
            state_mu_au[0] - ground_dipole_au[0],
            state_mu_au[1] - ground_dipole_au[1],
            state_mu_au[2] - ground_dipole_au[2],
        ];
        let difference_mu_debye = scale3(difference_mu_au, DEBYE_PER_E_BOHR);
        let (spin_multiplicity, s2_expectation) = match spin {
            CisSpin::Singlet => (1, 0.0),
            CisSpin::Triplet => (3, 2.0),
            CisSpin::Unrestricted => (0, f64::NAN),
        };
        states.push(ExcitedState {
            spin,
            spin_multiplicity,
            s2_expectation,
            energy_ev: e,
            state_total_energy_ev: ground.total_ev + e,
            state_total_energy_hartree: (ground.total_ev + e) / crate::constants::HARTREE_TO_EV,
            energy_cm1: e * EV_TO_WAVENUMBER_CM1,
            wavelength_nm: Some(EV_NM / e),
            oscillator_strength: fosc,
            transition_dipole_au: mu,
            transition_dipole_debye: scale3(mu, DEBYE_PER_E_BOHR),
            transition_dipole_magnitude_au: mu2.sqrt(),
            dipole_strength_au2: mu2,
            permanent_dipole_au: state_mu_au,
            permanent_dipole_debye: state_mu_debye,
            permanent_dipole_magnitude_debye: norm3(state_mu_debye),
            difference_dipole_au: difference_mu_au,
            difference_dipole_debye: difference_mu_debye,
            difference_dipole_magnitude_debye: norm3(difference_mu_debye),
            charges: state_charges,
            hole_population,
            electron_population,
            hole_centroid_angstrom,
            electron_centroid_angstrom,
            charge_transfer_distance_angstrom: norm3(delta),
            dominant,
        });
    }
    Ok(ZindoSpectrum {
        ground,
        spin,
        ground_dipole_au,
        ground_dipole_debye,
        states,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Standard positive-phase real Slater function of ZINDO/S AO slot `slot`
    /// (s, px, py, pz, z2, x2-y2, xy, xz, yz) at displacement `v` (Bohr).
    fn real_sto(n: u8, zeta: f64, slot: usize, v: [f64; 3]) -> f64 {
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let fact: f64 = (1..=(2 * n as u64)).map(|k| k as f64).product();
        let norm = (2.0 * zeta).powf(n as f64 + 0.5) / fact.sqrt();
        let radial = norm * r.powi(n as i32 - 1) * (-zeta * r).exp();
        let pi = std::f64::consts::PI;
        let (x, y, z) = (v[0] / r, v[1] / r, v[2] / r);
        let ang = match slot {
            0 => (1.0 / (4.0 * pi)).sqrt(),
            1 => (3.0 / (4.0 * pi)).sqrt() * x,
            2 => (3.0 / (4.0 * pi)).sqrt() * y,
            3 => (3.0 / (4.0 * pi)).sqrt() * z,
            4 => (5.0 / (16.0 * pi)).sqrt() * (3.0 * z * z - 1.0),
            5 => (15.0 / (16.0 * pi)).sqrt() * (x * x - y * y),
            6 => (15.0 / (4.0 * pi)).sqrt() * x * y,
            7 => (15.0 / (4.0 * pi)).sqrt() * x * z,
            _ => (15.0 / (4.0 * pi)).sqrt() * y * z,
        };
        radial * ang
    }

    fn contracted(e: &ZindoElement, slot: usize, v: [f64; 3]) -> f64 {
        let (n, terms, count) = e.shell(ZINDO_L[slot]);
        terms
            .iter()
            .take(count)
            .map(|&(z, w)| w * real_sto(n, z, slot, v))
            .sum()
    }

    /// Brute-force overlap matrix by quadrature in prolate spheroidal
    /// coordinates, independent of the radial kernel and of the rotation.
    fn brute_force_overlap(
        ea: &ZindoElement,
        ra: [f64; 3],
        eb: &ZindoElement,
        rb: [f64; 3],
    ) -> Vec<f64> {
        let d = [rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let e3 = [d[0] / r, d[1] / r, d[2] / r];
        let trial = if e3[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let dot = trial[0] * e3[0] + trial[1] * e3[1] + trial[2] * e3[2];
        let mut e1 = [
            trial[0] - dot * e3[0],
            trial[1] - dot * e3[1],
            trial[2] - dot * e3[2],
        ];
        let n1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
        e1 = [e1[0] / n1, e1[1] / n1, e1[2] / n1];
        let e2 = [
            e3[1] * e1[2] - e3[2] * e1[1],
            e3[2] * e1[0] - e3[0] * e1[2],
            e3[0] * e1[1] - e3[1] * e1[0],
        ];
        let mid = [
            (ra[0] + rb[0]) / 2.0,
            (ra[1] + rb[1]) / 2.0,
            (ra[2] + rb[2]) / 2.0,
        ];
        let h = r / 2.0;
        let mut xi_nodes = Vec::new();
        for (lo, hi) in [
            (0.0, 0.5),
            (0.5, 2.0),
            (2.0, 6.0),
            (6.0, 16.0),
            (16.0, 40.0),
        ] {
            let (x, w) = crate::overlap_numeric::gauss_legendre_mapped(48, lo, hi);
            xi_nodes.extend(x.into_iter().zip(w).map(|(s, w)| (1.0 + s, w)));
        }
        let (en, ew) = crate::overlap_numeric::gauss_legendre_mapped(64, -1.0, 1.0);
        let nphi = 24;
        let (ni, nj) = (ea.n_orb, eb.n_orb);
        let mut out = vec![0.0; ni * nj];
        for &(xi, wx) in &xi_nodes {
            for (k, &eta) in en.iter().enumerate() {
                let rho = h * ((xi * xi - 1.0) * (1.0 - eta * eta)).max(0.0).sqrt();
                let zl = h * xi * eta;
                let jac =
                    h * h * h * (xi * xi - eta * eta) * wx * ew[k] * 2.0 * std::f64::consts::PI
                        / nphi as f64;
                for m in 0..nphi {
                    let phi = 2.0 * std::f64::consts::PI * (m as f64 + 0.5) / nphi as f64;
                    let (c, s) = (phi.cos(), phi.sin());
                    let p = [
                        mid[0] + rho * (c * e1[0] + s * e2[0]) + zl * e3[0],
                        mid[1] + rho * (c * e1[1] + s * e2[1]) + zl * e3[1],
                        mid[2] + rho * (c * e1[2] + s * e2[2]) + zl * e3[2],
                    ];
                    let va = [p[0] - ra[0], p[1] - ra[1], p[2] - ra[2]];
                    let vb = [p[0] - rb[0], p[1] - rb[1], p[2] - rb[2]];
                    let fa: Vec<f64> = (0..ni).map(|i| contracted(ea, i, va)).collect();
                    let fb: Vec<f64> = (0..nj).map(|j| contracted(eb, j, vb)).collect();
                    for i in 0..ni {
                        for j in 0..nj {
                            out[i * nj + j] += jac * fa[i] * fb[j];
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn spd_overlap_matches_brute_force_quadrature() {
        let params = ZindoParameters::standard().unwrap();
        let cases: [(u8, [f64; 3], u8, [f64; 3]); 5] = [
            (22, [0.1, -0.2, 0.3], 17, [2.1, 2.9, 2.2]),
            (17, [0.0, 0.0, 0.0], 26, [-1.7, 2.4, -2.6]),
            (22, [0.0, 0.0, 0.0], 22, [2.3, -3.1, 3.7]),
            (29, [0.4, 0.0, -0.3], 8, [0.4, 3.2, 1.9]),
            (20, [0.0, 0.0, 0.0], 1, [1.9, 2.0, -2.2]),
        ];
        let mut worst = 0.0_f64;
        for (za, ra, zb, rb) in cases {
            let ea = params.element(za).unwrap();
            let eb = params.element(zb).unwrap();
            let d = [rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]];
            let fast = spd_overlap_block_g(ea, eb, d, false);
            let slow = brute_force_overlap(ea, ra, eb, rb);
            for i in 0..ea.n_orb {
                for j in 0..eb.n_orb {
                    let (f, s) = (fast[i * eb.n_orb + j], slow[i * eb.n_orb + j]);
                    if (f - s).abs() > 1.0e-7 {
                        eprintln!("Z{za}-Z{zb} [{i}][{j}] kernel {f:.10} quadrature {s:.10}");
                    }
                    worst = worst.max((f - s).abs());
                }
            }
        }
        assert!(worst < 1.0e-7, "worst spd overlap deviation {worst:e}");
    }

    #[test]
    fn spd_kernel_reproduces_the_sp_kernel_on_sp_pairs() {
        let params = ZindoParameters::standard().unwrap();
        for (za, zb, d) in [
            (6u8, 8u8, [0.7, -1.1, 1.6]),
            (17, 1, [-2.0, 0.4, 0.9]),
            (16, 7, [0.0, 0.0, 3.0]),
        ] {
            let ea = params.element(za).unwrap();
            let eb = params.element(zb).unwrap();
            let general = spd_overlap_block_g(ea, eb, d, true);
            let sp = sp_overlap_block_g(ea, eb, d);
            for i in 0..ea.n_orb {
                for j in 0..eb.n_orb {
                    let diff = (general[i * eb.n_orb + j] - sp[i][j]).abs();
                    assert!(diff < 1.0e-9, "Z{za}-Z{zb} [{i}][{j}] differs by {diff:e}");
                }
            }
        }
    }
    use crate::math::Vec3;
    use crate::system::Atom;

    #[test]
    fn zerner_fg_runtime_scaling_matches_mopac_switch() {
        let p = ZindoParameters::standard().unwrap();
        let c = p.element(6).unwrap();
        assert!((c.fg[14] - 6.897842 / 3.0).abs() < 1.0e-12);
        assert!((c.fg[15] - 4.509913 / 25.0).abs() < 1.0e-12);
    }

    #[test]
    fn gamma_zero_distance_is_atomic_hardness_for_equal_atoms() {
        for g in [4.0, 8.0, 12.85] {
            assert!((gamma1(g, g, 0.0) - g).abs() < 1.0e-12);
        }
    }

    #[test]
    fn water_zindo_s_smoke() {
        let p = ZindoParameters::standard().unwrap();
        let a = 1.0 / ZINDO_AU2ANG;
        let mol = Molecule {
            atoms: vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7586 * a, 0.0, 0.5043 * a),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7586 * a, 0.0, 0.5043 * a),
                },
            ],
            charge: 0.0,
            multiplicity: 1,
        };
        let o = ZindoOptions {
            n_states: 3,
            ..ZindoOptions::default()
        };
        let r = run_zindo_s(&mol, &p, &o).unwrap();
        assert!(r.total_ev.is_finite());
        assert_eq!(r.n_occ, 4);
        let s = zindo_s_cis(&mol, &p, &o).unwrap();
        assert!(s.states.iter().all(|x| x.energy_ev.is_finite()));
        assert!(s.states.iter().all(|x| x.energy_cm1.is_finite()));
        assert!(s
            .states
            .iter()
            .all(|x| x.charge_transfer_distance_angstrom.is_finite()));
        let t = zindo_s_cis_spin(&mol, &p, &o, CisSpin::Triplet).unwrap();
        assert!(t.states.iter().all(|x| x.oscillator_strength == 0.0));

        let uv = uv_vis_spectrum(&mol, &p, &o).unwrap();
        assert_eq!(uv.spin, CisSpin::Singlet);
        assert!(uv.states.iter().all(|x| x.wavelength_nm.is_some()));
        assert!(uv.states.iter().all(|x| x.oscillator_strength >= 0.0));
    }

    #[test]
    fn d_branch_one_centre_integrals_are_symmetric_and_rotationally_averaged() {
        let p = ZindoParameters::standard().unwrap();
        let e = p.element(26).unwrap();
        for a in 0..9 {
            for b in 0..9 {
                let (j, k) = one_centre_jk(e, a, b);
                let (jt, kt) = one_centre_jk(e, b, a);
                assert_eq!((j, k), (jt, kt));
                if a == b {
                    assert_eq!(j, k);
                }
            }
        }
        // Over the five real d functions, sum_b [J(a,b) - K(a,b)/2] ... is the
        // same for every a: the d shell as a whole is spherical even though
        // single real-orbital pairs are not, which a wrong coefficient in the
        // Slater-Condon table breaks.
        let shell = |a: usize| -> (f64, f64) {
            (4..9).fold((0.0, 0.0), |(sj, sk), b| {
                let (j, k) = one_centre_jk(e, a, b);
                (sj + j, sk + k)
            })
        };
        let (j0, k0) = shell(4);
        for a in 5..9 {
            let (j, k) = shell(a);
            assert!((j - j0).abs() < 1.0e-12 && (k - k0).abs() < 1.0e-12, "d{a}");
        }
        // The same for the p shell seen from each d orbital, and vice versa.
        let pd = |a: usize, range: std::ops::Range<usize>| -> (f64, f64) {
            range.fold((0.0, 0.0), |(sj, sk), b| {
                let (j, k) = one_centre_jk(e, a, b);
                (sj + j, sk + k)
            })
        };
        let (j0, k0) = pd(4, 1..4);
        for a in 5..9 {
            let (j, k) = pd(a, 1..4);
            assert!(
                (j - j0).abs() < 1.0e-12 && (k - k0).abs() < 1.0e-12,
                "p from d{a}"
            );
        }
        let (j0, k0) = pd(1, 4..9);
        for a in 2..4 {
            let (j, k) = pd(a, 4..9);
            assert!(
                (j - j0).abs() < 1.0e-12 && (k - k0).abs() < 1.0e-12,
                "d from p{a}"
            );
        }
    }

    #[test]
    fn a_free_transition_metal_atom_runs() {
        let p = ZindoParameters::standard().unwrap();
        let mol = Molecule {
            atoms: vec![Atom {
                z: 22,
                position: Vec3::zero(),
            }],
            charge: 0.0,
            multiplicity: 3,
        };
        let options = ZindoOptions {
            multiplicity: 3,
            ..ZindoOptions::default()
        };
        let r = run_zindo_s(&mol, &p, &options).unwrap();
        assert!(r.converged);
        assert!((r.charges[0]).abs() < 1.0e-10);
    }
}

/// Bounded proof (`cargo kani`): the CIS active window stays inside the
/// orbital range for every window size and every orbital energy ordering.
#[cfg(kani)]
mod proofs {
    use super::*;

    /// For up to four orbitals, every occupied count, every window size
    /// (including `usize::MAX`) and any orbital energies, the window stays
    /// inside the orbital range around the HOMO, and a refused edge names a
    /// larger window that still fits.
    #[kani::proof]
    #[kani::unwind(6)]
    fn active_window_is_in_range() {
        let nmo: usize = kani::any();
        kani::assume(nmo <= 4);
        let nocc: usize = kani::any();
        kani::assume(nocc <= nmo);
        let mut energies = [0.0f64; 4];
        for e in energies.iter_mut() {
            let k: i8 = kani::any();
            *e = k as f64 * 1.0e-5;
        }
        let occupied: Option<usize> = kani::any();
        let virtual_: Option<usize> = kani::any();
        match window_bounds(&energies[..nmo], nocc, nmo, occupied, virtual_) {
            Ok((start, end)) => assert!(start <= nocc && nocc <= end && end <= nmo),
            Err(WindowSplit::Occupied { given, whole }) => assert!(given < whole && whole <= nocc),
            Err(WindowSplit::Virtual { given, whole }) => {
                assert!(given < whole && nocc + whole <= nmo)
            }
        }
    }
}
