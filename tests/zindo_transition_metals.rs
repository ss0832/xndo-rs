// SPDX-License-Identifier: GPL-3.0-or-later

//! ZINDO/S on the 9-AO transition-metal branch: analytic derivatives against
//! finite differences, and the properties of the reference model that the
//! oracle suites (`tests/oracle_matrix.rs`) do not isolate.

use xndo_rs::zindo::{
    analytic_ground_hessian, run_zindo_s, zindo_s_cis_gradients, zindo_s_cis_hessians,
    zindo_s_cis_spin, zindo_s_ucis, zindo_s_ucis_gradients, ZindoOptions, ZindoParameters,
};
use xndo_rs::{run_gradient, CisSpin, Method, Molecule, NddoOptions, Reference, Vec3};

/// Ti(=O)Cl2, closed shell, bent out of its C2v plane.
const TIOCL2: &str =
    "4\nTiOCl2\nTi 0.02 -0.03 0.05\nO 0.04 0.01 1.66\nCl 1.95 0.10 -0.82\nCl -1.93 0.21 -0.79\n";
/// CuH2, a doublet radical (a stable UHF minimum; see the stability test).
const CUH2: &str = "3\nCuH2\nCu 0.0 0.0 0.0\nH 1.50 0.10 0.05\nH -1.45 0.25 -0.10\n";
/// ScH2, a doublet radical with the unpaired electron in the metal d/s shell.
const SCH2: &str = "3\nScH2\nSc 0.0 0.0 0.0\nH 1.80 0.10 0.40\nH -1.50 0.95 -0.30\n";
/// Cu2H2, two transition metals: exercises the d-d gamma channel.
const CU2H2: &str =
    "4\nCu2H2\nCu 1.15 0.02 0.0\nCu -1.17 -0.03 0.04\nH 0.05 1.41 0.06\nH -0.02 -1.38 -0.05\n";

fn molecule(xyz: &str, charge: f64, multiplicity: usize) -> Molecule {
    Molecule::from_xyz_str(xyz, charge)
        .unwrap()
        .with_multiplicity(multiplicity)
}

fn tight(multiplicity: usize) -> ZindoOptions {
    ZindoOptions {
        multiplicity,
        e_tol_ev: 1.0e-11,
        p_tol: 1.0e-10,
        max_scf: 1000,
        ..ZindoOptions::default()
    }
}

fn nddo_tight(multiplicity: usize) -> NddoOptions {
    NddoOptions {
        multiplicity,
        reference: if multiplicity == 1 {
            Reference::Rhf
        } else {
            Reference::Uhf
        },
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        max_scf: 1000,
        ..NddoOptions::default()
    }
}

fn displaced(mol: &Molecule, coordinate: usize, delta: f64) -> Molecule {
    let mut out = mol.clone();
    let p = &mut out.atoms[coordinate / 3].position;
    match coordinate % 3 {
        0 => p.x += delta,
        1 => p.y += delta,
        _ => p.z += delta,
    }
    out
}

fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

const STEP: f64 = 1.0e-4;

fn energy(mol: &Molecule, multiplicity: usize) -> f64 {
    run_zindo_s(
        mol,
        ZindoParameters::cached().unwrap(),
        &tight(multiplicity),
    )
    .unwrap()
    .total_ev
}

/// Largest |analytic - central difference of the energy| over every component.
fn gradient_error(mol: &Molecule, multiplicity: usize) -> f64 {
    let analytic = run_gradient(mol, Method::ZindoS, &nddo_tight(multiplicity)).unwrap();
    let mut worst = 0.0_f64;
    for c in 0..3 * mol.atoms.len() {
        let fd = (energy(&displaced(mol, c, STEP), multiplicity)
            - energy(&displaced(mol, c, -STEP), multiplicity))
            / (2.0 * STEP);
        worst = worst.max((component(analytic.gradient[c / 3], c % 3) - fd).abs());
    }
    worst
}

/// Largest |analytic Hessian - central difference of the analytic gradient|.
fn hessian_error(mol: &Molecule, multiplicity: usize) -> f64 {
    let params = ZindoParameters::cached().unwrap();
    let (_, _, analytic) = analytic_ground_hessian(mol, params, &tight(multiplicity)).unwrap();
    let options = nddo_tight(multiplicity);
    let mut worst = 0.0_f64;
    let n = 3 * mol.atoms.len();
    for column in 0..n {
        let gp = run_gradient(&displaced(mol, column, STEP), Method::ZindoS, &options).unwrap();
        let gm = run_gradient(&displaced(mol, column, -STEP), Method::ZindoS, &options).unwrap();
        for row in 0..n {
            let fd = (component(gp.gradient[row / 3], row % 3)
                - component(gm.gradient[row / 3], row % 3))
                / (2.0 * STEP);
            worst = worst.max((analytic[(row, column)] - fd).abs());
        }
    }
    worst
}

#[test]
fn transition_metal_ground_gradients_match_energy_differences() {
    for (label, xyz, multiplicity) in [
        ("TiOCl2", TIOCL2, 1),
        ("Cu2H2", CU2H2, 1),
        ("CuH2", CUH2, 2),
        ("ScH2", SCH2, 2),
    ] {
        let error = gradient_error(&molecule(xyz, 0.0, multiplicity), multiplicity);
        eprintln!("{label} ground gradient worst error {error:.3e} eV/Bohr");
        assert!(error < 1.0e-6, "{label}: gradient error {error:e}");
    }
}

#[test]
fn transition_metal_ground_hessians_match_gradient_differences() {
    for (label, xyz, multiplicity) in [
        ("TiOCl2", TIOCL2, 1),
        ("Cu2H2", CU2H2, 1),
        ("CuH2", CUH2, 2),
        ("ScH2", SCH2, 2),
    ] {
        let error = hessian_error(&molecule(xyz, 0.0, multiplicity), multiplicity);
        eprintln!("{label} ground Hessian worst error {error:.3e} eV/Bohr^2");
        assert!(error < 2.0e-6, "{label}: Hessian error {error:e}");
    }
}

#[test]
fn transition_metal_cis_state_derivatives_match_differences() {
    let params = ZindoParameters::cached().unwrap();
    let mol = molecule(TIOCL2, 0.0, 1);
    let options = ZindoOptions {
        n_states: 2,
        active_occupied: Some(4),
        active_virtual: Some(4),
        ..tight(1)
    };
    for spin in [CisSpin::Singlet, CisSpin::Triplet] {
        let analytic = zindo_s_cis_gradients(&mol, params, &options, spin).unwrap();
        let hessian = zindo_s_cis_hessians(
            &mol,
            params,
            &ZindoOptions {
                n_states: 1,
                ..options.clone()
            },
            spin,
        )
        .unwrap();
        let mut g_worst = 0.0_f64;
        let mut h_worst = 0.0_f64;
        for c in 0..3 * mol.atoms.len() {
            let plus = displaced(&mol, c, STEP);
            let minus = displaced(&mol, c, -STEP);
            let ep = zindo_s_cis_spin(&plus, params, &options, spin).unwrap();
            let em = zindo_s_cis_spin(&minus, params, &options, spin).unwrap();
            for (s, state) in analytic.states.iter().enumerate() {
                let fd = (ep.states[s].state_total_energy_ev - em.states[s].state_total_energy_ev)
                    / (2.0 * STEP);
                g_worst = g_worst.max((component(state.state_gradient[c / 3], c % 3) - fd).abs());
            }
            let gp = zindo_s_cis_gradients(&plus, params, &options, spin).unwrap();
            let gm = zindo_s_cis_gradients(&minus, params, &options, spin).unwrap();
            for row in 0..3 * mol.atoms.len() {
                let fd = (component(gp.states[0].state_gradient[row / 3], row % 3)
                    - component(gm.states[0].state_gradient[row / 3], row % 3))
                    / (2.0 * STEP);
                h_worst = h_worst.max((hessian.states[0].state_hessian[(row, c)] - fd).abs());
            }
        }
        eprintln!(
            "TiOCl2 {} CIS: state gradient {g_worst:.3e} eV/Bohr, state Hessian {h_worst:.3e} eV/Bohr^2",
            spin.as_str()
        );
        assert!(g_worst < 2.0e-6, "CIS state gradient error {g_worst:e}");
        assert!(h_worst < 2.0e-5, "CIS state Hessian error {h_worst:e}");
    }
}

#[test]
fn transition_metal_ucis_state_gradient_matches_energy_differences() {
    let params = ZindoParameters::cached().unwrap();
    let mol = molecule(SCH2, 0.0, 2);
    let options = ZindoOptions {
        n_states: 2,
        reference: Reference::Uhf,
        active_occupied: Some(4),
        active_virtual: Some(4),
        ..tight(2)
    };
    let analytic = zindo_s_ucis_gradients(&mol, params, &options).unwrap();
    let mut worst = 0.0_f64;
    for c in 0..9 {
        let ep = zindo_s_ucis(&displaced(&mol, c, STEP), params, &options).unwrap();
        let em = zindo_s_ucis(&displaced(&mol, c, -STEP), params, &options).unwrap();
        for (s, state) in analytic.states.iter().enumerate() {
            let fd = (ep.states[s].state_total_energy_ev - em.states[s].state_total_energy_ev)
                / (2.0 * STEP);
            worst = worst.max((component(state.state_gradient[c / 3], c % 3) - fd).abs());
        }
    }
    eprintln!("ScH2 UCIS state gradient worst error {worst:.3e} eV/Bohr");
    assert!(worst < 1.0e-6, "UCIS state gradient error {worst:e}");
}

fn xyz(field: &str) -> String {
    let atoms: Vec<&str> = field.split('|').collect();
    format!("{}\n\n{}\n", atoms.len(), atoms.join("\n"))
}

const TICL4: &str = "Ti 0.00000000 0.00000000 0.00000000|Cl 1.25285008 1.25285008 1.25285008|Cl 1.25285008 -1.25285008 -1.25285008|Cl -1.25285008 1.25285008 -1.25285008|Cl -1.25285008 -1.25285008 1.25285008";
const TICL4_TURNED: &str = "Ti -0.00000000 0.00000000 0.00000000|Cl -1.05315590 -1.43688661 1.23899941|Cl -0.43305660 2.00942233 0.69540194|Cl -0.64927376 -0.20812212 -2.06010407|Cl 2.13548626 -0.36441360 0.12570271";
const CO_CO3_NO: &str = "Co 0.00000000 0.00000000 0.00000000|N -1.09147784 -0.02209867 1.38050273|O -1.81706253 -0.03678926 2.29822329|C 0.01715838 1.67480651 -0.73731185|O 0.02784720 2.71812859 -1.19662087|C -0.57079666 -1.21024883 -1.24835450|O -0.92637490 -1.96417433 -2.02601795|C 1.68852716 -0.44158008 0.55025726|O 2.74039654 -0.71666276 0.89304046";
const MNO4: &str = "Mn 0.00000000 0.00000000 0.00000000|O 0.94050359 0.94050359 0.94050359|O 0.94050359 -0.94050359 -0.94050359|O -0.94050359 0.94050359 -0.94050359|O -0.94050359 -0.94050359 0.94050359";

#[test]
fn orientation_dependence_is_the_reference_models() {
    // OpenMOPAC's INDO/S omits the one-centre integrals that would make the d
    // shell rotationally invariant, so turning TiCl4 changes its energy. The
    // change must be the reference's: MOPAC's printed heat of formation is the
    // total energy plus a constant, so its difference between the two
    // orientations is the energy difference (mopac_zindo_tm_reference.tsv).
    const MOPAC_HOF_KCAL: [f64; 2] = [-32966.426505878, -32965.9690727157];
    const KCAL_PER_EV: f64 = 23.060547830619026;
    let a = energy(&molecule(&xyz(TICL4), 0.0, 1), 1);
    let b = energy(&molecule(&xyz(TICL4_TURNED), 0.0, 1), 1);
    let ours = (b - a) * KCAL_PER_EV;
    let theirs = MOPAC_HOF_KCAL[1] - MOPAC_HOF_KCAL[0];
    eprintln!("TiCl4 turned - upright: xndo-rs {ours:.6} kcal/mol, OpenMOPAC {theirs:.6}");
    assert!(
        theirs > 0.1,
        "the reference is expected to be orientation dependent"
    );
    assert!((ours - theirs).abs() < 1.0e-3, "{ours} vs {theirs}");
}

#[test]
fn closed_shell_reaches_the_lower_of_two_scf_solutions() {
    // Co(CO)3NO converged onto a saddle of the RHF energy 0.069 eV above the
    // solution OpenMOPAC finds, until the RHF stability test was added.
    let ground = run_zindo_s(
        &molecule(&xyz(CO_CO3_NO), 0.0, 1),
        ZindoParameters::cached().unwrap(),
        &tight(1),
    )
    .unwrap();
    eprintln!("Co(CO)3NO total energy {:.9} eV", ground.total_ev);
    assert!(
        (ground.total_ev - -2447.090614979).abs() < 1.0e-6,
        "{}",
        ground.total_ev
    );
}

#[test]
fn transition_metal_scf_converges_at_tight_tolerance() {
    // CDIIS used to reach 1e-10 on MnO4- and then throw the iteration back out
    // again, over and over, because its small linear solve was not scale
    // invariant near convergence.
    let options = ZindoOptions {
        charge: -1.0,
        e_tol_ev: 1.0e-12,
        p_tol: 1.0e-11,
        max_scf: 200,
        ..ZindoOptions::default()
    };
    let ground = run_zindo_s(
        &molecule(&xyz(MNO4), -1.0, 1),
        ZindoParameters::cached().unwrap(),
        &options,
    )
    .unwrap();
    assert!(ground.converged && ground.iterations < 200);
}

#[test]
fn transition_metal_ucis_state_hessian_matches_gradient_differences() {
    let params = ZindoParameters::cached().unwrap();
    let mol = molecule(SCH2, 0.0, 2);
    let options = ZindoOptions {
        n_states: 1,
        reference: Reference::Uhf,
        active_occupied: Some(4),
        active_virtual: Some(4),
        ..tight(2)
    };
    let analytic = xndo_rs::zindo::zindo_s_ucis_hessians(&mol, params, &options).unwrap();
    let mut worst = 0.0_f64;
    for c in 0..9 {
        let gp = zindo_s_ucis_gradients(&displaced(&mol, c, STEP), params, &options).unwrap();
        let gm = zindo_s_ucis_gradients(&displaced(&mol, c, -STEP), params, &options).unwrap();
        for row in 0..9 {
            let fd = (component(gp.states[0].state_gradient[row / 3], row % 3)
                - component(gm.states[0].state_gradient[row / 3], row % 3))
                / (2.0 * STEP);
            worst = worst.max((analytic.states[0].state_hessian[(row, c)] - fd).abs());
        }
    }
    eprintln!("ScH2 UCIS state Hessian worst error {worst:.3e} eV/Bohr^2");
    assert!(worst < 2.0e-5, "UCIS state Hessian error {worst:e}");
}

#[test]
fn every_nine_ao_element_is_enabled() {
    let params = ZindoParameters::cached().unwrap();
    let d: Vec<u8> = params
        .elements
        .values()
        .filter(|e| e.n_orb == 9)
        .map(|e| e.z)
        .collect();
    assert_eq!(d.len(), 19);
    for z in d {
        // A metal hydride of each, closed or open shell as its electron count
        // makes it; the point is only that the engine accepts the element.
        let multiplicity =
            if (params.element(z).unwrap().core_charge as usize + 1).is_multiple_of(2) {
                1
            } else {
                2
            };
        let mol = Molecule::new(vec![
            xndo_rs::Atom {
                z,
                position: Vec3::new(0.0, 0.0, 0.0),
            },
            xndo_rs::Atom {
                z: 1,
                position: Vec3::new(0.0, 0.0, 3.0),
            },
        ])
        .with_multiplicity(multiplicity);
        run_zindo_s(&mol, params, &tight(multiplicity)).unwrap_or_else(|e| panic!("Z={z}: {e}"));
    }
}
