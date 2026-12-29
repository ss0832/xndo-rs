// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression tests for defects fixed on the way to 1.0.0.
//!
//! Each test names the finding it guards (F<n>, see CHANGELOG.md). Every one was
//! checked to fail against the 0.3.0 source and to pass after the fix.

#![allow(clippy::field_reassign_with_default)]

use xndo_rs::*;

const WATER: &str = "3\nwater\nO 0 0 0\nH 0.9584 0 0\nH -0.2400 0.9278 0\n";
const ALL: [Method; 6] = [
    Method::Cndo2,
    Method::Indo,
    Method::Mndo,
    Method::MndoD,
    Method::Mindo3,
    Method::ZindoS,
];

fn water(charge: f64) -> Molecule {
    Molecule::from_xyz_str(WATER, charge).unwrap()
}

/// F1: a charge or multiplicity carried by the `Molecule` must give the same
/// electronic state as the same value carried by the options, for every method.
#[test]
fn f1_molecule_charge_and_multiplicity_reach_every_engine() {
    for method in ALL {
        let mut opts = NddoOptions::default();
        opts.charge = 1.0;
        opts.multiplicity = 2;
        let via_options = run_method(&water(0.0), method, &opts).unwrap().total_ev();
        let mol = water(1.0).with_multiplicity(2);
        let via_molecule = run_method(&mol, method, &NddoOptions::default())
            .unwrap()
            .total_ev();
        assert!(
            (via_options - via_molecule).abs() < 1e-8,
            "{method}: options {via_options} vs molecule {via_molecule}"
        );
        let g = run_gradient(&mol, method, &NddoOptions::default()).unwrap();
        assert!(
            (g.energy_ev - via_options).abs() < 1e-8,
            "{method} gradient energy"
        );
        // A molecule and options that disagree are refused, as MNDO always did.
        let mut clash = NddoOptions::default();
        clash.charge = -1.0;
        assert!(run_method(&water(1.0), method, &clash).is_err(), "{method}");
    }
}

/// F4: the UHF analytic Hessian takes the beta count from the SCF, so a
/// multiplicity set on the `Molecule` gives the same Hessian as one set on the
/// options.
#[test]
fn f4_uhf_hessian_uses_the_molecule_multiplicity() {
    let xyz = "3\nch2\nC 0 0 0\nH 1.08 0 0\nH -0.3 1.04 0\n";
    for method in [Method::Mndo, Method::MndoD] {
        let mol = Molecule::from_xyz_str(xyz, 0.0)
            .unwrap()
            .with_multiplicity(3);
        let a = run_hessian(&mol, method, &NddoOptions::default()).unwrap();
        let mut opts = NddoOptions::default();
        opts.multiplicity = 3;
        let b = run_hessian(&Molecule::from_xyz_str(xyz, 0.0).unwrap(), method, &opts).unwrap();
        let worst = a
            .hessian
            .as_slice()
            .iter()
            .zip(b.hessian.as_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-8, "{method}: {worst}");
    }
}

/// F7: a non-finite charge is invalid input, not a zero-electron system.
#[test]
fn f7_non_finite_charge_is_rejected() {
    for method in ALL {
        for q in [f64::NAN, f64::INFINITY] {
            let mut opts = NddoOptions::default();
            opts.charge = q;
            let r = run_method(&water(0.0), method, &opts);
            assert!(
                matches!(r, Err(XndoError::InvalidInput(_))),
                "{method} {q}: {r:?}"
            );
            let r = run_method(&water(q), method, &NddoOptions::default());
            assert!(
                matches!(r, Err(XndoError::InvalidInput(_))),
                "{method} {q}: {r:?}"
            );
        }
    }
}

/// F8: coincident atoms, non-finite coordinates and an empty molecule are
/// invalid input for every method, and never a converged energy.
#[test]
fn f8_invalid_geometries_are_rejected_up_front() {
    let bad = [
        "2\ncoincident\nH 0 0 0\nH 0 0 0\n",
        "2\nnan\nH 0 0 0\nH 0 0 NaN\n",
        "2\ninf\nH 0 0 0\nH 0 0 inf\n",
        "0\nempty\n",
    ];
    for method in ALL {
        for xyz in bad {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let r = run_method(&mol, method, &NddoOptions::default());
            assert!(
                matches!(r, Err(XndoError::InvalidInput(_))),
                "{method} {:?}: {r:?}",
                xyz.lines().nth(1)
            );
        }
    }
}

/// F2: a UHF saddle point is not returned as the converged answer. On this
/// slightly distorted NO2 radical the default settings used to stop on a
/// solution 1.32 kcal/mol above the one OpenMOPAC 23.2.5 reports
/// (MNDO UHF DOUBLET 1SCF: HOF 4.056205 kcal/mol), and a Hessian request at the
/// same geometry failed outright.
#[test]
fn f2_uhf_saddle_is_escaped_to_the_mopac_minimum() {
    let xyz = "3\nno2\nN 0 0 0\nO 1.2 0 0.1\nO -0.5 1.1 0\n";
    let mol = Molecule::from_xyz_str(xyz, 0.0)
        .unwrap()
        .with_multiplicity(2);
    let r = run_method(&mol, Method::Mndo, &NddoOptions::default()).unwrap();
    let hof = r.heat_of_formation_kcal().unwrap();
    assert!((hof - 4.056205).abs() < 1e-4, "HOF {hof}");
    let h = run_hessian(&mol, Method::Mndo, &NddoOptions::default()).unwrap();
    assert!(h.hessian.as_slice().iter().all(|v| v.is_finite()));
}

fn dipole_of(r: &CalculationResult) -> Vec3 {
    match r {
        CalculationResult::Nddo(n) => n.dipole_debye,
        CalculationResult::CndoIndo(c) => {
            Vec3::new(c.dipole_debye[0], c.dipole_debye[1], c.dipole_debye[2])
        }
        CalculationResult::ZindoS(z) => {
            Vec3::new(z.dipole_debye[0], z.dipole_debye[1], z.dipole_debye[2])
        }
        CalculationResult::Mindo3(_) => panic!("MINDO/3 reports no dipole"),
    }
}

/// F3: a charged molecule's dipole is measured about its centre of mass, as
/// OpenMOPAC does, so a rigid shift leaves it unchanged. Reference values are
/// OpenMOPAC 23.2.5 1SCF for OH- (O at the origin, H 0.96 / 0.97 Angstrom on an
/// axis): MNDO 0.93528 D, INDO (= ZINDO/S) 1.6433 D.
#[test]
fn f3_ion_dipole_is_origin_independent_and_matches_mopac() {
    let oh = |d: f64, shift: f64| {
        Molecule::from_xyz_str(
            &format!(
                "2\noh-\nO {s} {s} {s}\nH {s} {s} {}\n",
                d + shift,
                s = shift
            ),
            -1.0,
        )
        .unwrap()
    };
    for method in [
        Method::Mndo,
        Method::MndoD,
        Method::Cndo2,
        Method::Indo,
        Method::ZindoS,
    ] {
        let a = dipole_of(&run_method(&oh(0.96, 0.0), method, &NddoOptions::default()).unwrap());
        let b = dipole_of(&run_method(&oh(0.96, 5.0), method, &NddoOptions::default()).unwrap());
        assert!((a - b).norm() < 1e-8, "{method}: {a:?} vs shifted {b:?}");
    }
    let mndo =
        dipole_of(&run_method(&oh(0.96, 0.0), Method::Mndo, &NddoOptions::default()).unwrap());
    assert!((mndo.z - 0.93528).abs() < 2e-4, "MNDO {mndo:?}");
    let zindo =
        dipole_of(&run_method(&oh(0.97, 0.0), Method::ZindoS, &NddoOptions::default()).unwrap());
    assert!((zindo.z - 1.6433).abs() < 2e-3, "ZINDO/S {zindo:?}");
}

/// F6: OpenMOPAC's internal `Z87`/`Z90` storage rows are not elements. MNDO used
/// to run thorium with row 90's old silicon parameters and return a "converged"
/// heat of formation of 2662.8 kcal/mol; OpenMOPAC refuses the element.
#[test]
fn f6_mopac_storage_slots_are_not_elements() {
    let params = NddoParameters::cached_for_method(Method::Mndo).unwrap();
    for z in [87u8, 90] {
        assert!(
            matches!(params.element(z), Err(XndoError::MissingElement(_))),
            "Z={z}"
        );
    }
    let mol = Molecule::new(vec![
        Atom {
            z: 90,
            position: Vec3::zero(),
        },
        Atom {
            z: 1,
            position: Vec3::new(0.0, 0.0, 2.8),
        },
    ])
    .with_multiplicity(2);
    assert!(run_method(&mol, Method::Mndo, &NddoOptions::default()).is_err());
}

/// F5: the default A-DIIS path settled in a higher closed-shell SCF minimum for
/// the noble-gas hydride ions. References are OpenMOPAC 23.2.5 MNDO 1SCF heats
/// of formation (kcal/mol), Rg-H 1.6 Angstrom (Kr at 1.8, clear of the
/// truncated-series branch point at 1.6-1.7 Angstrom recorded in ORACLE_NOTES).
#[test]
fn f5_noble_gas_hydride_ions_reach_the_mopac_solution() {
    for (sym, d, mopac) in [
        ("Ne", 1.6, 333.492754257929),
        ("Ar", 1.6, 352.494492290757),
        ("Kr", 1.8, 288.810561083259),
        ("Xe", 1.6, 288.042433525493),
        ("Xe", 2.5, 321.710757777337),
    ] {
        let mol =
            Molecule::from_xyz_str(&format!("2\nrgh+\n{sym} 0 0 0\nH 0 0 {d}\n"), 1.0).unwrap();
        let hof = run_method(&mol, Method::Mndo, &NddoOptions::default())
            .unwrap()
            .heat_of_formation_kcal()
            .unwrap();
        assert!((hof - mopac).abs() < 1e-5, "{sym}H+ {d}: {hof} vs {mopac}");
    }
}

/// F9: a non-positive CIS root (an unstable reference) is an error, not a
/// silently missing state, and the property and gradient APIs agree.
#[test]
fn f9_unstable_cis_reference_is_reported() {
    let params = ZindoParameters::cached().unwrap();
    let stretched = Molecule::from_xyz_str("2\nh2\nH 0 0 0\nH 0 0 2.5\n", 0.0).unwrap();
    let mut opts = ZindoOptions::default();
    opts.n_states = 3;
    let r = zindo_s_cis_spin(&stretched, params, &opts, CisSpin::Triplet);
    assert!(matches!(r, Err(XndoError::InvalidInput(_))), "{r:?}");
    let g = zindo_s_cis_gradients(&stretched, params, &opts, CisSpin::Triplet);
    assert!(g.is_err(), "gradients: {g:?}");
    // A stable reference still gives the same states from both APIs.
    let water = water(0.0);
    let s = zindo_s_cis_spin(&water, params, &opts, CisSpin::Triplet).unwrap();
    let g = zindo_s_cis_gradients(&water, params, &opts, CisSpin::Triplet).unwrap();
    assert_eq!(s.states.len(), g.states.len());
    for (a, b) in s.states.iter().zip(&g.states) {
        assert!((a.energy_ev - b.excitation_energy_ev).abs() < 1e-8);
    }
}

/// F13: CNDO/2 and INDO integrals stay finite at any separation. Two water
/// molecules 1000 Angstrom apart used to give "SCF did not converge (NaN)"; the
/// dimer energy is now twice the monomer's, as for the other methods.
#[test]
fn f13_cndo_indo_integrals_are_finite_at_long_range() {
    let dimer = |r: f64| {
        Molecule::from_xyz_str(
            &format!(
                "6\nw2\nO 0 0 0\nH 0.9584 0 0\nH -0.24 0.9278 0\nO {r} 0 0\nH {} 0 0\nH {} 0.9278 0\n",
                r + 0.9584,
                r - 0.24
            ),
            0.0,
        )
        .unwrap()
    };
    for method in [Method::Cndo2, Method::Indo] {
        let mono = run_method(&water(0.0), method, &NddoOptions::default())
            .unwrap()
            .total_ev();
        for r in [1.0e3, 1.0e5] {
            let e = run_method(&dimer(r), method, &NddoOptions::default())
                .unwrap()
                .total_ev();
            assert!(
                (e - 2.0 * mono).abs() < 1e-4,
                "{method} R={r}: {e} vs {}",
                2.0 * mono
            );
        }
    }
}

/// F24: an analytic Hessian failed outright for any molecule with degenerate
/// occupied orbitals (methane, benzene, TiCl4) under CNDO/2, INDO, MINDO/3
/// and ZINDO/S, because the CPHF step insisted on a canonical-orbital
/// derivative the density response never uses.
#[test]
fn f24_hessian_of_a_symmetric_molecule() {
    let k = 0.629;
    let xyz = format!(
        "5\nmethane\nC 0 0 0\nH {k} {k} {k}\nH {k} -{k} -{k}\nH -{k} {k} -{k}\nH -{k} -{k} {k}\n"
    );
    let mol = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
    let opts = NddoOptions {
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        max_scf: 1000,
        ..NddoOptions::default()
    };
    for method in [Method::Cndo2, Method::Indo, Method::Mindo3, Method::ZindoS] {
        let analytic = run_hessian(&mol, method, &opts)
            .unwrap_or_else(|e| panic!("{method:?}: {e}"))
            .hessian;
        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        for c in 0..15 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            for (m, d) in [(&mut plus, step), (&mut minus, -step)] {
                let p = &mut m.atoms[c / 3].position;
                match c % 3 {
                    0 => p.x += d,
                    1 => p.y += d,
                    _ => p.z += d,
                }
            }
            let gp = run_gradient(&plus, method, &opts).unwrap().gradient;
            let gm = run_gradient(&minus, method, &opts).unwrap().gradient;
            for r in 0..15 {
                let fd = (gp[r / 3].get(r % 3) - gm[r / 3].get(r % 3)) / (2.0 * step);
                worst = worst.max((analytic[(r, c)] - fd).abs());
            }
        }
        assert!(worst < 1.0e-5, "{method:?}: Hessian error {worst:e}");
    }
}

/// F18: `level_shift_ev`, `damping` (with an accelerator) and the d-orbital
/// penalty were dropped without a word by the CNDO/2, INDO, MINDO/3 and
/// ZINDO/S engines, and MNDO dropped a caller's d penalty. They now act in
/// every engine. They steer only the path, so the converged energy, the
/// reported orbital energies, the gradient and the Hessian must be those of
/// the same solution reached without them, with no shift left in the
/// orbital energies.
fn tight() -> NddoOptions {
    NddoOptions {
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        max_scf: 2000,
        ..NddoOptions::default()
    }
}

fn path_only(mol: &Molecule, method: Method, aided: &NddoOptions, label: &str) {
    let plain = tight();
    let a = run_method(mol, method, &plain).unwrap();
    let b = run_method(mol, method, aided).unwrap_or_else(|e| panic!("{label} {method:?}: {e}"));
    assert!(
        (a.total_ev() - b.total_ev()).abs() < 1.0e-7,
        "{label} {method:?}: energy {} vs {}",
        a.total_ev(),
        b.total_ev()
    );
    let (oa, ob) = (a.orbitals(), b.orbitals());
    let spectra = |o: &OrbitalEnergies| {
        let mut v = o.alpha_ev.clone();
        v.extend(o.beta_ev.clone().unwrap_or_default());
        v
    };
    let worst = spectra(&oa)
        .iter()
        .zip(spectra(&ob))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(
        worst < 1.0e-6,
        "{label} {method:?}: orbital energies differ by {worst:e}"
    );
    let ga = run_gradient(mol, method, &plain).unwrap().gradient;
    let gb = run_gradient(mol, method, aided).unwrap().gradient;
    let worst = ga
        .iter()
        .zip(&gb)
        .flat_map(|(x, y)| (0..3).map(move |k| (x.get(k) - y.get(k)).abs()))
        .fold(0.0, f64::max);
    assert!(
        worst < 1.0e-6,
        "{label} {method:?}: gradient differs by {worst:e}"
    );
    let ha = run_hessian(mol, method, &plain).unwrap().hessian;
    let hb = run_hessian(mol, method, aided).unwrap().hessian;
    let worst = ha
        .as_slice()
        .iter()
        .zip(hb.as_slice())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(
        worst < 1.0e-5,
        "{label} {method:?}: Hessian differs by {worst:e}"
    );
}

#[test]
fn f18_level_shift_and_damping_act_in_every_engine_and_change_only_the_path() {
    let closed = water(0.0);
    let open = Molecule::from_xyz_str("3\nNH2\nN 0 0 0\nH 0 0.8 0.62\nH 0 -0.8 0.62\n", 0.0)
        .unwrap()
        .with_multiplicity(2);
    let aids = [
        (
            "shift",
            NddoOptions {
                level_shift_ev: 3.0,
                ..tight()
            },
        ),
        (
            "damping",
            NddoOptions {
                damping: 0.5,
                ..tight()
            },
        ),
        (
            "shift+damping, plain iteration",
            NddoOptions {
                level_shift_ev: 3.0,
                damping: 0.3,
                use_diis: false,
                ..tight()
            },
        ),
    ];
    for method in [
        Method::Cndo2,
        Method::Indo,
        Method::Mindo3,
        Method::ZindoS,
        Method::Mndo,
        Method::MndoD,
    ] {
        for (label, aided) in &aids {
            path_only(&closed, method, aided, &format!("RHF {label}"));
            path_only(&open, method, aided, &format!("UHF {label}"));
        }
    }
}

#[test]
fn f18_the_aids_are_used_not_dropped() {
    // A shift changes how the SCF gets there: the iteration count moves.
    let mol = water(0.0);
    for method in [Method::Cndo2, Method::Indo, Method::Mindo3, Method::ZindoS] {
        let plain = run_method(&mol, method, &tight()).unwrap();
        for aided in [
            NddoOptions {
                level_shift_ev: 3.0,
                ..tight()
            },
            NddoOptions {
                damping: 0.5,
                ..tight()
            },
        ] {
            let r = run_method(&mol, method, &aided).unwrap();
            let it = |r: &CalculationResult| match r {
                CalculationResult::CndoIndo(x) => x.iterations,
                CalculationResult::Mindo3(x) => x.iterations,
                CalculationResult::ZindoS(x) => x.iterations,
                _ => unreachable!(),
            };
            assert_ne!(it(&plain), it(&r), "{method:?}: {aided:?} had no effect");
        }
    }
}

#[test]
fn f18_d_penalty_acts_on_transition_metals() {
    // ZINDO/S, closed and open shell: the penalty holds the SCF off
    // convergence while it is on, then relaxes to the same solution.
    let ticl4 = Molecule::from_xyz_str(
        "5\nTiCl4\nTi 0 0 0\nCl 1.25 1.25 1.25\nCl 1.25 -1.25 -1.25\nCl -1.25 1.25 -1.25\nCl -1.25 -1.25 1.25\n",
        0.0,
    )
    .unwrap();
    let cuh2 = Molecule::from_xyz_str("3\nCuH2\nCu 0 0 0\nH 0 0 1.5\nH 0 1.45 -0.4\n", 0.0)
        .unwrap()
        .with_multiplicity(2);
    let penalty = NddoOptions {
        d_penalty_start: 20.0,
        d_penalty_iters: 40,
        ..tight()
    };
    for (mol, label) in [(&ticl4, "TiCl4 RHF"), (&cuh2, "CuH2 UHF")] {
        path_only(mol, Method::ZindoS, &penalty, label);
        let CalculationResult::ZindoS(r) = run_method(mol, Method::ZindoS, &penalty).unwrap()
        else {
            unreachable!()
        };
        assert!(
            r.iterations > 40,
            "{label}: converged at {} with the penalty on",
            r.iterations
        );
    }
    // MNDO and MNDO/d carry no transition metal in v1.0.0 (the elements
    // OpenMOPAC refuses under MNDO are not loaded), so a d penalty there has
    // nothing to act on and is refused by name.
    let err = run_method(&water(0.0), Method::Mndo, &penalty).err();
    assert!(
        matches!(&err, Some(XndoError::InvalidInput(m)) if m.contains("d orbitals")),
        "{err:?}"
    );
}

#[test]
fn f18_settings_with_nothing_to_act_on_are_refused_with_the_reason() {
    let mol = water(0.0);
    let penalty = NddoOptions {
        d_penalty_start: 1.0,
        d_penalty_iters: 5,
        ..NddoOptions::default()
    };
    for method in [Method::Cndo2, Method::Indo, Method::Mindo3] {
        let err = run_method(&mol, method, &penalty).err();
        assert!(
            matches!(&err, Some(XndoError::InvalidInput(m)) if m.contains("d orbitals")),
            "{method:?}: {err:?}"
        );
    }
    let cutoff = NddoOptions {
        hessian_cutoff: Some(20.0),
        ..NddoOptions::default()
    };
    for method in [Method::Cndo2, Method::Indo, Method::Mindo3, Method::ZindoS] {
        let err = run_hessian(&mol, method, &cutoff).err();
        assert!(
            matches!(err, Some(XndoError::InvalidInput(_))),
            "{method:?}: {err:?}"
        );
    }
    assert!(run_hessian(&mol, Method::Mndo, &cutoff).is_ok());
    for bad in [
        NddoOptions {
            damping: 1.0,
            ..NddoOptions::default()
        },
        NddoOptions {
            damping: -0.1,
            ..NddoOptions::default()
        },
        NddoOptions {
            level_shift_ev: f64::NAN,
            ..NddoOptions::default()
        },
    ] {
        for method in [Method::Cndo2, Method::Mindo3, Method::ZindoS, Method::Mndo] {
            let err = run_method(&mol, method, &bad).err();
            assert!(
                matches!(err, Some(XndoError::InvalidInput(_))),
                "{method:?} {bad:?}: {err:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 2
// ---------------------------------------------------------------------------

/// G3: a zero, negative or NaN Hessian cutoff switched every pair off and
/// returned a Hessian with no density response; an open-shell MNDO Hessian
/// accepted a cutoff and dropped it.
#[test]
fn g3_hessian_cutoff_must_be_a_positive_radius_and_closed_shell() {
    let mol = water(0.0);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let opts = NddoOptions {
            hessian_cutoff: Some(bad),
            ..NddoOptions::default()
        };
        let err = run_hessian(&mol, Method::Mndo, &opts).err();
        assert!(
            matches!(err, Some(XndoError::InvalidInput(_))),
            "{bad}: {err:?}"
        );
    }
    let radical = Molecule::from_xyz_str("3\nNH2\nN 0 0 0\nH 0 0.8 0.62\nH 0 -0.8 0.62\n", 0.0)
        .unwrap()
        .with_multiplicity(2);
    let opts = NddoOptions {
        hessian_cutoff: Some(20.0),
        ..NddoOptions::default()
    };
    assert!(matches!(
        run_hessian(&radical, Method::Mndo, &opts).err(),
        Some(XndoError::InvalidInput(_))
    ));
    // A generous radius is still the exact Hessian on the closed shell.
    let exact = run_hessian(&mol, Method::Mndo, &NddoOptions::default())
        .unwrap()
        .hessian;
    let far = run_hessian(
        &mol,
        Method::Mndo,
        &NddoOptions {
            hessian_cutoff: Some(200.0),
            ..NddoOptions::default()
        },
    )
    .unwrap()
    .hessian;
    let worst = exact
        .as_slice()
        .iter()
        .zip(far.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1.0e-9, "{worst:e}");
}

/// G6: MNDO panicked when the electron count needed more alpha orbitals
/// than the valence basis has.
#[test]
fn g6_too_many_electrons_for_the_basis_is_an_error_not_a_panic() {
    let h2 = Molecule::from_xyz_str("2\nH2\nH 0 0 0\nH 0.74 0 0\n", 0.0).unwrap();
    for method in [Method::Mndo, Method::MndoD] {
        for (charge, mult) in [(-4.0, 1), (-3.0, 2), (-2.0, 5)] {
            let opts = NddoOptions {
                charge,
                multiplicity: mult,
                ..NddoOptions::default()
            };
            let err = run_method(&h2, method, &opts).err();
            assert!(
                matches!(err, Some(XndoError::InvalidInput(_))),
                "{method:?} {charge} {mult}: {err:?}"
            );
        }
    }
}

/// G7: the open-shell MNDO CPHF was a plain Jacobi iteration and failed on a
/// stretched UHF singlet and on a distorted radical.
#[test]
fn g7_open_shell_mndo_hessian_converges_and_matches_finite_differences() {
    let stretched =
        Molecule::from_xyz_str("3\nH2O\nO 0 0 0\nH 1.9 0.1 0\nH -0.24 0.93 0.05\n", 0.0).unwrap();
    let no2 = Molecule::from_xyz_str("3\nNO2\nN 0 0 0\nO 1.1 0.5 0.05\nO -1.1 0.5 0\n", 0.0)
        .unwrap()
        .with_multiplicity(2);
    let opts = NddoOptions {
        reference: Reference::Uhf,
        e_tol: 1.0e-12,
        p_tol: 1.0e-11,
        max_scf: 3000,
        ..NddoOptions::default()
    };
    for (mol, method) in [
        (&stretched, Method::Mndo),
        (&stretched, Method::MndoD),
        (&no2, Method::Mndo),
    ] {
        let analytic = run_hessian(mol, method, &opts)
            .unwrap_or_else(|e| panic!("{method:?}: {e}"))
            .hessian;
        let n = 3 * mol.atoms.len();
        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        for c in 0..n {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            for (m, d) in [(&mut plus, step), (&mut minus, -step)] {
                let p = &mut m.atoms[c / 3].position;
                match c % 3 {
                    0 => p.x += d,
                    1 => p.y += d,
                    _ => p.z += d,
                }
            }
            let gp = run_gradient(&plus, method, &opts).unwrap().gradient;
            let gm = run_gradient(&minus, method, &opts).unwrap().gradient;
            for r in 0..n {
                let fd = (gp[r / 3].get(r % 3) - gm[r / 3].get(r % 3)) / (2.0 * step);
                worst = worst.max((analytic[(r, c)] - fd).abs());
            }
        }
        assert!(worst < 2.0e-5, "{method:?}: Hessian error {worst:e}");
    }
}

/// G10/G11: settings that cannot work fail with their own name, not as an
/// SCF that "did not converge"; a d penalty with nothing to act on is refused.
#[test]
fn g10_g11_unworkable_scf_settings_are_named() {
    let mol = water(0.0);
    let cases = [
        NddoOptions {
            e_tol: f64::NAN,
            ..NddoOptions::default()
        },
        NddoOptions {
            p_tol: 0.0,
            ..NddoOptions::default()
        },
        NddoOptions {
            e_tol: -1.0,
            ..NddoOptions::default()
        },
        NddoOptions {
            adiis_switch: f64::NAN,
            ..NddoOptions::default()
        },
        NddoOptions {
            level_shift_ev: -15.0,
            ..NddoOptions::default()
        },
    ];
    for opts in &cases {
        for method in [Method::Cndo2, Method::Mindo3, Method::ZindoS, Method::Mndo] {
            let err = run_method(&mol, method, opts).err();
            assert!(
                matches!(err, Some(XndoError::InvalidInput(_))),
                "{method:?} {opts:?}: {err:?}"
            );
        }
    }
    let ticl4 = Molecule::from_xyz_str(
        "5\nTiCl4\nTi 0 0 0\nCl 1.25 1.25 1.25\nCl 1.25 -1.25 -1.25\nCl -1.25 1.25 -1.25\nCl -1.25 -1.25 1.25\n",
        0.0,
    )
    .unwrap();
    let penalty = |start: f64, iters: usize| NddoOptions {
        d_penalty_start: start,
        d_penalty_iters: iters,
        ..NddoOptions::default()
    };
    // No transition-metal d orbital in water, for ZINDO/S or MNDO.
    for method in [Method::ZindoS, Method::Mndo, Method::MndoD] {
        let err = run_method(&mol, method, &penalty(5.0, 20)).err();
        assert!(
            matches!(err, Some(XndoError::InvalidInput(_))),
            "{method:?}: {err:?}"
        );
    }
    // Iterations without a penalty, and a penalty outlasting max_scf.
    for opts in [penalty(0.0, 50), penalty(5.0, 400)] {
        let err = run_method(&ticl4, Method::ZindoS, &opts).err();
        assert!(
            matches!(err, Some(XndoError::InvalidInput(_))),
            "{opts:?}: {err:?}"
        );
    }
    assert!(run_method(&ticl4, Method::ZindoS, &penalty(5.0, 20)).is_ok());
}

/// G12: the MNDO Hessian raised a caller's max_scf to 500 without a word.
#[test]
fn g12_mndo_hessian_respects_max_scf() {
    let opts = NddoOptions {
        max_scf: 3,
        ..NddoOptions::default()
    };
    assert!(matches!(
        run_hessian(&water(0.0), Method::Mndo, &opts).err(),
        Some(XndoError::ScfNotConverged { .. })
    ));
}

/// G9: an active space with no occupied or virtual orbital, or a reference
/// with no excitation, returned an empty state list instead of an error.
#[test]
fn g9_an_empty_excitation_space_is_an_error() {
    let params = ZindoParameters::cached().unwrap();
    let mol = water(0.0);
    for (occ, vir) in [(Some(0), None), (None, Some(0))] {
        let opts = ZindoOptions {
            active_occupied: occ,
            active_virtual: vir,
            ..ZindoOptions::default()
        };
        assert!(zindo_s_cis_spin(&mol, params, &opts, CisSpin::Singlet).is_err());
        assert!(zindo_s_cis_gradients(&mol, params, &opts, CisSpin::Singlet).is_err());
        assert!(zindo_s_cis_hessians(&mol, params, &opts, CisSpin::Triplet).is_err());
    }
    let bare = Molecule::from_xyz_str("1\nH+\nH 0 0 0\n", 0.0).unwrap();
    let opts = ZindoOptions {
        charge: 1.0,
        ..ZindoOptions::default()
    };
    assert!(zindo_s_cis_spin(&bare, params, &opts, CisSpin::Singlet).is_err());
}

/// G16: `with_multiplicity(0)` was silently turned into a singlet.
#[test]
fn g16_multiplicity_zero_on_the_molecule_is_refused() {
    let mol = water(0.0).with_multiplicity(0);
    for method in [Method::Mndo, Method::Cndo2, Method::ZindoS] {
        assert!(matches!(
            run_method(&mol, method, &NddoOptions::default()).err(),
            Some(XndoError::InvalidInput(_))
        ));
    }
}

/// P4: MNDO returned unverifiable numbers for the fourteen elements OpenMOPAC
/// refuses under MNDO (no published reference; the table rows carry d
/// exponents an MNDO calculation should not have).
#[test]
fn p4_mndo_refuses_the_elements_openmopac_refuses() {
    for z in [21u8, 22, 23, 24, 26, 27, 28, 29, 40, 42, 46, 47, 48, 78] {
        let xyz = format!(
            "2\nXH\n{} 0 0 0\nH 0 0 1.6\n",
            xndo_rs::z_to_symbol(z).unwrap()
        );
        let mol = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
        for mult in [1, 2] {
            let opts = NddoOptions {
                multiplicity: mult,
                ..NddoOptions::default()
            };
            let r = run_method(&mol, Method::Mndo, &opts);
            assert!(r.is_err(), "Z={z} mult={mult} ran under MNDO");
        }
    }
    // Zn still runs under MNDO, Cd still under MNDO/d.
    let zn = Molecule::from_xyz_str("3\nZnCl2\nZn 0 0 0\nCl 0 0 2.1\nCl 0 0 -2.1\n", 0.0).unwrap();
    assert!(run_method(&zn, Method::Mndo, &NddoOptions::default()).is_ok());
    let cd = Molecule::from_xyz_str("3\nCdCl2\nCd 0 0 0\nCl 0 0 2.3\nCl 0 0 -2.3\n", 0.0).unwrap();
    assert!(run_method(&cd, Method::MndoD, &NddoOptions::default()).is_ok());
}

/// P1/P2: the spin-adapted RHF-CIS functions built singlets and triplets on a
/// UHF reference from its alpha orbitals, and panicked on the UCIS label.
#[test]
fn p1_p2_rhf_cis_refuses_uhf_references_and_the_ucis_label() {
    let params = ZindoParameters::cached().unwrap();
    let mol = water(0.0);
    let uhf = ZindoOptions {
        reference: Reference::Uhf,
        n_states: 2,
        ..ZindoOptions::default()
    };
    let nh2 = Molecule::from_xyz_str("3\nNH2\nN 0 0 0\nH 0 0.8 0.62\nH 0 -0.8 0.62\n", 0.0)
        .unwrap()
        .with_multiplicity(2);
    let doublet = ZindoOptions {
        n_states: 2,
        ..ZindoOptions::default()
    };
    for (m, o) in [(&mol, &uhf), (&nh2, &doublet)] {
        assert!(zindo_s_cis_spin(m, params, o, CisSpin::Singlet).is_err());
        assert!(uv_vis_spectrum(m, params, o).is_err());
        assert!(zindo_s_cis_gradients(m, params, o, CisSpin::Triplet).is_err());
        assert!(zindo_s_cis_hessians(m, params, o, CisSpin::Singlet).is_err());
    }
    let rhf = ZindoOptions {
        n_states: 2,
        ..ZindoOptions::default()
    };
    assert!(zindo_s_cis_spin(&mol, params, &rhf, CisSpin::Unrestricted).is_err());
    assert!(zindo_s_cis_gradients(&mol, params, &rhf, CisSpin::Unrestricted).is_err());
    assert!(zindo_s_cis_hessians(&mol, params, &rhf, CisSpin::Unrestricted).is_err());
}

/// P11: max_scf = 0 was reported as an SCF that did not converge.
#[test]
fn p11_zero_iteration_limit_is_named() {
    let opts = NddoOptions {
        max_scf: 0,
        ..NddoOptions::default()
    };
    for method in [Method::Mndo, Method::Cndo2, Method::Mindo3, Method::ZindoS] {
        assert!(matches!(
            run_method(&water(0.0), method, &opts).err(),
            Some(XndoError::InvalidInput(_))
        ));
    }
}

/// P12: MNDO overlaps between distant unlike atoms overflowed to NaN and the
/// run failed as an unconverged SCF.
#[test]
fn p12_distant_fragments_have_no_interaction_and_no_nan() {
    let w = "O 0 0 0\nH 0.76 0 0.59\nH -0.76 0 0.59\n";
    let one = Molecule::from_xyz_str(&format!("3\nw\n{w}"), 0.0).unwrap();
    for method in [Method::Mndo, Method::MndoD] {
        let e1 = run_method(&one, method, &NddoOptions::default())
            .unwrap()
            .total_ev();
        for r in [5000.0, 50000.0] {
            let xyz = format!(
                "6\nww\n{w}O 0 0 {r}\nH 0.76 0 {}\nH -0.76 0 {}\n",
                r + 0.59,
                r + 0.59
            );
            let two = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
            let e2 = run_method(&two, method, &NddoOptions::default())
                .unwrap_or_else(|e| panic!("{method:?} {r}: {e}"))
                .total_ev();
            assert!(
                (e2 - 2.0 * e1).abs() < 1.0e-8,
                "{method:?} {r}: {}",
                e2 - 2.0 * e1
            );
        }
    }
}

/// P3: an open-shell SCF could stop on a higher of several solutions. The
/// user asked for both behaviours: `Standard` (the default, as in 0.3.0) and
/// `Extended`, which searches more starts and accelerators and keeps the
/// lowest. Both are pinned here, and the setting reaches the gradient, the
/// Hessian and UCIS.
#[test]
fn p3_open_shell_search_standard_by_default_and_extended_on_request() {
    let extended = NddoOptions {
        open_shell_search: OpenShellSearch::Extended,
        ..NddoOptions::default()
    };
    assert_eq!(
        NddoOptions::default().open_shell_search,
        OpenShellSearch::Standard
    );
    // OH stretched to 8 Angstrom under MINDO/3: the standard search stops
    // 0.77 eV above the neutral O triplet + H doublet that MOPAC7 reports.
    let oh = Molecule::from_xyz_str("2\nOH\nO 0 0 0\nH 0 0 8\n", 0.0)
        .unwrap()
        .with_multiplicity(2);
    let standard = run_method(&oh, Method::Mindo3, &NddoOptions::default())
        .unwrap()
        .total_ev();
    let wide = run_method(&oh, Method::Mindo3, &extended)
        .unwrap()
        .total_ev();
    assert!((standard - (-317.78498)).abs() < 1.0e-3, "{standard}");
    assert!((wide - (-318.55498)).abs() < 1.0e-3, "{wide}");
    // The extended search finds the neutral pair for every method.
    for method in [
        Method::Cndo2,
        Method::Indo,
        Method::Mindo3,
        Method::ZindoS,
        Method::Mndo,
        Method::MndoD,
    ] {
        let energies: Vec<f64> = [6.0, 12.5, 17.0, 30.0]
            .iter()
            .map(|r| {
                let mol = Molecule::from_xyz_str(&format!("2\nOH\nO 0 0 0\nH 0 0 {r}\n"), 0.0)
                    .unwrap()
                    .with_multiplicity(2);
                run_method(&mol, method, &extended).unwrap().total_ev()
            })
            .collect();
        let spread = energies.iter().cloned().fold(f64::MIN, f64::max)
            - energies.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread < 1.0e-3, "{method:?}: {energies:?}");
    }
    // TiH2 triplet, where the default A-DIIS/CDIIS run lands 13.8 meV high.
    let tih2 = |dy: f64| {
        Molecule::from_xyz_str(
            &format!(
                "3\nTiH2\nTi 0 0 0\nH 1.75 0.1 0.2\nH -0.6 {} 0.3\n",
                1.6 + dy
            ),
            0.0,
        )
        .unwrap()
        .with_multiplicity(3)
    };
    let tight = NddoOptions {
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        max_scf: 3000,
        open_shell_search: OpenShellSearch::Extended,
        ..NddoOptions::default()
    };
    let e = |dy: f64| {
        run_method(&tih2(dy), Method::ZindoS, &tight)
            .unwrap()
            .total_ev()
    };
    let (e0, ep, em) = (e(0.0), e(1.0e-4), e(-1.0e-4));
    assert!(((ep - e0) - (e0 - em)).abs() < 1.0e-5, "{em} {e0} {ep}");
    // Its analytic gradient matches the extended surface.
    let g = run_gradient(&tih2(0.0), Method::ZindoS, &tight)
        .unwrap()
        .gradient;
    let fd = (ep - em) / (2.0e-4 * xndo_rs::constants::ANGSTROM_TO_BOHR);
    assert!(
        (g[2].y - fd).abs() < 1.0e-4,
        "analytic {} vs fd {fd}",
        g[2].y
    );
    // The Hessian and UCIS run on the same solution.
    let h = run_hessian(&tih2(0.0), Method::ZindoS, &tight)
        .unwrap()
        .hessian;
    assert!(h.as_slice().iter().all(|v| v.is_finite()));
    let params = ZindoParameters::cached().unwrap();
    let zopts = ZindoOptions {
        multiplicity: 3,
        n_states: 2,
        e_tol_ev: 1.0e-11,
        p_tol: 1.0e-10,
        max_scf: 3000,
        open_shell_search: OpenShellSearch::Extended,
        ..ZindoOptions::default()
    };
    let ucis = zindo_s_ucis(&tih2(0.0), params, &zopts).unwrap();
    assert!((ucis.ground.total_ev - e0).abs() < 1.0e-6);
}

fn iterations(result: &CalculationResult) -> usize {
    match result {
        CalculationResult::CndoIndo(r) => r.iterations,
        CalculationResult::Nddo(r) => r.iterations,
        CalculationResult::Mindo3(r) => r.iterations,
        CalculationResult::ZindoS(r) => r.iterations,
    }
}

fn radical(xyz: &str, multiplicity: usize) -> Molecule {
    Molecule::from_xyz_str(xyz, 0.0)
        .unwrap()
        .with_multiplicity(multiplicity)
}

const CH3: &str = "4\nCH3\nC 0 0 0\nH 1.08 0 0\nH -0.54 0.935 0\nH -0.54 -0.935 0.1\n";

/// Q1 (phase 4): under the default open-shell search the requested
/// accelerator was replaced by CDIIS, so `accelerator = None`,
/// `use_diis = false` and `--no-diis` never gave plain iteration on an open
/// shell, unlike a closed shell and unlike the documentation.
#[test]
fn q1_open_shell_honours_the_requested_accelerator() {
    let ch3 = radical(CH3, 2);
    for method in [
        Method::Cndo2,
        Method::Indo,
        Method::Mindo3,
        Method::ZindoS,
        Method::Mndo,
    ] {
        let with = |accelerator: ScfAccelerator, use_diis: bool| {
            let opts = NddoOptions {
                accelerator,
                use_diis,
                ..NddoOptions::default()
            };
            run_method(&ch3, method, &opts).unwrap()
        };
        let cdiis = with(ScfAccelerator::Cdiis, true);
        let plain = with(ScfAccelerator::None, true);
        let no_diis = with(ScfAccelerator::AdiisCdiis, false);
        assert_ne!(
            iterations(&plain),
            iterations(&cdiis),
            "{method:?}: accelerator None ignored"
        );
        assert_ne!(
            iterations(&no_diis),
            iterations(&cdiis),
            "{method:?}: use_diis=false ignored"
        );
        assert!(
            (plain.total_ev() - cdiis.total_ev()).abs() < 1.0e-5,
            "{method:?}"
        );
    }
}

/// Q2 (phase 4): the extended open-shell search tested only the lowest of
/// its candidates for instability, so it could end above the standard search,
/// which escapes from its own lowest candidate. On these NO2 radicals it did,
/// by 10 to 67 meV, and missed the solution OpenMOPAC 23.2.5 reports.
#[test]
fn q2_extended_search_is_never_above_the_standard_one() {
    let extended = NddoOptions {
        open_shell_search: OpenShellSearch::Extended,
        ..NddoOptions::default()
    };
    // OpenMOPAC 23.2.5, MNDO UHF DOUBLET 1SCF, same geometries.
    let cases = [
        ("3\nNO2\nN 0 0 0\nO 1.20 0 0\nO -0.53 1.08 0.05\n", 2.4170),
        ("3\nNO2\nN 0 0 0\nO 1.2 0 0\nO -0.5 1.1 0.05\n", 3.80349),
    ];
    for (xyz, mopac_hof) in cases {
        let no2 = radical(xyz, 2);
        for method in ALL {
            let standard = run_method(&no2, method, &NddoOptions::default()).unwrap();
            let wide = run_method(&no2, method, &extended).unwrap();
            assert!(
                wide.total_ev() <= standard.total_ev() + 1.0e-7,
                "{method:?}: extended {} above standard {}",
                wide.total_ev(),
                standard.total_ev()
            );
            if method == Method::Mndo {
                for r in [&standard, &wide] {
                    let hof = r.heat_of_formation_kcal().unwrap();
                    assert!(
                        (hof - mopac_hof).abs() < 2.0e-3,
                        "{hof} vs MOPAC {mopac_hof}"
                    );
                }
            }
        }
    }
}

/// Q3 (phase 4): a start whose density commutes with its first Fock matrix
/// (the uniform open-shell start on a molecule whose atoms all have the same
/// valence electrons per AO) poisoned the DIIS history, so the next
/// iteration returned the same Fock matrix and the loop reported convergence
/// after two iterations on a density that was not self-consistent: an Fe3
/// quintet 16.8 eV too high with a wrong gradient, and a CH2 triplet that
/// "converged" in two iterations whatever max_scf said.
#[test]
fn q3_zero_error_start_does_not_fake_convergence() {
    let fe3 = Molecule::from_xyz_str("3\nFe3\nFe 0 0 0\nFe 2.2 0 0\nFe 1.0 2.0 0\n", 0.0)
        .unwrap()
        .with_multiplicity(5);
    let r = run_method(&fe3, Method::ZindoS, &NddoOptions::default()).unwrap();
    println!("fe3 {} it {}", r.total_ev(), iterations(&r));
    assert!(iterations(&r) > 2);
    let e = |dx: f64| {
        let m = Molecule::from_xyz_str(
            &format!("3\nFe3\nFe 0 0 0\nFe {} 0 0\nFe 1.0 2.0 0\n", 2.2 + dx),
            0.0,
        )
        .unwrap()
        .with_multiplicity(5);
        run_method(&m, Method::ZindoS, &NddoOptions::default())
            .unwrap()
            .total_ev()
    };
    let fd = (e(1.0e-4) - e(-1.0e-4)) / 2.0e-4;
    let g = run_gradient(&fe3, Method::ZindoS, &NddoOptions::default()).unwrap();
    let analytic = g.gradient[1].x * xndo_rs::constants::ANGSTROM_TO_BOHR;
    println!(
        "fe3 grad analytic {analytic} fd {fd} (eV/A) energy {}",
        g.energy_ev
    );
    assert!((g.energy_ev - r.total_ev()).abs() < 1.0e-6);
    assert!(
        (analytic - fd).abs() < 1.0e-3,
        "analytic {analytic} vs fd {fd}"
    );

    let ch2 = radical("3\nCH2\nC 0 0 0.1\nH 0.98 0 -0.45\nH -0.98 0.1 -0.47\n", 3);
    for method in [
        Method::ZindoS,
        Method::Cndo2,
        Method::Indo,
        Method::Mindo3,
        Method::Mndo,
    ] {
        let reference = run_method(&ch2, method, &NddoOptions::default()).unwrap();
        println!(
            "{method:?} ch2 {} it {}",
            reference.total_ev(),
            iterations(&reference)
        );
        assert!(iterations(&reference) > 2, "{method:?}");
        let short = NddoOptions {
            max_scf: 3,
            ..NddoOptions::default()
        };
        match run_method(&ch2, method, &short) {
            Err(_) => {}
            Ok(r) => assert!(
                (r.total_ev() - reference.total_ev()).abs() < 1.0e-6,
                "{method:?}: max_scf=3 returned {} vs {}",
                r.total_ev(),
                reference.total_ev()
            ),
        }
    }
}

/// Q5 (phase 4): the ZINDO/S ground-state SCF dipole used the INDO module's
/// Debye factor, 5.5e-5 relative below the CODATA one MOPAC's general dipole
/// routine prints with. NaCl from the reference set, OpenMOPAC 23.2.5.
#[test]
fn q5_zindo_ground_dipole_uses_codata() {
    let nacl = Molecule::from_xyz_str("2\nNaCl\nNa 0 0 0\nCl 0 0 2.361\n", 0.0).unwrap();
    let z = match run_method(&nacl, Method::ZindoS, &NddoOptions::default()).unwrap() {
        CalculationResult::ZindoS(z) => z,
        _ => unreachable!(),
    };
    assert!(
        (z.dipole_debye[2] - (-9.9447321199279)).abs() < 5.0e-5,
        "{:?}",
        z.dipole_debye
    );
}

/// R9 (phase 5): the symbol table ended in MOPAC's pseudo-atom labels from
/// Z = 98 on, so "Cf" was an unknown element and "Mi" or "Tv" passed as one.
#[test]
fn r9_element_symbols_are_iupac() {
    use xndo_rs::system::{symbol_to_z, z_to_symbol};
    assert_eq!(symbol_to_z("Cf"), Some(98));
    assert_eq!(symbol_to_z("Og"), Some(118));
    for label in ["Mi", "XX", "Tv", "Cb", "+", "++", "-3"] {
        assert_eq!(symbol_to_z(label), None, "{label}");
    }
    assert_eq!(z_to_symbol(98), Some("Cf"));
    assert_eq!(z_to_symbol(107), Some("Bh"));
    // Phase 6: "" read as Z = 0 and numbers stopped at 107.
    assert_eq!(symbol_to_z(""), None);
    assert_eq!(symbol_to_z("108"), Some(108));
    assert_eq!(symbol_to_z("0"), None);
    assert!(Molecule::from_xyz_str("2\nx\nTv 0 0 0\nH 0 0 1\n", 0.0).is_err());
}

/// R4 (phase 5): a ZINDO/S optimization collapsed water to a linear molecule
/// with 0.33 Angstrom bonds and reported convergence; the INDO/S surface has
/// no physical minimum and OpenMOPAC refuses geometry operations with it.
#[test]
fn r4_zindo_s_refuses_optimization() {
    let err = optimize(
        &water(0.0),
        Method::ZindoS,
        &NddoOptions::default(),
        &OptOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("no physical minimum"), "{err}");
    // Its derivatives at a fixed geometry are still available.
    assert!(run_gradient(&water(0.0), Method::ZindoS, &NddoOptions::default()).is_ok());
}

/// R5 (phase 5): a CIS window whose edge split a degenerate pair kept an
/// arbitrary mixture of the pair, so benzene's S1 moved by 4.3 meV when the
/// molecule was rotated, with no warning. Such a window is refused, naming
/// the count that includes the whole set; whole-set windows still run.
#[test]
fn r5_cis_window_may_not_split_a_degenerate_set() {
    // An exact hexagon, so the e1g and e2u pairs are degenerate to rounding.
    let mut xyz = String::from("12\nbenzene\n");
    for (symbol, r) in [("C", 1.397), ("H", 2.481)] {
        for k in 0..6 {
            let angle = std::f64::consts::PI / 3.0 * k as f64;
            xyz += &format!("{symbol} {} {} 0\n", r * angle.cos(), r * angle.sin());
        }
    }
    let benzene = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
    let params = ZindoParameters::cached().unwrap();
    let split = ZindoOptions {
        n_states: 3,
        active_occupied: Some(1),
        active_virtual: Some(1),
        ..ZindoOptions::default()
    };
    let err = zindo_s_cis(&benzene, params, &split)
        .unwrap_err()
        .to_string();
    assert!(err.contains("use 2 to include the whole set"), "{err}");
    let whole = ZindoOptions {
        active_occupied: Some(2),
        active_virtual: Some(2),
        ..split
    };
    assert!(zindo_s_cis(&benzene, params, &whole).is_ok());
}

/// R6 (phase 5): open-shell diatomic UHF Hessians were handled three ways:
/// ZINDO/S refused every diatomic UHF Hessian (even O2's non-degenerate
/// triplet and N2 forced to UHF), CNDO/2 failed on OH with an unexplained
/// singular solve, and the rest returned values. Every method now returns
/// the Hessian of the UHF solution, checked against finite differences of
/// its own analytic gradient.
#[test]
fn r6_open_shell_diatomic_hessians_for_every_method() {
    let cases = [
        ("2\nOH\nO 0 0 0\nH 0 0 0.97\n", 2usize, Reference::Auto),
        // Phase 6: off the z-axis the CNDO/2 and INDO response met its exact
        // zero mode (the pi pair's rotation) and failed by rounding.
        ("2\nOH\nO 0 0 0\nH 0.97 0 0\n", 2, Reference::Auto),
        ("2\nOH\nO 0 0 0\nH 0.02 0.01 0.97\n", 2, Reference::Auto),
        ("2\nO2\nO 0 0 0\nO 0 0 1.21\n", 3, Reference::Auto),
        ("2\nN2\nN 0 0 0\nN 0 0 1.1\n", 1, Reference::Uhf),
    ];
    for method in ALL {
        for (xyz, multiplicity, reference) in cases {
            let mol = Molecule::from_xyz_str(xyz, 0.0)
                .unwrap()
                .with_multiplicity(multiplicity);
            let opts = NddoOptions {
                reference,
                e_tol: 1.0e-11,
                p_tol: 1.0e-10,
                max_scf: 2000,
                ..NddoOptions::default()
            };
            let h = run_hessian(
                &mol,
                method,
                &NddoOptions {
                    reference,
                    ..NddoOptions::default()
                },
            )
            .unwrap_or_else(|e| panic!("{method:?} {xyz:?}: {e}"))
            .hessian;
            let g = |dz: f64| {
                let mut m = mol.clone();
                m.atoms[1].position.z += dz;
                run_gradient(&m, method, &opts).unwrap().gradient[1].z
            };
            let fd = (g(1.0e-4) - g(-1.0e-4)) / 2.0e-4;
            let scale = fd.abs().max(1.0);
            assert!(
                (h[(5, 5)] - fd).abs() < 1.0e-4 * scale,
                "{method:?} {xyz:?}: analytic {} vs fd {fd}",
                h[(5, 5)]
            );
        }
    }
}

/// R3 (phase 5): on a TiH2 triplet the UHF SCF landed on a saddle 72 meV
/// above the minimum whenever an atom moved by 1e-4 Angstrom. The stability
/// test found the downhill direction, but every SCF restarted just past the
/// saddle returned to it, so the energy surface had steps, the gradient
/// missed finite differences by hundreds of eV/Angstrom and UCIS found a
/// negative root. The escape now follows the descent well into the lower
/// basin before reconverging.
#[test]
fn r3_open_shell_saddles_are_escaped() {
    let tih2 = |dx: f64| {
        Molecule::from_xyz_str(
            &format!("3\nTiH2\nTi {dx} 0 0\nH 1.75 0 0.5\nH -1.7 0.1 0.55\n"),
            0.0,
        )
        .unwrap()
        .with_multiplicity(3)
    };
    let e = |dx: f64| {
        run_method(&tih2(dx), Method::ZindoS, &NddoOptions::default())
            .unwrap()
            .total_ev()
    };
    let energies: Vec<f64> = [-2.0e-4, -1.0e-4, 0.0, 1.0e-4, 2.0e-4]
        .iter()
        .map(|&d| e(d))
        .collect();
    for pair in energies.windows(2) {
        assert!((pair[1] - pair[0]).abs() < 1.0e-3, "{energies:?}");
    }
    let params = ZindoParameters::cached().unwrap();
    let zopts = ZindoOptions {
        multiplicity: 3,
        n_states: 3,
        ..ZindoOptions::default()
    };
    let ucis = zindo_s_ucis(&tih2(1.0e-4), params, &zopts).unwrap();
    assert!((ucis.ground.total_ev - energies[3]).abs() < 1.0e-6);
}

/// R1 (phase 5): under the extended open-shell search a request for plain
/// iteration (`accelerator = None`, `use_diis = false`, `--no-diis`) still
/// ran CDIIS starts in the ZDO engines, so a radical that plain iteration
/// cannot converge in 25 iterations "converged" in 18. It now stays plain.
#[test]
fn r1_extended_search_keeps_plain_iteration() {
    let hco = radical("3\nHCO\nC 0 0 0\nO 1.18 0 0\nH -0.55 0.95 0\n", 2);
    for method in [Method::Cndo2, Method::Indo, Method::Mindo3, Method::ZindoS] {
        let with = |search: OpenShellSearch, max_scf: usize| {
            let opts = NddoOptions {
                use_diis: false,
                max_scf,
                open_shell_search: search,
                ..NddoOptions::default()
            };
            run_method(&hco, method, &opts)
        };
        // Plain iteration needs about 60 iterations here and CDIIS about
        // 17, so a 30-iteration limit separates them.
        assert!(with(OpenShellSearch::Standard, 30).is_err(), "{method:?}");
        match with(OpenShellSearch::Extended, 30) {
            Err(_) => {}
            Ok(r) => panic!(
                "{method:?}: plain extended search converged in {}",
                iterations(&r)
            ),
        }
        assert!(with(OpenShellSearch::Extended, 3000).is_ok(), "{method:?}");
    }
}

/// S1 (phase 6): the CNDO/2 and INDO Hessians lost the second derivatives
/// across any bond lying on the z-axis, so CO2 on the axis had its bend at
/// 226 cm-1 instead of 570 and HCN's bend at 0, with no warning. The
/// Hessian must not depend on orientation and must match finite
/// differences of the analytic gradient.
#[test]
fn s1_zdo_derivatives_are_right_for_bonds_on_the_z_axis() {
    let cases = [
        "3\nCO2\nO 0 0 -1.23\nC 0 0 0\nO 0 0 1.23\n",
        "3\nHCN\nH 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n",
        "3\nwater\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.24\n",
    ];
    for method in [Method::Cndo2, Method::Indo] {
        // The gradient too: CO2 bent off the axis, with its other C-O bond on
        // z, had the analytic gradient across that bond 42 percent low.
        let bent =
            Molecule::from_xyz_str("3\nCO2\nO 0.1 0 -1.23\nC 0 0 0\nO 0 0 1.23\n", 0.0).unwrap();
        let tight = NddoOptions {
            e_tol: 1.0e-12,
            p_tol: 1.0e-11,
            max_scf: 2000,
            ..NddoOptions::default()
        };
        let g = run_gradient(&bent, method, &tight).unwrap().gradient;
        let e = |d: f64| {
            let mut m = bent.clone();
            m.atoms[1].position.x += d;
            run_method(&m, method, &tight).unwrap().total_ev()
        };
        let fd = (e(1.0e-4) - e(-1.0e-4)) / 2.0e-4;
        assert!(
            (g[1].x - fd).abs() < 1.0e-5,
            "{method:?}: gradient {} vs fd {fd}",
            g[1].x
        );
        for xyz in cases {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let h = run_hessian(&mol, method, &NddoOptions::default())
                .unwrap()
                .hessian;
            let tight = NddoOptions {
                e_tol: 1.0e-12,
                p_tol: 1.0e-11,
                max_scf: 2000,
                ..NddoOptions::default()
            };
            // Move the first atom across the axis (x) and along it (z).
            for coord in [0usize, 2] {
                let g = |d: f64| {
                    let mut m = mol.clone();
                    if coord == 0 {
                        m.atoms[0].position.x += d;
                    } else {
                        m.atoms[0].position.z += d;
                    }
                    let grad = run_gradient(&m, method, &tight).unwrap().gradient;
                    grad.iter()
                        .flat_map(|v| [v.x, v.y, v.z])
                        .collect::<Vec<f64>>()
                };
                let (gp, gm) = (g(1.0e-3), g(-1.0e-3));
                for k in 0..gp.len() {
                    let fd = (gp[k] - gm[k]) / 2.0e-3;
                    assert!(
                        (h[(coord, k)] - fd).abs() < 2.0e-3,
                        "{method:?} {xyz:?} H[{coord},{k}] = {} vs fd {fd}",
                        h[(coord, k)]
                    );
                }
            }
        }
    }
}

/// S2 (phase 6): the ZDO loops accepted convergence when the density made
/// from the extrapolated Fock matrix stopped moving, which under A-DIIS can
/// happen before the density is self-consistent: a CuO doublet came back
/// 1.1e-5 eV (a thousand times e_tol) above its solution, with
/// |[F,P]| = 3.5e-5, and its energy jittered by 5e-5 eV under 1e-8
/// Angstrom moves.
#[test]
fn s2_converged_means_self_consistent() {
    let cuo = |dx: f64| {
        Molecule::from_xyz_str(
            &format!("2\nCuO\nCu 0 0 0\nO {} 0.05 1.75\n", 0.1 + dx),
            0.0,
        )
        .unwrap()
        .with_multiplicity(2)
    };
    let e = |dx: f64| {
        run_method(&cuo(dx), Method::ZindoS, &NddoOptions::default())
            .unwrap()
            .total_ev()
    };
    let tight = NddoOptions {
        e_tol: 1.0e-12,
        p_tol: 1.0e-10,
        max_scf: 3000,
        accelerator: ScfAccelerator::Cdiis,
        ..NddoOptions::default()
    };
    let reference = run_method(&cuo(0.0), Method::ZindoS, &tight)
        .unwrap()
        .total_ev();
    let base = e(0.0);
    assert!(
        (base - reference).abs() < 1.0e-6,
        "default {base} vs tight {reference}"
    );
    // Every ZDO engine's converged density commutes with its own Fock
    // matrix to the stated tolerance (100 p_tol); CuO's beta channel was
    // left at 3.5e-5.
    let z = match run_method(&cuo(0.0), Method::ZindoS, &NddoOptions::default()).unwrap() {
        CalculationResult::ZindoS(z) => z,
        _ => unreachable!(),
    };
    let beta_density = {
        let spin = z.spin_density.as_ref().unwrap();
        let mut pb = z.density.clone();
        for (b, s) in pb.as_mut_slice().iter_mut().zip(spin.as_slice()) {
            *b = 0.5 * (*b - s);
        }
        pb
    };
    let fb = z.fock_beta.as_ref().unwrap();
    let fp = fb.matmul(&beta_density);
    let pf = beta_density.matmul(fb);
    let worst = fp
        .as_slice()
        .iter()
        .zip(pf.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1.0e-4, "|[F_beta, P_beta]| = {worst}");
}

/// S4 (phase 6): `hessian_memory_mb` was ignored by the CNDO/2, INDO and
/// MINDO/3 Hessians, whose dense response system grows as n_ov^2.
#[test]
fn s4_zdo_hessian_respects_the_memory_limit() {
    let mut xyz = String::from("12\nbenzene\n");
    for (symbol, r) in [("C", 1.397), ("H", 2.481)] {
        for k in 0..6 {
            let angle = std::f64::consts::PI / 3.0 * k as f64;
            xyz += &format!("{symbol} {} {} 0.1\n", r * angle.cos(), r * angle.sin());
        }
    }
    let benzene = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
    for method in [Method::Cndo2, Method::Indo, Method::Mindo3] {
        // 15 x 15 occupied-virtual pairs: 225^2 doubles, about 0.4 MiB.
        let tiny = NddoOptions {
            hessian_memory_mb: 0,
            ..NddoOptions::default()
        };
        assert!(
            run_hessian(&benzene, method, &tiny).is_ok(),
            "{method:?} unlimited"
        );
        let mut small = NddoOptions::default();
        small.hessian_memory_mb = 1;
        assert!(
            run_hessian(&benzene, method, &small).is_ok(),
            "{method:?} 1 MiB"
        );
    }
    // A molecule big enough to need more than 1 MiB is refused with the size.
    let mut chain = String::new();
    let n = 20;
    chain += &format!("{}\nchain\n", 3 * n);
    for k in 0..n {
        let x = 1.5 * k as f64;
        chain += &format!("C {x} 0 0\nH {x} 1.09 0\nH {x} -0.5 0.9\n");
    }
    let big = Molecule::from_xyz_str(&chain, 0.0).unwrap();
    let mut small = NddoOptions::default();
    small.hessian_memory_mb = 1;
    let err = run_hessian(&big, Method::Cndo2, &small)
        .unwrap_err()
        .to_string();
    assert!(err.contains("MiB"), "{err}");
}

/// S6 (phase 6): UCIS dominant configurations carried no spin channel, so
/// alpha 4->5 and beta 4->5 were indistinguishable.
#[test]
fn s6_ucis_configurations_name_their_spin_channel() {
    let nh2 = radical("3\nNH2\nN 0 0 0\nH 0 0.8 0.62\nH 0 -0.8 0.62\n", 2);
    let params = ZindoParameters::cached().unwrap();
    let opts = ZindoOptions {
        multiplicity: 2,
        n_states: 3,
        ..ZindoOptions::default()
    };
    let ucis = zindo_s_ucis(&nh2, params, &opts).unwrap();
    for state in &ucis.states {
        for c in &state.dominant {
            assert!(matches!(c.channel, Some("alpha") | Some("beta")));
        }
    }
    let rhf = zindo_s_cis(&water(0.0), params, &ZindoOptions::default()).unwrap();
    assert!(rhf
        .states
        .iter()
        .flat_map(|s| &s.dominant)
        .all(|c| c.channel.is_none()));
}

/// K1 (formal proofs): a window count near usize::MAX means "everything" and
/// must not wrap around (Kani found `nocc + n` overflowing).
#[test]
fn k1_huge_window_counts_mean_everything() {
    let params = ZindoParameters::cached().unwrap();
    let all = zindo_s_cis(&water(0.0), params, &ZindoOptions::default()).unwrap();
    let huge = ZindoOptions {
        active_occupied: Some(usize::MAX),
        active_virtual: Some(usize::MAX),
        ..ZindoOptions::default()
    };
    let wide = zindo_s_cis(&water(0.0), params, &huge).unwrap();
    assert!((all.states[0].energy_ev - wide.states[0].energy_ev).abs() < 1.0e-10);
}
