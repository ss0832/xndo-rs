// SPDX-License-Identifier: GPL-3.0-or-later
//! The command-line front end: every flag means the same in every command,
//! and a request it cannot serve is an error with a message, never a panic.

use std::process::{Command, Output};

fn water_xyz() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("xndo-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // One file per call: the tests run in parallel, and rewriting a shared
    // file while another test's CLI reads it made them flaky.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("h2o-{n}.xyz"));
    std::fs::write(&path, "3\nwater\nO 0 0 0\nH 0.76 0 0.59\nH -0.76 0 0.59\n").unwrap();
    path
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_xndo_rs_cli"))
        .args(args)
        .output()
        .expect("running the CLI")
}

fn iterations(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .find(|l| l.starts_with("SCF iterations"))
        .unwrap_or_else(|| {
            panic!(
                "no iteration line: {}",
                String::from_utf8_lossy(&output.stderr)
            )
        })
        .to_string()
}

/// G1: an excited-state command with MNDO or MNDO/d reached `unreachable!()`.
#[test]
fn g1_excited_state_commands_refuse_other_methods_cleanly() {
    let xyz = water_xyz();
    let xyz = xyz.to_str().unwrap();
    for command in [
        "excited-gradient",
        "excited-hessian",
        "uv-vis",
        "excited-properties",
    ] {
        for method in ["mndo", "mndod", "cndo2", "mindo3"] {
            let out = cli(&[command, xyz, "--method", method]);
            assert_eq!(out.status.code(), Some(1), "{command} {method}");
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("zindo/s"),
                "{command} {method}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

/// G2: `--no-diis` was dropped by the energy and charges commands of the
/// CNDO/2, INDO, MINDO/3 and ZINDO/S paths; `--states` and `--state-type`
/// were dropped by every command they do not apply to.
#[test]
fn g2_flags_act_or_are_refused_in_every_command() {
    let xyz = water_xyz();
    let xyz = xyz.to_str().unwrap();
    for method in ["cndo2", "indo", "mindo3", "zindo/s"] {
        let plain = cli(&["energy", xyz, "--method", method]);
        let no_diis = cli(&["energy", xyz, "--method", method, "--no-diis"]);
        assert!(
            plain.status.success() && no_diis.status.success(),
            "{method}"
        );
        assert_ne!(
            iterations(&plain),
            iterations(&no_diis),
            "{method}: --no-diis had no effect"
        );
    }
    for args in [
        vec!["energy", xyz, "--states", "3"],
        vec![
            "gradient",
            xyz,
            "--method",
            "zindo/s",
            "--state-type",
            "triplet",
        ],
        vec![
            "uv-vis",
            xyz,
            "--method",
            "zindo/s",
            "--reference",
            "uhf",
            "--state-type",
            "triplet",
        ],
    ] {
        let out = cli(&args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
    }
    assert!(
        cli(&["uv-vis", xyz, "--method", "zindo/s", "--states", "3"])
            .status
            .success()
    );
}

/// G3: a Hessian cutoff from the environment that is not a positive radius
/// gave a Hessian without its response; one that did not parse was ignored.
#[test]
fn g3_bad_cutoff_variable_is_an_error() {
    let xyz = water_xyz();
    let xyz = xyz.to_str().unwrap();
    for value in ["-3", "0", "abc", "nan"] {
        let out = Command::new(env!("CARGO_BIN_EXE_xndo_rs_cli"))
            .args(["frequencies", xyz])
            .env("XNDO_HESS_CUTOFF", value)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "XNDO_HESS_CUTOFF={value}");
    }
}

/// P5/P7: `optimize --molden` wrote nothing; `--opt-*` and
/// `--molden-coefficients` were accepted by commands that ignore them.
#[test]
fn p5_p7_optimize_writes_molden_and_misplaced_flags_are_refused() {
    let xyz = water_xyz();
    let molden = xyz.with_file_name("opt.molden");
    let _ = std::fs::remove_file(&molden);
    let out = cli(&[
        "optimize",
        xyz.to_str().unwrap(),
        "--molden",
        molden.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::fs::read_to_string(&molden).expect("optimize --molden wrote no file");
    assert!(text.contains("[MO]"));
    let xyz = xyz.to_str().unwrap();
    for args in [
        vec!["energy", xyz, "--opt-max-iter", "5"],
        vec!["gradient", xyz, "--opt-gtol", "1e-3"],
        vec!["energy", xyz, "--molden-coefficients", "raw"],
    ] {
        assert_eq!(cli(&args).status.code(), Some(1), "{args:?}");
    }
}

/// P3: `--open-shell-search extended` reaches the lower open-shell solution;
/// the default is unchanged.
#[test]
fn p3_open_shell_search_flag() {
    let dir = water_xyz().with_file_name("oh8.xyz");
    std::fs::write(&dir, "2\nOH\nO 0 0 0\nH 0 0 8\n").unwrap();
    let xyz = dir.to_str().unwrap();
    let total = |out: &Output| -> f64 {
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .find_map(|l| l.strip_prefix("Total energy:"))
            .and_then(|v| v.trim().trim_end_matches("eV").trim().parse().ok())
            .unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&out.stderr)))
    };
    let base = ["energy", xyz, "--method", "mindo3", "--multiplicity", "2"];
    let standard = total(&cli(&base));
    let mut wide_args = base.to_vec();
    wide_args.extend(["--open-shell-search", "extended"]);
    let wide = total(&cli(&wide_args));
    assert!(
        wide < standard - 0.5,
        "standard {standard}, extended {wide}"
    );
    let mut bad = base.to_vec();
    bad.extend(["--open-shell-search", "everything"]);
    assert_eq!(cli(&bad).status.code(), Some(1));
}

/// Phase 6: a licence filter that matches nothing, and extra arguments after
/// `methods` or the filter, were accepted with status 0.
#[test]
fn s7_cli_argument_edges_fail() {
    assert_eq!(
        cli(&["licenses", "NO-SUCH-DOCUMENT"]).status.code(),
        Some(1)
    );
    assert!(cli(&["licenses", "MPL"]).status.success());
    assert_eq!(cli(&["methods", "--bogus", "1"]).status.code(), Some(1));
    assert_eq!(cli(&["licenses", "MPL", "extra"]).status.code(), Some(1));
}
