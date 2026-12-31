//! `anycube solve --state`: stickers that are not a real cube are refused
//! before any solver sees them, and what is printed solves the cube.
//!
//! Before, a 3x3x3 with one edge flipped got the solution of the cube
//! without the flip, with exit status 0: the 3x3x3 is read into the 4x4x4
//! model, where an edge turned over is two wings exchanged, which is a cube.

use std::path::PathBuf;
use std::process::{Command, Output};

fn anycube(args: &[&str]) -> Output {
    // Tables go where the caller keeps them, else to a directory of the test's own.
    let tables = std::env::var_os("ANYCUBE_TABLES")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("anycube-cli-tests"));
    Command::new(env!("CARGO_BIN_EXE_anycube"))
        .args(args)
        .env("ANYCUBE_TABLES", tables)
        .output()
        .expect("run anycube")
}

fn facelets(size: usize, moves: &str) -> String {
    let out = anycube(&["facelets", "--size", &size.to_string(), moves]);
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn solved(n: usize) -> String {
    "URFDLB".chars().flat_map(|c| std::iter::repeat(c).take(n * n)).collect()
}

fn swapped(s: &str, pairs: &[(usize, usize)]) -> String {
    let mut b = s.as_bytes().to_vec();
    for &(i, j) in pairs {
        b.swap(i, j);
    }
    String::from_utf8(b).unwrap()
}

/// Refused with a message that contains `why`, and nothing on standard output.
fn refused(state: &str, why: &str) {
    let out = anycube(&["solve", "--state", state]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "accepted {}: {}", state, String::from_utf8_lossy(&out.stdout));
    assert!(out.stdout.is_empty(), "printed a solution for {}", state);
    assert!(err.contains(why), "{}: expected '{}' in '{}'", state, why, err);
}

// Facelet indices: face * n * n + row * n + column, faces in URFDLB order.
const UF3: (usize, usize) = (7, 19);
const UR3: (usize, usize) = (5, 10);
const URF3: [usize; 3] = [8, 9, 20];

#[test]
fn a_3x3_with_one_edge_flipped_is_refused() {
    refused(&swapped(&solved(3), &[UF3]), "flipped");
    let scrambled = facelets(3, "R U R' F2 D L");
    refused(&swapped(&scrambled, &[UF3]), "flipped");
}

#[test]
fn a_3x3_with_two_edges_exchanged_is_refused() {
    // UF and UR change places, each the right way up: an odd permutation of
    // the edges under an even one of the corners.
    refused(&swapped(&solved(3), &[(UF3.0, UR3.0), (UF3.1, UR3.1)]), "exchanged");
}

#[test]
fn a_3x3_with_one_corner_twisted_is_refused() {
    let mut b = solved(3).into_bytes();
    let [a, c, d] = URF3;
    (b[a], b[c], b[d]) = (b[d], b[a], b[c]);
    refused(&String::from_utf8(b).unwrap(), "twisted");
}

#[test]
fn a_5x5_with_one_middle_edge_flipped_is_refused() {
    // U row 4 column 2 and F row 0 column 2: the middle edge UF.
    refused(&swapped(&solved(5), &[(22, 52)]), "flipped");
    let scrambled = facelets(5, "Rw U Lw F2 Dw L B' Uw2 R");
    refused(&swapped(&scrambled, &[(22, 52)]), "flipped");
}

#[test]
fn a_real_2x2_is_solved_and_the_solution_checked() {
    let state = facelets(2, "R U F' L2 D B2 R'");
    let out = anycube(&["solve", "--state", &state]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let solution = String::from_utf8(out.stdout).unwrap();
    let after = facelets(2, &format!("R U F' L2 D B2 R' {}", solution.trim()));
    assert!(after.as_bytes().chunks(4).all(|f| f.iter().all(|&c| c == f[0])), "{}", after);
}

#[test]
fn shorter_accepts_stickers_and_replays_the_printed_solution() {
    let scramble = "Rw U Fw2";
    let state = facelets(4, scramble);
    let out = anycube(&["solve", "--state", &state, "--mode", "shorter"]);
    let details = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && details.contains("projected 3x3x3"), "{details}");
    let solution = String::from_utf8(out.stdout).unwrap();
    let after = facelets(4, &format!("{scramble} {}", solution.trim()));
    assert!(after.as_bytes().chunks(16).all(|face| face.iter().all(|&c| c == face[0])));
}

#[test]
fn late_turns_check_search_limits_before_loading_tables() {
    for args in [
        ["--size", "3", "--seeds", "4"],
        ["--size", "4", "--span", "11"],
        ["--size", "5", "--seeds", "0"],
        ["--size", "5", "--slack", "bad"],
        ["--size", "5", "--mode", "shorter"],
    ] {
        let mut cmd = vec!["solve", "--late-turns", "U"];
        cmd.extend(args);
        let out = anycube(&cmd);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn late_turns_use_the_same_cube_as_moves_or_stickers() {
    let scramble = "Rw U Fw2";
    let state = facelets(4, scramble);
    let moves = anycube(&["solve", "--size", "4", "--late-turns", scramble, "--span", "3", "--mode", "fast"]);
    let stickers = anycube(&["solve", "--late-turns", "--state", &state, "--mode", "fast", "--span", "3"]);
    assert!(moves.status.success(), "{}", String::from_utf8_lossy(&moves.stderr));
    assert!(stickers.status.success(), "{}", String::from_utf8_lossy(&stickers.stderr));
    assert_eq!(moves.stdout, stickers.stdout);
    let solution = String::from_utf8(moves.stdout).unwrap();
    let after = facelets(4, &format!("{scramble} {}", solution.trim()));
    assert!(after.as_bytes().chunks(16).all(|face| face.iter().all(|&c| c == face[0])));
}

#[test]
fn large_cube_staging_flags_are_checked_even_on_a_solved_cube() {
    for (flag, value) in [("--beam", "0"), ("--width", "0"), ("--fan", "0"), ("--axes", "2"), ("--more", "-1")] {
        let out = anycube(&["solve", "--size", "8", "R R'", flag, value]);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains(flag));
    }
    let out = anycube(&["solve", "--size", "8", "--axes", "0", "--more", "0", "--beam", "50000", "R R'"]);
    assert!(out.status.success());
    assert_eq!(out.stdout, b"\n");
}

#[test]
fn phase_p_entry_limit_is_checked_before_search() {
    let bad = anycube(&["solve", "--size", "5", "Rw F", "--p-entry", "3"]);
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--p-entry must be 0, 1 or 2"));
}

#[test]
fn the_centre_search_requires_at_least_one_continuation() {
    let bad = anycube(&["solve", "--size", "5", "Rw F", "--b-choices", "0"]);
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--b-choices must be positive"));
}

#[test]
fn cancelled_turns_on_larger_cubes_do_not_start_the_search() {
    for size in ["4", "5", "6", "7", "8", "9", "13"] {
        let out = anycube(&["solve", "--size", size, "Rw U U' Rw'"]);
        assert!(out.status.success(), "size {size}");
        assert_eq!(out.stdout, b"\n");
        assert!(String::from_utf8_lossy(&out.stderr).contains("already solved"));
    }
}

#[test]
fn the_larger_cubes_validate_pairing_depth_before_loading_tables() {
    for (size, flag) in [("6", "--p-entry"), ("7", "--p-entry"), ("7", "--inner-p-entry")] {
        let out = anycube(&["solve", "--size", size, "Rw Rw'", flag, "3"]);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains(flag));
    }
}

#[test]
fn hybrid_modes_validate_sizes_and_inputs_before_loading_the_network() {
    for mode in ["rapid", "deep"] {
        let small = anycube(&["solve", "--size", "3", "U", "--mode", mode]);
        assert!(!small.status.success());
        assert!(String::from_utf8_lossy(&small.stderr).contains("4x4x4"));
        for size in ["4", "5", "6", "7", "8", "20", "50", "64"] {
            let out = anycube(&["solve", "--size", size, "--mode", mode, "Rw Rw'"]);
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            assert_eq!(out.stdout, b"\n");
        }
        let missing = Command::new(env!("CARGO_BIN_EXE_anycube"))
            .args(["solve", "--size", "4", "Rw", "--mode", mode])
            .env("ANYCUBE_NEURAL", std::env::temp_dir().join("anycube-missing-model-test.bin"))
            .output()
            .unwrap();
        assert!(!missing.status.success() && missing.stdout.is_empty());
        assert!(String::from_utf8_lossy(&missing.stderr).contains("ANYCUBE_NEURAL"));
    }
}

#[test]
#[ignore = "needs native tables and the trained ANYCUBE_NEURAL checkpoint"]
fn hybrid_solves_from_both_moves_and_stickers() {
    for (n, mode, scramble) in [(4, "rapid", "Rw U Fw2"), (6, "deep", "3Uw2 Fw2 U' Rw2 3Fw2 B2 D")] {
        let state = facelets(n, scramble);
        for out in [
            anycube(&["solve", "--size", &n.to_string(), "--mode", mode, scramble]),
            anycube(&["solve", "--mode", mode, "--state", &state]),
        ] {
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let answer = String::from_utf8(out.stdout).unwrap();
            let after = facelets(n, &format!("{scramble} {}", answer.trim()));
            assert!(after.as_bytes().chunks(n * n).all(|face| face.iter().all(|&c| c == face[0])));
        }
    }
}
