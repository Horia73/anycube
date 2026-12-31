//! Observe real beam cuts and test one-step lookahead in a separate run.
use super::*;
use std::io::{BufWriter, Write};

#[test]
#[ignore = "requires cached tables and target/axis-pools/states20.txt"]
fn inspect_axis_choices() {
    capture(Staging::normal(), "pools.tsv", false)
}

#[test]
#[ignore = "requires cached tables and target/axis-pools/states20.txt"]
fn inspect_axis_choices_wide() {
    capture(
        Staging {
            fan: 64,
            ..Staging::normal()
        },
        "wide.tsv",
        false,
    )
}

#[test]
#[ignore = "requires cached tables and target/axis-pools/states20.txt"]
fn apply_axis_lookahead() {
    capture(
        Staging {
            fan: 64,
            ..Staging::normal()
        },
        "ahead.tsv",
        true,
    )
}

fn capture(p: Staging, file: &str, ahead: bool) {
    let dir = std::path::Path::new("target/axis-pools");
    let starts = std::fs::read_to_string(dir.join("states20.txt")).unwrap();
    let mut output = BufWriter::new(std::fs::File::create(dir.join(file)).unwrap());
    let mut verified =
        BufWriter::new(std::fs::File::create(dir.join(format!("staged-{file}"))).unwrap());
    let g = Geometry::new(20);
    let solver = SolverN::load();
    let stage = &solver.six.outer.stage;
    let (x, t) = (&solver.orbits5[0], &solver.orbits5[1]);
    writeln!(
        output,
        "case\tpass\tdepth\tid\tcost\tkept\tfuture\tfacelets"
    )
    .unwrap();
    for (i, start) in starts.lines().enumerate() {
        let f = g.from_string(start).unwrap();
        crate::api::check::validate(g.n, &f).unwrap();
        let mut forks = 0;
        let mut reported = Vec::new();
        let paths = solver
            .stage_observed(&g, &f, false, &p, 0, |pass, step, pool| {
                let Step::Faces(layers, depths) = step else {
                    return;
                };
                let lengths: Vec<usize> = pool
                    .par_iter()
                    .map(|c| {
                        let sub = g.sub_facelets(&c.f, layers);
                        if pass == 0 {
                            stage.phase_a(mask(x, &sub, 1), mask(t, &sub, 1), 0, 1, None)[0].len()
                        } else {
                            let (a, b) = (mask(x, &sub, 0), mask(t, &sub, 0));
                            stage
                                .phase_b(a, b, false)
                                .len()
                                .min(stage.phase_b(a, b, true).len())
                        }
                    })
                    .collect();
                for (j, (c, length)) in pool.iter().zip(&lengths).enumerate() {
                    writeln!(
                        output,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        i + 1,
                        pass,
                        depths[1],
                        j,
                        c.moves.len(),
                        u8::from(j < p.width),
                        length,
                        g.to_string(&c.f)
                    )
                    .unwrap();
                }
                if ahead && pool.len() > p.width {
                    // For a fixed retained width favour the shortest total
                    // through the next face step. Keep native order on ties.
                    let mut order: Vec<_> = (0..pool.len()).collect();
                    order.sort_by_key(|&j| pool[j].moves.len() + lengths[j]);
                    let reordered: Vec<_> = order.iter().map(|&j| pool[j].clone()).collect();
                    pool.clone_from_slice(&reordered);
                    reported.push(pool[0].moves.len() + lengths[order[0]]);
                } else {
                    reported.push(
                        pool.iter()
                            .zip(&lengths)
                            .take(p.width)
                            .map(|(c, d)| c.moves.len() + d)
                            .min()
                            .unwrap(),
                    );
                }
                forks += 1;
            })
            .unwrap();
        assert_eq!(forks, 15);
        assert!(reported.into_iter().all(|length| length <= paths[0].len()));
        for path in &paths {
            let mut end = f.clone();
            g.apply_seq(&mut end, path);
            assert!(is_staged(&g, &end));
        }
        let word = paths[0]
            .iter()
            .map(|&m| g.move_name(m))
            .collect::<Vec<_>>()
            .join(" ");
        writeln!(
            verified,
            "{}\t{}\t{}\t{}",
            i + 1,
            paths[0].len(),
            start,
            word
        )
        .unwrap();
        verified.flush().unwrap();
        output.flush().unwrap();
        eprintln!(
            "input {} reached axis goal in {} moves",
            i + 1,
            paths[0].len()
        );
    }
}
