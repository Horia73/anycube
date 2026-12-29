//! Resident CPU 4x4 worker. A request is only a scramble or
//! 96 facelets. No reference words are used by any search path.
mod beam;
mod direct;
mod index;

mod model;

use anycube::{
    c3::C3,
    cube::{format_moves, parse_moves, Cube},
    opt3::{Opt3, Outcome},
    solver::{Params, Solver},
    two3::Effort,
};
struct Reduction {
    path: Vec<u8>,
    state: C3,
}
use rayon::prelude::*;
use serde_json::json;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering::Relaxed};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

const MAX_ROOTS: usize = 12500;
const BEAM_ROOTS: usize = 4096;

fn finish(
    s: &Solver,
    roots: &[Reduction],
    mut best: Vec<u8>,
    deadline: Instant,
    publish: impl Fn(&[u8]) + Sync,
) -> Vec<u8> {
    let limit = AtomicUsize::new(best.len());
    let opt = Opt3::new(&s.t3, &s.big2);
    // A shallow pass protects breadth. Spend exact-search nodes only
    // on highly ranked positions, then deepen until the common deadline.
    for (k, count) in [
        (10, roots.len()),
        (11, roots.len()),
        (0, 48),
        (12, roots.len()),
        (13, 64),
    ] {
        if Instant::now() >= deadline {
            break;
        }
        let next = AtomicUsize::new(0);
        let found = (0..count.min(roots.len()))
            .into_par_iter()
            .filter_map(|_| {
                if Instant::now() >= deadline {
                    return None;
                }
                // Rayon may steal from the end of a range. Issue work in
                // predicted order even when only part of a pass will fit.
                let r = &roots[next.fetch_add(1, Relaxed)];
                let room = limit.load(Relaxed).checked_sub(1 + r.path.len())?;
                let suffix = if k == 0 {
                    match opt.solve(
                        &opt.prepare(&r.state),
                        0,
                        room.min(16),
                        &AtomicI64::new(32000),
                    ) {
                        Outcome::Solved(w) => w,
                        _ => return None,
                    }
                } else {
                    s.two.solve_within(
                        &s.t3,
                        &r.state,
                        Effort {
                            depth: k,
                            variants: 6,
                        },
                        room,
                    )?
                };
                let mut path = r.path.clone();
                path.extend(&suffix);
                if limit.fetch_min(path.len(), Relaxed) > path.len() {
                    publish(&path);
                }
                Some(path)
            })
            .min_by_key(|x| x.len());
        if let Some(word) = found {
            best = word;
        }
    }
    best
}

fn ranked(net: &model::Model, roots: Vec<Reduction>, deadline: Instant) -> Vec<Reduction> {
    let mut scores = Vec::with_capacity(2 * roots.len());
    for block in roots.chunks(512) {
        if Instant::now() >= deadline {
            return Vec::new();
        }
        scores.extend(net.values(block));
    }
    let mut rows: Vec<_> = roots
        .into_iter()
        .zip(scores.as_chunks::<2>().0)
        .map(|(r, v)| {
            // Include cost already paid, with a discount to retain late reductions.
            let score = r.path.len() as f32 * 0.52 + (v[0] + v[1]) * 0.5;
            (score, r)
        })
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    rows.into_iter().map(|(_, r)| r).collect()
}

fn parse(line: &str) -> Result<Cube, String> {
    let line = line.trim();
    if line.len() == 96 && line.bytes().all(|b| b"URFDLB".contains(&b)) {
        let c = Cube::from_facelets(line)?;
        c.validate()?;
        Ok(c)
    } else {
        Ok(Cube::from_moves(&parse_moves(line)?))
    }
}

fn reduction(mut c: Cube, path: Vec<u8>) -> Option<Reduction> {
    c.apply_seq(&path);
    let state = C3::from_cube(&c.with_home_centres()?)?;
    Some(Reduction { path, state })
}

struct Worker {
    s: Solver,
    net: model::Model,
    ball: beam::Ball,
    aux: rayon::ThreadPool,
}
#[derive(Clone, Copy, Default)]
struct Report {
    roots: usize,
    generation: f64,
    ranking: f64,
    bounded: Option<usize>,
    neural: Option<usize>,
    fallback: bool,
}
impl Worker {
    fn new(path: &Path) -> Result<Self, String> {
        let net = model::Model::load(path)?;
        if net.is_full() {
            return Err("hybrid mode requires the outer model".into());
        }
        let ball = beam::Ball::new();
        let aux = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .map_err(|e| e.to_string())?;
        let s = Solver::new();
        s.two.warm();
        // Warm up the matrix kernels and the generated native tables on
        // an unrelated position before accepting requests.
        let warm = parse("R F Rw U F' D2 Uw2 Rw' Lw R' B' D Lw2 Fw Dw' R' F Rw U B Fw' U Dw2 Rw'")?;
        {
            let _ = s.prefixes_through(
                &warm,
                &Params {
                    joint_nodes: 9_000_000,
                    ..Params::default()
                },
                24,
            )?;
        }
        let _ = net.eval(&[C3::identity(); 64]);
        Ok(Self { s, net, ball, aux })
    }
    fn solve(
        &self,
        c: Cube,
        t: Instant,
        report: &mut Report,
        tx: &mpsc::Sender<Event>,
    ) -> Result<Vec<u8>, String> {
        let deadline = t + Duration::from_millis(3460);
        if c.is_solved() {
            return Ok(vec![]);
        }
        for m in 0..36 {
            let mut x = c;
            x.apply(m);
            if x.is_solved() {
                return Ok(vec![m]);
            }
        }
        let mut roots = if let Some(row) = reduction(c, vec![]) {
            vec![row]
        } else {
            let p = Params {
                n2: 100000,
                k3: 100000,
                joint_nodes: 48_000_000,
                n3: 100_000,
                time_limit_ms: 2280,
                ..Params::default()
            };
            self.s
                .prefixes_through(&c, &p, 26)?
                .into_iter()
                .take(MAX_ROOTS)
                .filter_map(|path| reduction(c, path))
                .collect()
        };
        report.generation = t.elapsed().as_secs_f64();
        if roots.is_empty() {
            report.fallback = true;
            return self
                .s
                .solve(
                    &c,
                    &Params {
                        time_limit_ms: 1100,
                        ..Params::fast()
                    },
                )
                .map(|s| s.moves);
        }
        roots.truncate(MAX_ROOTS);
        report.roots = roots.len();
        let solver = &self.s;
        // Publish a verified incumbent before the neural batches. Slow
        // processors can finish a batch after the response deadline.
        let mut initial = roots[0].path.clone();
        initial.extend(solver.two.solve(&solver.t3, &roots[0].state, Effort::FAST));
        let _ = tx.send(Event::Progress(initial.clone(), *report));
        let roots = ranked(&self.net, roots, deadline);
        if roots.is_empty() {
            return Ok(initial);
        }
        report.ranking = t.elapsed().as_secs_f64() - report.generation;
        let publish = |path: &[u8]| {
            let _ = tx.send(Event::Progress(path.to_vec(), *report));
        };
        let beam = beam::Beam {
            net: &self.net,
            ball: &self.ball,
            width: 4096,
        };
        let (other, neural) = std::thread::scope(|scope| {
            let worker = scope.spawn(|| finish(solver, &roots, initial, deadline, publish));
            let mut best = None;
            let selected = &roots[..roots.len().min(BEAM_ROOTS)];
            for rev in [true, false] {
                let limit = best
                    .as_ref()
                    .map_or(41, |x: &Vec<u8>| x.len().saturating_sub(1));
                if let Some(path) = self
                    .aux
                    .install(|| beam.solve(selected, rev, limit, deadline))
                {
                    publish(&path);
                    best = Some(path);
                }
            }
            (worker.join().expect("native finish"), best)
        });
        report.bounded = Some(other.len());
        report.neural = neural.as_ref().map(Vec::len);
        Ok(neural.filter(|x| x.len() < other.len()).unwrap_or(other))
    }
    fn handle(self: &Arc<Self>, line: &str, index: usize) -> Result<serde_json::Value, String> {
        let t = Instant::now();
        let c = parse(line)?;
        let (tx, rx) = mpsc::channel();
        let worker = Arc::clone(self);
        std::thread::spawn(move || {
            let mut report = Report::default();
            let result = worker.solve(c, t, &mut report, &tx);
            let _ = tx.send(Event::Done(result, report));
        });
        let (result, report, early) = receive(c, rx, t + Duration::from_millis(3720))?;
        Ok(json!({
            "case":index, "scramble":line, "solution":format_moves(&result),
            "moves":result.len(), "seconds":t.elapsed().as_secs_f64(),
            "roots":report.roots,"generation":report.generation,
            "ranking":report.ranking,"bounded":report.bounded,
            "neural":report.neural,"fallback":report.fallback,"returned_early":early
        }))
    }
}

enum Event {
    Progress(Vec<u8>, Report),
    Done(Result<Vec<u8>, String>, Report),
}

// Never wait for an in-flight batch once the response time is up and
// a verified answer is available. If no valid answer exists yet, wait
// explicitly and include that overrun in the caller's measurement.
fn receive(
    c: Cube,
    rx: mpsc::Receiver<Event>,
    until: Instant,
) -> Result<(Vec<u8>, Report, bool), String> {
    let mut best: Option<(Vec<u8>, Report)> = None;
    loop {
        let remaining = until.saturating_duration_since(Instant::now());
        let next = if let Some((word, report)) = &best {
            match rx.recv_timeout(remaining) {
                Ok(event) => event,
                Err(_) => return Ok((word.clone(), *report, true)),
            }
        } else {
            rx.recv().map_err(|_| "search disconnected")?
        };
        let (word, report, done) = match next {
            Event::Progress(word, report) => (word, report, false),
            Event::Done(word, report) => (word?, report, true),
        };
        let mut end = c;
        end.apply_seq(&word);
        if !end.is_solved() {
            return Err("physical replay failed".into());
        }
        if done {
            return Ok((word, report, false));
        }
        if best.as_ref().is_none_or(|(w, _)| word.len() < w.len()) {
            best = Some((word, report));
        }
    }
}

const HELP: &str = "cube444 [--direct] [--model FILE] [--scramble MOVES] [--predict]
  Default     Hybrid solver with the full outer checkpoint and native tables.
  --direct    Full 96-sticker neural search, without reduction or table files.
  --width N   Beam width for --direct (default 1024, range 1..65536).
  --ms N      Optional time budget for --direct, checked between layers.
  --predict   Output all 28 network scores on the supplied sticker state.
  --model     Override models/outer.c4m or models/full.c4m next to the executable.
  --scramble  Solve one quoted scramble or 96 URFDLB facelets, then exit.
With no scramble argument, enter one position per line. Type quit to exit.
Set ANYCUBE_TABLES to the directory for hybrid tables (default tables/).";

enum Mode {
    Hybrid(Arc<Worker>),
    Direct(Box<direct::Direct>, model::Model, usize, Option<Duration>),
    Predict(model::Model),
}
impl Mode {
    fn handle(&mut self, line: &str, index: usize) -> Result<serde_json::Value, String> {
        let t = Instant::now();
        match self {
            Mode::Hybrid(worker) => worker.handle(line, index),
            Mode::Predict(net) => {
                let state = model::stickers(&parse(line)?);
                let output = net.predict(&[state])[0];
                Ok(json!({"case":index,"output":output}))
            }
            Mode::Direct(d, net, width, budget) => {
                let mut c = parse(line)?;
                let path = d.solve(net, c, *width, budget.map(|b| t + b));
                if let Some(word) = &path {
                    c.apply_seq(word);
                    if !c.is_solved() {
                        return Err("direct replay failed".into());
                    }
                }
                Ok(
                    json!({"case":index,"scramble":line,"solution":path.as_deref().map(format_moves),"moves":path.as_ref().map(Vec::len),"seconds":t.elapsed().as_secs_f64()}),
                )
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut full, mut predict) = (false, false);
    let (mut path, mut scramble, mut ms, mut size) = (None, None, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--direct" => full = true,
            "--predict" => predict = true,
            "--width" => size = Some(args.next().ok_or("missing width")?.parse::<usize>()?),
            "--ms" => ms = Some(args.next().ok_or("missing milliseconds")?.parse::<u32>()?),
            "--model" => path = Some(PathBuf::from(args.next().ok_or("missing model")?)),
            "--scramble" => scramble = Some(args.next().ok_or("missing scramble")?),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {a}\n{HELP}").into()),
        }
    }
    let width = size.unwrap_or(1024);
    if !(1..=65536).contains(&width)
        || ms == Some(0)
        || ((size.is_some() || ms.is_some()) && (!full || predict))
    {
        return Err(HELP.into());
    }
    let file = if full { "full.c4m" } else { "outer.c4m" };
    let exe = std::env::current_exe()?;
    let path = path.unwrap_or_else(|| exe.with_file_name("models").join(file));
    // A portable bundle carries its tables beside the executable. Prefer
    // an explicit path and keep the normal working-directory default for
    // standalone builds. This runs before any worker threads are started.
    let tables = exe.with_file_name("tables");
    if !full
        && !predict
        && tables.is_dir()
        && std::env::var_os("ANYCUBE_TABLES").is_none()
        && std::env::var_os("CUBE444_TABLES").is_none()
    {
        std::env::set_var("ANYCUBE_TABLES", tables);
    }
    let t = Instant::now();
    let mut mode = if predict {
        Mode::Predict(model::Model::load(&path)?)
    } else if full {
        let net = model::Model::load(&path)?;
        if !net.is_full() {
            return Err("--direct needs a full-cube model".into());
        }
        Mode::Direct(
            Box::new(direct::Direct::new()),
            net,
            width,
            ms.map(|n| Duration::from_millis(n.into())),
        )
    } else {
        Mode::Hybrid(Arc::new(Worker::new(&path)?))
    };
    eprintln!("ready {:.3}", t.elapsed().as_secs_f64());
    if let Some(s) = scramble {
        println!("{}", mode.handle(&s, 1)?);
        return Ok(());
    }
    let mut out = std::io::stdout().lock();
    let interactive = std::io::stdin().is_terminal() && !predict;
    if interactive {
        eprintln!("Enter a scramble or 96 facelets. Type quit to exit.");
    }
    for (i, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line?;
        if line.trim() == "quit" {
            break;
        }
        let result = mode
            .handle(&line, i + 1)
            .unwrap_or_else(|e| json!({"case":i+1,"error":e}));
        if !interactive {
            writeln!(out, "{result}")?;
        } else if let Some(error) = result["error"].as_str() {
            writeln!(out, "Invalid request. {error}")?;
        } else if let Some(solution) = result["solution"].as_str() {
            let elapsed = result["seconds"].as_f64().unwrap_or_default();
            writeln!(out, "{} moves in {elapsed:.3} s", result["moves"])?;
            if !solution.is_empty() {
                writeln!(out, "{solution}")?;
            }
        } else {
            writeln!(out, "No solution in this search. Try the hybrid solver.")?;
        }
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_valid_reduction_can_be_ranked() {
        let c = parse("U Rw D Fw").unwrap();
        assert!(reduction(c, vec![]).is_none());
        let r = reduction(c, parse_moves("Fw' D' Rw'").unwrap()).unwrap();
        assert_eq!(r.state, C3::from_cube(&parse("U").unwrap()).unwrap());
        assert_eq!(parse(&c.to_facelets()).unwrap(), c);
        assert!(parse(&"U".repeat(96)).is_err());
        assert!(parse("Qw").is_err());
    }
    #[test]
    fn release_shortest_verified_word_when_search_is_still_outstanding() {
        let c = parse("Rw").unwrap();
        let (tx, rx) = mpsc::channel();
        for path in ["U U' Rw'", "Rw'", "U2 U2 Rw'"] {
            tx.send(Event::Progress(
                parse_moves(path).unwrap(),
                Report::default(),
            ))
            .unwrap();
        }
        let (word, _, early) = receive(c, rx, Instant::now()).unwrap();
        assert!(early);
        assert_eq!(word, parse_moves("Rw'").unwrap());
        drop(tx);
    }

    #[test]
    fn never_release_an_unverified_intermediate_answer() {
        let (tx, rx) = mpsc::channel();
        tx.send(Event::Progress(vec![], Report::default())).unwrap();
        assert!(receive(parse("Rw").unwrap(), rx, Instant::now()).is_err());
    }

    #[test]
    fn reject_malformed_model_before_search() {
        assert!(model::Model::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("Cargo.toml")
                .as_path()
        )
        .is_err());
    }
}
