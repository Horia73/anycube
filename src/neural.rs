//! Optional neural search shared by the final reduction of every native size.
//! Its budget is a beam width. Prefix moves already spent count at every step.
//! A prediction only orders moves. Every improvement must actually solve its root.
mod model;
use crate::c3::{C3, T3};
use crate::cube::{inv_move, inv_seq, skip_move};
use crate::two3::{Effort, Two3};
pub use model::installed;
use model::{model, Net, Workspace};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const RADIUS: usize = 5;
const MAX_PATH: usize = 24;
type Endings = HashMap<C3, u32>;

fn endings(t: &T3) -> &'static Endings {
    static TABLE: OnceLock<Endings> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Base 19, digits 1..18, so the smallest code is a shortest path.
        fn visit(t: &T3, map: &mut Endings, c: C3, code: u32, remaining: usize) {
            let best = map.entry(c).or_insert(code);
            *best = (*best).min(code);
            if remaining > 0 {
                for m in 0..18 {
                    if code == 0 || !skip_move((code % 19 - 1) as u8, m) {
                        visit(
                            t,
                            map,
                            c.mul(&t.moves[m as usize]),
                            19 * code + 1 + u32::from(m),
                            remaining - 1,
                        );
                    }
                }
            }
        }
        let mut map = HashMap::with_capacity(630_000);
        visit(t, &mut map, C3::identity(), 0, RADIUS);
        map
    })
}

/// Load the model and construct the short lookup once per worker.
pub fn prepare(t: &T3) -> Result<(), &'static str> {
    model()?;
    endings(t);
    Ok(())
}

#[derive(Clone, Copy)]
struct Path {
    root: usize,
    len: usize,
    moves: [u8; MAX_PATH],
    history: f32,
}

#[derive(Clone, Copy)]
struct Proposal {
    score: f32,
    parent: usize,
    turn: u8,
    history: f32,
}

struct Beam<'a> {
    t: &'a T3,
    net: &'a Net,
    close: &'a Endings,
    roots: &'a [(usize, C3)],
    order: Vec<usize>,
    width: usize,
    best: usize,
    winner: Option<(usize, Vec<u8>)>,
    evals: usize,
    work: Workspace,
    probes: Vec<(f32, C3, Path, bool)>,
}

impl Beam<'_> {
    fn accept(&mut self, p: Path, mut code: u32, inverse: bool) {
        let (prefix, cube) = self.roots[p.root];
        let mut moves = p.moves[..p.len].to_vec();
        while code != 0 {
            moves.push(inv_move((code % 19 - 1) as u8));
            code /= 19;
        }
        if prefix + moves.len() >= self.best {
            return;
        }
        if inverse {
            moves = inv_seq(&moves);
        }
        if moves
            .iter()
            .fold(cube, |x, &m| x.mul(&self.t.moves[m as usize]))
            == C3::identity()
        {
            self.best = prefix + moves.len();
            self.winner = Some((p.root, moves));
        }
    }

    // Change the first moves in either direction and try a fresh two-phase
    // search. This lets a reduction reach different domino subgroups.
    fn finish_probes(&mut self, two: &Two3) {
        self.probes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let count = if self.width <= 512 { 72 } else { 320 };
        let mut per_root = vec![0; self.roots.len()];
        let mut probes = Vec::new();
        for &(_, c, p, inverse) in &self.probes {
            if per_root[p.root] < 8 {
                per_root[p.root] += 1;
                probes.push((c, p, inverse));
                if probes.len() >= count {
                    break;
                }
            }
        }
        let best = probes
            .par_iter()
            .enumerate()
            .filter_map(|(i, &(c, p, inverse))| {
                let (prefix, x) = self.roots[p.root];
                let room = self.best.checked_sub(prefix + p.len + 1)?;
                let depth = if self.width <= 512 { 11 } else { 12 };
                let tail = two.solve_within(
                    self.t,
                    &c,
                    Effort {
                        depth: room.min(depth),
                        variants: 6,
                    },
                    room,
                )?;
                let mut turns = p.moves[..p.len].to_vec();
                turns.extend(tail);
                if inverse {
                    turns = inv_seq(&turns);
                }
                if turns
                    .iter()
                    .fold(x, |x, &m| x.mul(&self.t.moves[m as usize]))
                    != C3::identity()
                {
                    return None;
                }
                Some((prefix + turns.len(), i, p.root, turns))
            })
            .min_by_key(|r| (r.0, r.1));
        if let Some((total, _, root, moves)) = best {
            self.winner = Some((root, moves));
            self.best = total;
        }
    }

    fn search(&mut self, inverse: bool) {
        let mut seen = HashSet::with_capacity(self.width * 16);
        let mut states = Vec::new();
        let mut paths = Vec::new();
        let mut children = Vec::new();
        let mut links = Vec::new();
        let mut choices = Vec::new();
        let mut next = 0;
        let mut depth = self.roots[self.order[0]].0;
        while depth < self.best {
            // Different prefix lengths compete at equal total cost.
            while let Some(&root) = self.order.get(next) {
                let (paid, x) = self.roots[root];
                if paid != depth {
                    break;
                }
                next += 1;
                let x = if inverse { x.inverse() } else { x };
                if seen.insert(x) {
                    states.push(x);
                    paths.push(Path {
                        root,
                        len: 0,
                        moves: [0; MAX_PATH],
                        history: 0.,
                    });
                }
            }
            for (&x, &path) in states.iter().zip(&paths) {
                if let Some(&code) = self.close.get(&x) {
                    self.accept(path, code, inverse);
                }
            }
            if depth + RADIUS + 1 >= self.best || states.is_empty() {
                // A later root can still win directly, with an ending shorter than the radius.
                let Some(&k) = self.order.get(next) else {
                    break;
                };
                depth = self.roots[k].0;
                states.clear();
                paths.clear();
                continue;
            }
            choices.clear();
            self.evals += states.len();
            for (batch, cubes) in states.chunks(4096).enumerate() {
                let outputs = self.net.score(cubes, &mut self.work);
                for (j, row) in outputs.chunks_exact(19).enumerate() {
                    let parent = batch * 4096 + j;
                    let p = paths[parent];
                    if p.len >= MAX_PATH {
                        continue;
                    }
                    if (1..=6).contains(&p.len) {
                        let rating = depth as f32 + row[0] + 0.06 * p.history;
                        self.probes.push((rating, states[parent], p, inverse));
                    }
                    let logits = &row[1..];
                    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let normalizer = max + logits.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
                    for (m, &logit) in logits.iter().enumerate() {
                        let turn = m as u8;
                        if p.len > 0 && skip_move(p.moves[p.len - 1], turn) {
                            continue;
                        }
                        let history = 0.55 * p.history + normalizer - logit;
                        let score = row[0] + 0.28 * history;
                        choices.push(Proposal {
                            score,
                            parent,
                            turn,
                            history,
                        });
                    }
                }
            }
            let cmp = |a: &Proposal, b: &Proposal| a.score.total_cmp(&b.score);
            if choices.len() > self.width * 2 {
                choices.select_nth_unstable_by(self.width * 2, cmp);
                choices.truncate(self.width * 2);
            }
            choices.sort_unstable_by(cmp);
            children.clear();
            links.clear();
            for c in &choices {
                let x = states[c.parent].mul(&self.t.moves[c.turn as usize]);
                if seen.insert(x) {
                    let mut path = paths[c.parent];
                    path.moves[path.len] = c.turn;
                    path.len += 1;
                    path.history = c.history;
                    children.push(x);
                    links.push(path);
                    if children.len() == self.width {
                        break;
                    }
                }
            }
            std::mem::swap(&mut states, &mut children);
            std::mem::swap(&mut paths, &mut links);
            depth += 1;
        }
    }
}

pub(crate) fn refine(
    t: &T3,
    two: &Two3,
    roots: &[(usize, C3)],
    mut found: Vec<Vec<u8>>,
    width: usize,
) -> Vec<Vec<u8>> {
    if let Some((k, moves)) = improve(t, two, roots, &found, width) {
        found[k] = moves;
    }
    found
}

/// Try both directions, replacing a native finish only for a strict improvement.
/// Extra roots at the end of the list may have no native finish of their own.
pub(crate) fn improve(
    t: &T3,
    two: &Two3,
    roots: &[(usize, C3)],
    native: &[Vec<u8>],
    width: usize,
) -> Option<(usize, Vec<u8>)> {
    if width == 0 || native.is_empty() {
        return None;
    }
    let net = model().ok()?;
    let start = std::time::Instant::now();
    let before = roots
        .iter()
        .zip(native.iter())
        .map(|((n, _), v)| n + v.len())
        .min()
        .unwrap();
    let mut order: Vec<_> = (0..roots.len()).filter(|&k| roots[k].0 < before).collect();
    if order.is_empty() {
        return None;
    }
    order.sort_by_key(|&k| roots[k].0);
    let mut beam = Beam {
        t,
        net,
        close: endings(t),
        roots,
        order,
        width: width.min(4096),
        best: before,
        winner: None,
        evals: 0,
        work: Workspace::default(),
        probes: Vec::new(),
    };
    beam.search(true);
    beam.search(false);
    beam.finish_probes(two);
    if std::env::var_os("ANYCUBE_NEURAL_TRACE").is_some() {
        eprintln!(
            "neural roots={} width={} evals={} before={} after={} ms={:.2}",
            roots.len(),
            beam.width,
            beam.evals,
            before,
            beam.best,
            start.elapsed().as_secs_f64() * 1000.
        );
    }
    beam.winner
}
