//! Experimental 4x4 ranking before pairing. The regular solver doesn't call this module.
use super::{P2Cand, Params, Solver, Variant};
use crate::c3::C3;
use crate::cube::{skip_move, tables, Cube};
use crate::tables::{
    ct3_mask, ct3_parity, p3_flips_parity, sigma_move, sigma_of, sigma_rank, Tabs, P3_MOVES,
};
use crate::two3::Effort;
use rayon::prelude::*;
use std::io::Write;
use std::time::{Duration, Instant};

const N: usize = 64;

/// Use the original distance tests during the control arm only.
pub fn without_index<R>(s: &mut Solver, run: impl FnOnce(&Solver) -> R) -> R {
    let links = s.links.take();
    let result = run(s);
    s.links = links;
    result
}

struct Stage {
    rows: Vec<P2Cand>,
    variants: Vec<Variant>,
}

fn stage(s: &Solver, cube: &Cube, nodes: i64, deadline: Option<Instant>) -> Result<Stage, String> {
    cube.validate()?;
    let variants: Vec<_> = s
        .variant_cubes(cube)
        .into_iter()
        .map(|(cube, frame)| Variant { cube, frame })
        .collect();
    let params = Params {
        joint_nodes: nodes,
        n2: if nodes <= 30_000_000 { 10000 } else { 48000 },
        ..Params::default()
    };
    let (mut rows, _) = s.joint_endpoints(&variants, &params, deadline)?;
    if rows.is_empty() {
        return Err("no staged positions".into());
    }
    rows.sort_by_key(|r| r.value);
    Ok(Stage { rows, variants })
}

#[derive(Clone, Copy)]
struct Coord {
    wings: [u8; 12],
    mask: u32,
    parity: u8,
}

impl Coord {
    fn new(c: &Cube) -> Self {
        Self {
            wings: sigma_of(c),
            mask: ct3_mask(c),
            parity: ct3_parity(c),
        }
    }
    fn child(&self, t: &Tabs, k: usize) -> Self {
        let m = P3_MOVES[k];
        Self {
            wings: sigma_move(&t.pl[k], &t.phinv[k], &self.wings),
            mask: t.bp.apply(m, self.mask),
            parity: self.parity ^ u8::from(p3_flips_parity(m)),
        }
    }
    fn depths(&self, t: &Tabs) -> (u8, u8) {
        (
            t.ct3[t.ct3_index(self.mask, self.parity)],
            t.sigma[sigma_rank(&self.wings)],
        )
    }
}

fn last(r: &P2Cand) -> u8 {
    r.moves.last().copied().unwrap_or(255)
}

// Histograms measure whether the two independent distance tables can descend together.
// They never use completed phase-three paths or information about the final solution.
fn features(t: &Tabs, r: &P2Cand) -> [u16; N] {
    let root = Coord::new(&r.cube);
    let (dc, ds) = root.depths(t);
    let mut a = [0u16; N];
    a[..5].copy_from_slice(&[
        0,
        dc as u16,
        ds as u16,
        root.parity as u16,
        dc.abs_diff(ds) as u16,
    ]);
    let mut seen = 0;
    for start in 0..12 {
        if (seen >> start) & 1 != 0 {
            continue;
        }
        let mut j = start;
        let mut len = 0;
        while (seen >> j) & 1 == 0 {
            seen |= 1 << j;
            j = root.wings[j] as usize;
            len += 1;
        }
        a[4 + len] += 1;
    }
    for i in 0..3 {
        let v = (root.mask >> (8 * i)) & 255;
        let count = (v & 15).count_ones();
        a[17 + i] = count.min(4 - count) as u16;
        a[20 + i] = (v & (v >> 4)).count_ones() as u16;
    }
    for (k, &m) in P3_MOVES.iter().enumerate() {
        if last(r) / 3 == m / 3 {
            continue;
        }
        let x = root.child(t, k);
        let (c, d) = x.depths(t);
        let j = 3 * usize::from(c + 1 - dc) + usize::from(d + 1 - ds);
        a[23 + j] += 1;
        if m >= 18 {
            a[32 + j.min(6)] += 1;
        }
        for (kk, &mm) in P3_MOVES.iter().enumerate() {
            if skip_move(m, mm) {
                continue;
            }
            let (cc, dd) = x.child(t, kk).depths(t);
            a[39 + 5 * usize::from(cc + 2 - dc) + usize::from(dd + 2 - ds)] += 1;
        }
    }
    a
}

fn paths(s: &Solver, r: &P2Cand, d: u8, limit: usize) -> Vec<(usize, Vec<u8>)> {
    let x = Coord::new(&r.cube);
    let mut out = Vec::new();
    s.dfs3(
        &x.wings,
        x.mask,
        x.parity,
        d as usize,
        last(r),
        0,
        &mut [0; 64],
        0,
        &mut out,
        limit,
    );
    out
}

fn reduce(r: &P2Cand, path: &[u8]) -> C3 {
    let mut cube = r.cube;
    cube.apply_seq(path);
    C3::from_cube(&cube.with_home_centres().expect("unreduced centres")).expect("unpaired edges")
}

/// One source cube per call. Record the observed yield at each depth as well as the features.
pub fn collect(
    s: &Solver,
    cube: &Cube,
    case: usize,
    nodes: i64,
    cap: usize,
    out: &mut dyn Write,
) -> Result<(usize, usize, usize), String> {
    if case > u16::MAX as usize {
        return Err("too many training cubes".into());
    }
    if nodes <= 0 || cap == 0 {
        return Err("positive node and sample counts required".into());
    }
    let stage = stage(s, cube, nodes, None)?;
    let stride = stage.rows.len().div_ceil(cap);
    let samples: Vec<_> = stage
        .rows
        .par_iter()
        .enumerate()
        .filter(|(i, _)| i % stride == case % stride)
        .map(|(_, r)| {
            let mut rows = Vec::new();
            let mut f = features(&s.tabs, r);
            for d in (r.value - r.len12).max(9)..=13 {
                f[0] = d as u16;
                let ways = paths(s, r, d, 128);
                let mut unique = std::collections::HashSet::new();
                let mut near = 0;
                for (_, p) in &ways {
                    let end = reduce(r, p);
                    if unique.insert(end) && s.two.domino_distance(&s.t3, &end, 8).is_some() {
                        near += 1;
                    }
                }
                rows.push((r.len12, unique.len(), near, f));
            }
            rows
        })
        .collect();
    let mut count = 0;
    let mut reductions = 0;
    for row in samples.iter().flatten() {
        let mut bytes = Vec::with_capacity(2 * (4 + N));
        for v in [case as u16, row.0 as u16, row.1 as u16, row.2 as u16]
            .into_iter()
            .chain(row.3)
        {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        out.write_all(&bytes).map_err(|e| e.to_string())?;
        count += 1;
        reductions += row.1;
    }
    Ok((samples.len(), count, reductions))
}

// Export order is fixed by ml/direct444/early_train.py.
pub struct Ranker(Vec<f32>);

impl Ranker {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let count = 2 * N + 64 * (N + 1) + 32 * 65 + 3 * 33;
        if bytes.len() != 4 + count * 4 || !bytes.starts_with(b"ACR1") {
            return Err("invalid early network".into());
        }
        let data: Vec<_> = bytes[4..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&p| f32::from_le_bytes(p))
            .collect();
        if data.iter().any(|v| !v.is_finite()) {
            return Err("invalid early parameter".into());
        }
        Ok(Self(data))
    }

    pub fn logits(&self, f: &[u16; N]) -> [f32; 3] {
        let (mean, rest) = self.0.split_at(N);
        let (scale, mut rest) = rest.split_at(N);
        let x: [f32; N] = std::array::from_fn(|i| (f[i] as f32 - mean[i]) * scale[i]);
        let a: [f32; 64] = layer(&mut rest, &x, true);
        let b: [f32; 32] = layer(&mut rest, &a, true);
        layer(&mut rest, &b, false)
    }
}

fn layer<const A: usize, const B: usize>(w: &mut &[f32], x: &[f32; A], relu: bool) -> [f32; B] {
    let (a, t) = w.split_at(A * B);
    let (bias, rest) = t.split_at(B);
    *w = rest;
    std::array::from_fn(|j| {
        let p = &a[j * A..(j + 1) * A];
        let mut sum = [0.0; 8];
        for i in 0..A {
            sum[i % 8] += p[i] * x[i];
        }
        let out = bias[j] + sum.iter().sum::<f32>();
        if relu {
            out.max(0.0)
        } else {
            out
        }
    })
}

/// Per-cube soft limits. Staging also has a deterministic node cap.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub nodes: i64,
    pub staging_ms: u64,
    pub pairing_ms: u64,
    pub finish_ms: u64,
    /// Also interrupt individual finish searches, including a long last batch.
    pub interruptible: bool,
    pub shortlist: usize,
    pub price: f32,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            nodes: 250_000_000,
            staging_ms: 1650,
            pairing_ms: 680,
            finish_ms: 980,
            interruptible: true,
            shortlist: 4096,
            price: 1.9,
        }
    }
}

pub struct Trial {
    pub moves: Vec<u8>,
    pub prefix: usize,
    pub paid: usize,
    pub staged: usize,
    pub branches: usize,
    pub productive: usize,
    pub roots: usize,
    pub late: usize,
    pub checked: usize,
    pub times: [f64; 4],
}

struct Branch {
    idx: usize,
    depth: u8,
    priority: f32,
}

fn branches(s: &Solver, st: &Stage, model: Option<&Ranker>, price: f32) -> Vec<Branch> {
    let mut list: Vec<_> = st
        .rows
        .par_iter()
        .enumerate()
        .flat_map_iter(|(idx, r)| {
            let mut f = model.map(|_| features(&s.tabs, r));
            ((r.value - r.len12)..=13).map(move |d| {
                let length = f32::from(r.len12 + d);
                let priority = if let (Some(net), Some(a)) = (model, f.as_mut()) {
                    a[0] = u16::from(d.max(9));
                    let [hit, yield16, near] = net.logits(a);
                    let prob = |z: f32| 1.0 / (1.0 + (-z).exp());
                    let gain = (prob(hit) + 8.0 * prob(yield16) + 2.0 * prob(near)).max(1e-8);
                    // One additional stage turn costs both a longer search and a tighter finish.
                    let mut affordable = 0;
                    for k in 0..25 {
                        if usize::from(a[1]) + k / 5 <= d as usize
                            && usize::from(a[2]) + k % 5 <= d as usize
                        {
                            affordable += usize::from(a[39 + k]);
                        }
                    }
                    // Adjust for the branching factor after both table lookups.
                    let cost = 0.52 * (1.0 + affordable as f32).ln();
                    if d < 10 {
                        -100.0 + length
                    } else {
                        price * (length - 25.0) + 1.9 * (f32::from(d) - 12.0) + cost - gain.ln()
                    }
                } else {
                    length
                };
                Branch {
                    idx,
                    depth: d,
                    priority,
                }
            })
        })
        .collect();
    list.sort_by(|a, b| a.priority.total_cmp(&b.priority).then(a.idx.cmp(&b.idx)));
    list
}

struct Root {
    idx: usize,
    path: Vec<u8>,
    end: C3,
    paid: usize,
}

fn collect_roots(
    s: &Solver,
    st: &Stage,
    jobs: &[Branch],
    start: Instant,
    budget: Budget,
) -> (Vec<Root>, usize, usize) {
    let mut seen = std::collections::HashMap::<C3, usize>::new();
    let mut roots: Vec<Root> = Vec::new();
    let mut scanned = 0;
    let mut hits = 0;
    for chunk in jobs.chunks(64) {
        if !roots.is_empty()
            && (start.elapsed() >= Duration::from_millis(budget.pairing_ms)
                || roots.len() >= budget.shortlist)
        {
            break;
        }
        let found: Vec<_> = chunk
            .par_iter()
            .map(|j| {
                let r = &st.rows[j.idx];
                paths(s, r, j.depth, 128)
                    .into_iter()
                    .map(|(_, path)| {
                        let end = reduce(r, &path);
                        Root {
                            idx: j.idx,
                            paid: r.moves.len() + path.len(),
                            path,
                            end,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        scanned += chunk.len();
        for row in found {
            hits += usize::from(!row.is_empty());
            for candidate in row {
                let i = *seen.entry(candidate.end).or_insert(roots.len());
                if i == roots.len() {
                    roots.push(candidate);
                } else if candidate.paid < roots[i].paid {
                    roots[i] = candidate;
                }
            }
        }
    }
    (roots, scanned, hits)
}

fn order(s: &Solver, roots: &[Root], limit: usize) -> Result<Vec<usize>, String> {
    let distances: Vec<_> = roots
        .par_iter()
        .map(|r| s.two.domino_distance(&s.t3, &r.end, 10).unwrap_or(11))
        .collect();
    let mut ids: Vec<_> = (0..roots.len()).collect();
    ids.sort_by_key(|&i| (roots[i].paid, distances[i]));
    ids.truncate(limit);
    let cubes: Vec<_> = ids
        .iter()
        .map(|&i| (roots[i].paid, roots[i].end, distances[i]))
        .collect();
    let scores = crate::neural::rank_reductions(&cubes)?;
    let mut ranked: Vec<_> = ids.into_iter().zip(scores).collect();
    ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(ranked.into_iter().map(|x| x.0).collect())
}

/// When the cap increases, search only the newly opened first-phase lengths.
fn finish(s: &Solver, roots: &[Root], order: &[usize], budget: Budget) -> (usize, Vec<u8>, usize) {
    use crate::opt3::{Opt3, Outcome};
    use std::sync::atomic::AtomicI64;
    let start = Instant::now();
    let time = Duration::from_millis(budget.finish_ms);
    let until = if budget.interruptible {
        start.checked_add(time)
    } else {
        None
    };
    let k = order[0];
    let effort = Effort {
        depth: 10,
        variants: 6,
    };
    let word = match until {
        None => s.two.solve(&s.t3, &roots[k].end, effort),
        Some(end) => s.two.solve_until(&s.t3, &roots[k].end, effort, end).0,
    };
    let mut best = (roots[k].paid + word.len(), k, word);
    let mut checked = 1;
    let mut done = vec![0; roots.len()];
    done[k] = 11;
    let count = budget.finish_ms.min(10_000) as usize;
    let debug = std::env::var_os("ANYCUBE_DEBUG").is_some();
    let scan = count >= 650;
    let stages = [
        (10, count.saturating_mul(3).clamp(128, 3000), 64, 0.14),
        (11, (count / 2).clamp(64, 1000), 36, 0.33),
        (12, (count / 9).clamp(12, 144), 12, 0.55),
        (
            13,
            if scan { 24 } else { 64 },
            6,
            if scan { 0.72 } else { 1.0 },
        ),
    ];
    for (depth, limit, batch, fraction) in stages {
        let then = Instant::now();
        let mut n = 0;
        for block in order[..limit.min(order.len())].chunks(batch) {
            if start.elapsed() >= time.mul_f64(fraction) {
                break;
            }
            // Wait for this batch to complete, then tighten the cap for all workers.
            let win = block
                .par_iter()
                .filter_map(|&i| {
                    let r = &roots[i];
                    let room = best.0.checked_sub(r.paid + 1)?;
                    if done[i] > depth.min(room) {
                        return None;
                    }
                    let tail = s
                        .two
                        .solve_layer(&s.t3, &r.end, done[i], depth, room, until)?;
                    Some((r.paid + tail.len(), i, tail))
                })
                .min_by_key(|x| (x.0, x.1));
            if let Some(hit) = win {
                best = hit;
            }
            for &i in block {
                if done[i] <= depth {
                    checked += 1;
                    n += 1;
                }
                done[i] = depth + 1;
            }
        }
        if debug {
            eprintln!(
                "d{depth} {n} {:.1}ms best {} paid {} ",
                then.elapsed().as_secs_f64() * 1000.,
                best.0,
                roots[best.1].paid
            );
        }
    }
    if scan {
        let opt = Opt3::new(&s.t3, &s.big2);
        let budget = AtomicI64::new(i64::MAX);
        let then = Instant::now();
        let mut n = 0;
        for block in order.chunks(24) {
            if start.elapsed() >= time {
                break;
            }
            let win = block
                .par_iter()
                .filter_map(|&i| {
                    let r = &roots[i];
                    let room = best.0.checked_sub(r.paid + 1)?.min(14);
                    let x = opt.prepare(&r.end);
                    if let Outcome::Solved(w) = opt.solve_before(&x, 0, room, &budget, until) {
                        Some((r.paid + w.len(), i, w))
                    } else {
                        None
                    }
                })
                .min_by_key(|x| (x.0, x.1));
            if let Some(hit) = win {
                best = hit;
            }
            checked += block.len();
            n += block.len();
        }
        if debug {
            eprintln!(
                "opt {n} {:.1}ms best {} paid {} ",
                then.elapsed().as_secs_f64() * 1000.,
                best.0,
                roots[best.1].paid
            );
        }
    }
    (best.1, best.2, checked)
}

/// A wall-clock pilot. Always let at least one branch reach a full finish.
pub fn solve(
    s: &Solver,
    cube: &Cube,
    model: Option<&Ranker>,
    budget: Budget,
) -> Result<Trial, String> {
    if budget.nodes <= 0 || budget.shortlist == 0 || !budget.price.is_finite() {
        return Err("invalid budget".into());
    }
    let start = Instant::now();
    let deadline = if budget.staging_ms == 0 {
        None
    } else {
        start.checked_add(Duration::from_millis(budget.staging_ms))
    };
    let st = stage(s, cube, budget.nodes, deadline)?;
    let pair = Instant::now();
    let jobs = branches(s, &st, model, budget.price);
    let (roots, scanned, hits) = collect_roots(s, &st, &jobs, pair, budget);
    if roots.is_empty() {
        return Err("no reductions within thirteen pairing moves".into());
    }
    let ranking = Instant::now();
    let order = order(s, &roots, budget.shortlist)?;
    let outer = Instant::now();
    let mut remaining = budget;
    if budget.interruptible && budget.staging_ms > 0 {
        // Account for a slow batch during generation or sorting. Always
        // seed a full word even if the remaining allowance is zero.
        let total = budget
            .staging_ms
            .saturating_add(budget.pairing_ms)
            .saturating_add(budget.finish_ms)
            .saturating_add(170);
        remaining.finish_ms = budget
            .finish_ms
            .min(total.saturating_sub(start.elapsed().as_millis() as u64));
    }
    let (idx, tail, checked) = finish(s, &roots, &order, remaining);
    let r = &roots[idx];
    let row = &st.rows[r.idx];
    let frame = st.variants[row.variant].frame;
    let labels = &tables().relabel[frame];
    let moves: Vec<_> = row
        .moves
        .iter()
        .chain(&r.path)
        .chain(&tail)
        .map(|&m| labels[m as usize])
        .collect();
    let mut end = *cube;
    end.apply_seq(&moves);
    if !end.is_solved() {
        return Err("incorrect 4x4 solution".into());
    }
    let times = [
        pair - start,
        ranking - pair,
        outer - ranking,
        outer.elapsed(),
    ]
    .map(|d| d.as_secs_f64() * 1000.);
    Ok(Trial {
        moves,
        prefix: row.moves.len(),
        paid: r.paid,
        staged: st.rows.len(),
        branches: scanned,
        productive: hits,
        roots: roots.len(),
        late: roots.iter().filter(|r| r.paid > 25).count(),
        checked,
        times,
    })
}

/// Portable one-word interface. Use the existing solver if the thirteenth
/// pairing layer has no reduction or if the outer model is unavailable.
pub fn solve_word(s: &Solver, cube: &Cube) -> Result<Vec<u8>, String> {
    cube.validate()?;
    if cube.is_solved() {
        return Ok(vec![]);
    }
    if let Ok(result) = solve(s, cube, None, Budget::default()) {
        return Ok(result.moves);
    }
    Ok(s.solve(cube, &Params::default())?.moves)
}
/// Measure identical P3 jobs twice on the same staged positions, alternating
/// the order by case. Every emitted path has to match, including its order.
pub fn compare(
    s: &mut Solver,
    cube: &Cube,
    nodes: i64,
    limit: usize,
    first_indexed: bool,
) -> Result<(usize, usize, [f64; 2]), String> {
    if s.links.is_none() || limit == 0 || nodes <= 0 {
        return Err("missing index or invalid comparison budget".into());
    }
    let st = stage(s, cube, nodes, None)?;
    let choices: Vec<_> = st.rows.iter().filter(|r| r.value - r.len12 <= 13).collect();
    let n = choices.len().min(limit);
    if n == 0 {
        return Err("no positions to compare".into());
    }
    let run = |x: &Solver| {
        let start = Instant::now();
        let hits: Vec<_> = (0..n)
            .into_par_iter()
            .map(|j| {
                let row = choices[j * choices.len() / n];
                paths(x, row, 13, 128)
            })
            .collect();
        (hits, start.elapsed().as_secs_f64() * 1000.)
    };
    let ((a, t0), (b, t1)) = if first_indexed {
        let with = run(s);
        (without_index(s, run), with)
    } else {
        (without_index(s, run), run(s))
    };
    if a != b {
        return Err("pairing paths differ".into());
    }
    Ok((n, a.iter().map(Vec::len).sum(), [t0, t1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loader_checks_header_dimension_and_parameters() {
        let mut bytes = vec![0; 25872];
        assert!(Ranker::from_bytes(&bytes).is_err());
        bytes[..4].copy_from_slice(b"ACR1");
        assert!(Ranker::from_bytes(&bytes[0..bytes.len() - 1]).is_err());
        for (i, bias) in [0.25f32, -2., 1.5].into_iter().enumerate() {
            let at = bytes.len() - 12 + 4 * i;
            bytes[at..at + 4].copy_from_slice(&bias.to_le_bytes());
        }
        let net = Ranker::from_bytes(&bytes).unwrap();
        assert_eq!(net.logits(&[0; N]), [0.25, -2., 1.5]);
        bytes[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Ranker::from_bytes(&bytes).is_err());
    }

    #[test]
    #[ignore = "requires local 4x4 tables, index and outer weights"]
    fn indexed_and_scalar_paths_match_and_finish() {
        let mut s = Solver::new();
        s.index_pairing();
        let cube = Cube::from_moves(
            &crate::cube::parse_moves(
                "R F Uw Rw2 F' R F2 U2 L B Lw2 Rw' Uw' U F R Bw2 L Uw2 F' L' R B' U",
            )
            .unwrap(),
        );
        for first in [false, true] {
            let (n, _, _) = compare(&mut s, &cube, 2_000_000, 256, first).unwrap();
            assert!(n > 0);
        }
        let trial = solve(
            &s,
            &cube,
            None,
            Budget {
                nodes: 2_000_000,
                pairing_ms: 100,
                finish_ms: 100,
                ..Budget::default()
            },
        )
        .unwrap();
        let mut end = cube;
        end.apply_seq(&trial.moves);
        assert!(end.is_solved());
        assert!(trial.paid <= trial.moves.len());
        assert!(trial.prefix <= trial.paid);
        assert!(solve_word(&s, &Cube::solved()).unwrap().is_empty());
        // Expiry must not turn a partial scan into a proof of absence.
        let opt = crate::opt3::Opt3::new(&s.t3, &s.big2);
        let x = s.t3.moves[0];
        let budget = std::sync::atomic::AtomicI64::new(i64::MAX);
        assert!(matches!(
            opt.solve_before(&opt.prepare(&x), 0, 3, &budget, Some(Instant::now())),
            crate::opt3::Outcome::Aborted
        ));
        assert!(s
            .two
            .solve_layer(&s.t3, &x, 0, 10, 4, Some(Instant::now()))
            .is_none());
        let direct = s.two.solve_within(&s.t3, &x, Effort::FAST, 4).unwrap();
        assert_eq!(
            s.two.solve_layer(&s.t3, &x, 0, 12, 4, None).unwrap(),
            direct
        );
    }
}
