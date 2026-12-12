// Look for strictly shorter replacements of every window in a 4x4 or 5x5 answer.
// Args: size, scrambles file, bench / bench5 TSV, width (5..9), optional --rotate.
// With --rotate, finish a 4x4 window in any frame and relabel all later moves.
use anycube::cube::{inv_move, parse_moves, skip_move, tables, Cube};
use anycube::cuben::Geometry;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::time::Instant;

const BITS: usize = 20;
const BUCKETS: usize = 1 << BITS;
const FRONT: usize = 4;

fn visit(c: Cube, count: u8, left: usize, path: &mut Vec<u8>, f: &mut impl FnMut(&Cube, &[u8])) {
    f(&c, path);
    if left == 0 {
        return;
    }
    for m in 0..count {
        if path.last().is_some_and(|&last| skip_move(last, m)) {
            continue;
        }
        let mut d = c;
        d.apply(m);
        path.push(m);
        visit(d, count, left - 1, path, f);
        path.pop();
    }
}

fn bucket(h: u64) -> usize {
    (h >> (64 - BITS)) as usize
}

// Match by the wing permutation. All hit candidates must also agree on
// every sticker of the actual cube. Equal hashes alone never count.
fn key(c: &Cube, frames: &[usize; 24]) -> (u64, usize) {
    let r = frames[c.ep.iter().position(|&x| x == 0).unwrap()];
    let src = &tables().rots[r].state.ep;
    let v = |i: usize| u64::from_le_bytes(std::array::from_fn(|j| c.ep[src[i + j] as usize]));
    (
        (v(0) ^ v(8).rotate_left(21) ^ v(16).rotate_left(42)).wrapping_mul(0x9E3779B97F4A7C15),
        r,
    )
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        matches!(args.len(), 4 | 5),
        "size scrambles answers.tsv width [--rotate]"
    );
    let n: usize = args[0].parse().unwrap();
    let width: usize = args[3].parse().unwrap();
    let rotate = args.len() == 5;
    assert!((5..=9).contains(&width) && matches!(n, 4 | 5));
    assert!(!rotate || (n == 4 && args[4] == "--rotate"));
    let g = Geometry::new(n);
    let t = tables();
    let mut frames = [0; 24];
    if rotate {
        // Fix wing 0 in slot 0. Opposite wide turns then differ only by a rotation.
        for (r, rot) in t.rots.iter().enumerate() {
            frames[rot.state.ep[0] as usize] = r;
        }
        for (slot, &r) in frames.iter().enumerate() {
            assert_eq!(t.rots[r].state.ep[0] as usize, slot);
        }
    }
    let count = if rotate { 27 } else { 36 };
    let start = Instant::now();
    let mut entries = Vec::new();
    let mut offsets = vec![0; BUCKETS + 1];
    visit(Cube::solved(), count, FRONT, &mut vec![], &mut |c, p| {
        let (h, r) = key(c, &frames);
        offsets[bucket(h) + 1] += 1;
        let word = p.iter().rev().fold(0u32, |w, &m| (w << 6) | (m as u32 + 1));
        entries.push((h, word, r as u8));
    });
    for i in 1..=BUCKETS {
        offsets[i] += offsets[i - 1];
    }
    entries.sort_unstable_by_key(|v| v.0);
    eprintln!(
        "{} paths, {:.2}s",
        entries.len(),
        start.elapsed().as_secs_f64()
    );
    let lines = std::fs::read_to_string(&args[1]).unwrap();
    let results = std::fs::read_to_string(&args[2]).unwrap();
    assert_eq!(lines.lines().count(), results.lines().count());
    let mut cases = Vec::new();
    for (i, (scramble, answer)) in lines.lines().zip(results.lines()).enumerate() {
        let moves = parse_moves(answer.split('\t').next_back().unwrap()).unwrap();
        let mut f = g.solved();
        g.apply_seq(&mut f, &g.parse_moves(scramble).unwrap());
        for (j, &m) in moves.iter().enumerate() {
            if j + width <= moves.len() {
                cases.push((i, j, f.clone(), moves[j..].to_vec()));
            }
            g.apply(&mut f, m as usize);
        }
        assert!(g.is_solved(&f), "invalid input solution {i}");
    }
    let start = Instant::now();
    let hits: Vec<_> = cases
        .par_iter()
        .filter_map(|(i, j, f, suffix)| {
            let (window, rest) = suffix.split_at(width);
            let mut goal = f.clone();
            for &m in window {
                g.apply(&mut goal, m as usize);
            }
            let mut best = width;
            visit(
                Cube::from_moves(window),
                count,
                width - 1 - FRONT,
                &mut vec![],
                &mut |c, tail| {
                    let (h, back) = key(c, &frames);
                    let b = bucket(h);
                    for &(k, mut w, front) in &entries[offsets[b]..offsets[b + 1]] {
                        if h != k {
                            continue;
                        }
                        let mut head = Vec::new();
                        while w > 0 {
                            head.push(((w & 63) - 1) as u8);
                            w >>= 6;
                        }
                        let len = head.len() + tail.len();
                        if len >= best {
                            continue;
                        }
                        // head, front = window, tail, back. Push front and
                        // inverse(back) through the rest of the answer.
                        let map = |m: u8| {
                            t.relabel[front as usize]
                                [t.relabel[t.rot_inv[back]][m as usize] as usize]
                        };
                        let mut state = f.clone();
                        for m in head
                            .into_iter()
                            .chain(tail.iter().rev().map(|&m| map(inv_move(m))))
                        {
                            g.apply(&mut state, m as usize);
                        }
                        let mut aligned = state.clone();
                        for &r in &[front as usize, t.rot_inv[back]] {
                            for &m in &t.rots[r].seq {
                                g.apply(&mut aligned, m as usize);
                            }
                        }
                        if aligned != goal {
                            continue;
                        }
                        for &m in rest {
                            g.apply(&mut state, map(m) as usize);
                        }
                        assert!(g.is_solved(&state));
                        best = len;
                    }
                },
            );
            (best < width).then_some((*i, *j, width - best))
        })
        .collect();
    let mut winners = BTreeMap::new();
    for &(i, _, gain) in &hits {
        let val = winners.entry(i).or_insert(0);
        *val = gain.max(*val);
    }
    println!(
        "{n}x{n} {} windows of width {width}, {} hits, {:.3}s. Best saving per cube {:?}",
        cases.len(),
        hits.len(),
        start.elapsed().as_secs_f64(),
        winners
    );
}
