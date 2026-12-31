//! Reopen the last few moves before reduction on an existing 4x4 path.
use anycube::big2::Big2;
use anycube::c3::{C3, T3};
use anycube::cube::{format_moves, inv_move, parse_moves, perm_parity, skip_move, Cube};
use anycube::opt3::{Opt3, Outcome};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::AtomicI64;
use std::time::Instant;

fn at(mut cube: Cube, word: &[u8]) -> Cube {
    cube.apply_seq(word);
    cube
}

fn cut(word: &[u8]) -> usize {
    word.iter().rposition(|&m| m >= 18).map_or(0, |i| i + 1)
}

// The partition of wings into colour pairs and centres into equal colours
// is a necessary condition for joining. Always replay collisions.
fn key(cube: &Cube) -> u64 {
    let mut loc = [0u8; 24];
    let mut mask = [0u32; 6];
    for i in 0..24 {
        loc[cube.ep[i] as usize] = i as u8;
        mask[cube.ct[i] as usize] |= 1 << i;
    }
    let mut r = 0u64;
    for m in mask {
        r ^= (m as u64)
            .wrapping_mul(0x9e3779b97f4a7c15)
            .rotate_left(m.trailing_zeros());
    }
    for i in 0..12 {
        let (x, y) = (loc[i], loc[i + 12]);
        r ^= (0x94d049bb133111ebu64.wrapping_mul(1 + x.min(y) as u64)).rotate_left(y.max(x) as u32);
    }
    r.wrapping_mul(0xbf58476d1ce4e5b9)
}

const BITS: usize = 22;
struct Entry {
    key: u64,
    code: u32,
    link: u32,
}
struct Index {
    heads: Vec<u32>,
    entries: Vec<Entry>,
}

impl Index {
    fn new() -> Self {
        let mut r = Self {
            heads: vec![u32::MAX; 1 << BITS],
            entries: Vec::new(),
        };
        for m in 18..27 {
            r.insert(at(Cube::solved(), &[inv_move(m)]), m, m as u32 + 1, 1);
        }
        r
    }
    // Prepending m to a forward suffix appends its inverse when
    // constructing the target backwards. The low digit is played first.
    fn insert(&mut self, c: Cube, first: u8, code: u32, len: usize) {
        let key = key(&c);
        let id = (key >> (64 - BITS)) as usize;
        let link = self.heads[id];
        self.heads[id] = self.entries.len() as u32;
        self.entries.push(Entry { key, code, link });
        if len < 5 {
            for m in 0..27 {
                if !skip_move(m, first) {
                    self.insert(at(c, &[inv_move(m)]), m, code * 28 + m as u32 + 1, len + 1);
                }
            }
        }
    }

    fn extend(&self, c: Cube, word: &mut Vec<u8>, limit: usize, root: usize, result: &mut Routes) {
        let remaining = limit - word.len();
        let k = key(&c);
        let mut id = self.heads[(k >> (64 - BITS)) as usize];
        while id != u32::MAX {
            let e = &self.entries[id as usize];
            if e.key == k {
                let mut code = e.code;
                let mut z = c;
                let n = word.len();
                while code != 0 && word.len() < limit {
                    let m = (code % 28 - 1) as u8;
                    if word.len() == n && word.len() > root && skip_move(word[n - 1], m) {
                        break;
                    }
                    word.push(m);
                    z.apply(m);
                    code /= 28;
                }
                // A nonempty forward half uses exactly five reverse
                // moves, giving every admissible detour a unique split.
                if code == 0 && (n == root || word.len() == n + 5) {
                    result.keep(z, word);
                }
                word.truncate(n);
            }
            id = e.link;
        }
        if remaining > 5 {
            for m in 0..27 {
                if word.len() > root && skip_move(*word.last().unwrap(), m) {
                    continue;
                }
                word.push(m);
                self.extend(at(c, &[m]), word, limit, root, result);
                word.pop();
            }
        }
    }
}

fn reduced(c: Cube) -> Option<C3> {
    let t = C3::from_cube(&c.with_home_centres()?)?;
    (t.eo.iter().sum::<u8>() % 2 == 0 && perm_parity(&t.cp) == perm_parity(&t.ep)).then_some(t)
}

#[derive(Default)]
struct Routes {
    pool: HashMap<C3, Vec<u8>>,
    matches: usize,
}
impl Routes {
    fn keep(&mut self, c: Cube, path: &[u8]) {
        self.matches += 1;
        if let Some(t) = reduced(c) {
            if self.pool.get(&t).is_none_or(|w| path.len() < w.len()) {
                self.pool.insert(t, path.to_vec());
            }
        }
    }
}

#[derive(Default)]
struct Stats {
    excluded: usize,
    aborted: usize,
}

fn finish(opt: &Opt3, root: Cube, pool: Routes, best: &mut Vec<u8>, nodes: i64) -> Stats {
    let mut s = Stats::default();
    let mut items: Vec<_> = pool.pool.into_iter().collect();
    items.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| a.1.cmp(&b.1)));
    for (t, mut word) in items {
        if word.len() >= best.len() {
            continue;
        }
        let room = best.len() - 1 - word.len();
        let cap = AtomicI64::new(nodes);
        match opt.solve(&opt.prepare(&t), 0, room, &cap) {
            Outcome::None => s.excluded += 1,
            Outcome::Aborted => s.aborted += 1,
            Outcome::Solved(w) => {
                word.extend(w);
                assert!(at(root, &word).is_solved());
                assert!(word.len() < best.len());
                *best = word;
            }
        }
    }
    s
}
const KEYS: [&str; 9] = [
    "single",
    "shape",
    "location",
    "control",
    "guided",
    "seed",
    "reference",
    "early",
    "native",
];

fn run(names: &[&str], line: &str, idx: &Index, opt: &Opt3, back: usize, extra: usize) -> String {
    let now = Instant::now();
    let col = |key: &str| names.iter().position(|&k| k == key).unwrap();
    let cols = line.split('\t').collect::<Vec<_>>();
    let get = |key: &str| cols[col(key)];
    let root = Cube::from_facelets(get("facelets")).unwrap();
    let mut paths = Vec::new();
    for key in KEYS {
        let p = parse_moves(get(&format!("{key}_word"))).unwrap();
        assert_eq!(p.len(), get(key).parse::<usize>().unwrap());
        assert!(at(root, &p).is_solved());
        if !paths.contains(&p) {
            paths.push(p);
        }
    }
    let main = paths.iter().map(Vec::len).min().unwrap();
    if names.contains(&"more") {
        for v in get("more").split(',').filter(|w| !w.is_empty()) {
            let p = parse_moves(v).unwrap();
            assert!(at(root, &p).is_solved());
            if !paths.contains(&p) {
                paths.push(p);
            }
        }
    }
    let mut best = paths.iter().min_by_key(|p| p.len()).unwrap().clone();
    let archive = best.len();
    let mut pool = Routes::default();
    for p in &paths {
        let w = cut(p);
        pool.keep(at(root, &p[..w]), &p[..w]);
    }
    let first = finish(opt, root, pool, &mut best, 524_288);
    let outer = best.len();
    let mut pool = Routes::default();
    for p in &paths {
        let w = cut(p);
        // Long, direct neural paths often lack an early reduced state.
        // Keep their fixed-endpoint probe but skip the wider detour.
        if w > 30 {
            continue;
        }
        let r = w.saturating_sub(back);
        let mut word = p[..r].to_vec();
        idx.extend(at(root, &word), &mut word, w + extra, r, &mut pool);
    }
    let matches = pool.matches;
    let endpoints = pool.pool.len();
    let last = finish(opt, root, pool, &mut best, 8192);
    format!(
        "{}\t{}\t{}\t{main}\t{archive}\t{}\t{outer}\t{}\t{matches}\t{endpoints}\t{}\t{}\t{}\t{}\t{:.6}",
        get("case"), get("facelets"), get("single"), paths.len(), first.aborted,
        last.excluded, last.aborted, best.len(), format_moves(&best), now.elapsed().as_secs_f64()
    )
}

fn main() {
    let filename = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "bench/direct444-branches.tsv".into());
    let back: usize = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "6".into())
        .parse()
        .unwrap();
    let extra: usize = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "2".into())
        .parse()
        .unwrap();
    let start = Instant::now();
    let t = T3::new();
    let big = Big2::load(&t);
    let opt = Opt3::new(&t, &big);
    let idx = Index::new();
    eprintln!(
        "Index {} in {:.3}s",
        idx.entries.len(),
        start.elapsed().as_secs_f64()
    );
    let data = std::fs::read_to_string(filename).unwrap();
    let mut it = data.lines();
    let names = it.next().unwrap().split('\t').collect::<Vec<_>>();
    let lines = it.collect::<Vec<_>>();
    println!("case\tfacelets\tbaseline\tmain\tarchive\tsources\touter\touter_aborts\tmatches\tendpoints\texcluded\taborted\tmoves\tword\tseconds");
    for block in lines.chunks(6) {
        let rows: Vec<_> = block
            .par_iter()
            .map(|line| run(&names, line, &idx, &opt, back, extra))
            .collect();
        for r in rows {
            println!("{r}");
        }
    }
    eprintln!("Total {:.3}s", start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;
    use anycube::cube::{inv_seq, tables};

    #[test]
    fn joins_are_invariant_to_outer_suffixes_and_colour_frames() {
        let path = parse_moves("Uw B2 R Fw2 L2").unwrap();
        let k = key(&at(Cube::solved(), &path));
        for rotation in &tables().rots {
            let outer = at(rotation.state, &parse_moves("F R2 U2 B L'").unwrap());
            assert_eq!(key(&at(outer, &path)), k);
        }
    }

    #[test]
    fn reject_flip_and_permutation_parities() {
        let mut flip = Cube::solved();
        flip.ep.swap(0, 12);
        assert!(reduced(flip).is_none());
        let mut swap = Cube::solved();
        swap.ep.swap(0, 1);
        swap.ep.swap(12, 13);
        assert!(reduced(swap).is_none());
    }

    #[test]
    fn reconstruct_joined_reductions_and_deduplicate_by_cost() {
        let idx = Index::new();
        assert_eq!(idx.entries.len(), 2_011_374);
        let target = Cube::from_moves(&parse_moves("B R2 L' D2").unwrap());
        for word in ["Uw2", "L B Fw R2 Uw2", "B L2 Fw2 Rw F' B U Rw'"] {
            let path = parse_moves(word).unwrap();
            let start = at(target, &inv_seq(&path));
            let mut routes = Routes::default();
            idx.extend(start, &mut vec![], path.len(), 0, &mut routes);
            let end = reduced(target).unwrap();
            assert!(routes.pool[&end].len() <= path.len());
            assert_eq!(reduced(at(start, &routes.pool[&end])), Some(end));
        }
    }
}
