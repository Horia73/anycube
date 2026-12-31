//! Small, deterministic probes of a reduced position, without solving phase two.
use super::{perm_rank, skip_move, Node, Two3, C3, G1_MOVES, NEAR, NO_MOVE, N_SPERM, T3};

struct Sample<'a> {
    engine: &'a Two3,
    t: &'a T3,
    output: [[u8; 6]; 8],
    used: usize,
    start: C3,
    path: [u8; 20],
}

impl Sample<'_> {
    fn visit(&mut self, n: Node, depth: usize) {
        let t = self.t;
        if n.d == 0 {
            let ep = self.engine.edges_after(&self.start.ep, &self.path[..depth]);
            let (c, u) = (n.cp as usize, perm_rank(&ep[..8]));
            let s = perm_rank(&[ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]);
            let h = t.h2(c, u, s);
            let mut down = 0;
            let mut best = u8::MAX;
            for k in 0..G1_MOVES.len() {
                let v = t.h2(
                    t.cperm_mv[c][k] as usize,
                    t.uperm_mv[u][k] as usize,
                    t.sperm_mv[s][k] as usize,
                );
                down += u8::from(v < h);
                best = best.min(v);
            }
            self.output[self.used] = [
                depth as u8,
                h,
                t.p_cs[c * N_SPERM + s],
                t.p_us[u * N_SPERM + s],
                down,
                best,
            ];
            self.used += 1;
            return;
        }
        let first = &self.engine.first;
        let (key, sym) = first.key(n.tw as usize, n.fl as usize, n.sl as usize);
        let mut moves = if n.d <= NEAR {
            first.near(key, sym, n.d).0
        } else if n.d == NEAR + 1 {
            first.nearer_from_next(key, sym)
        } else {
            (1 << 18) - 1
        };
        while moves != 0 && self.used < self.output.len() {
            let m = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            if n.mv != NO_MOVE && skip_move(n.mv, m) {
                continue;
            }
            let mut next = self.engine.step(t, &n, m);
            if next.d < n.d {
                self.path[depth] = m;
                next.mv = m;
                self.visit(next, depth + 1);
            }
        }
    }
}

impl Two3 {
    /// Up to eight shortest ways to each of six oriented domino subgroups
    /// (three axes, forward and inverse). Each row stores the exact first
    /// distance, three phase-two table bounds, how many phase-two children
    /// lower the combined bound and the smallest child bound. An empty
    /// slot has every byte equal to 255. No phase-two path is searched.
    pub fn domino_probes(&self, t: &T3, cube: &C3) -> [[[u8; 6]; 8]; 6] {
        std::array::from_fn(|i| {
            let (_, rinv, rot) = &t.frames[i / 2];
            let mut start = rinv.mul(cube).mul(rot);
            if i % 2 == 1 {
                start = start.inverse();
            }
            let (tw, fl, sl) = t.coords(&start);
            let d = self.first.exact(t, tw, fl, sl);
            let n = Node {
                tw: tw as u16,
                fl: fl as u16,
                sl: sl as u16,
                cp: perm_rank(&start.cp) as u16,
                d,
                mv: NO_MOVE,
                ..Node::default()
            };
            let mut sample = Sample {
                engine: self,
                t,
                output: [[255; 6]; 8],
                used: 0,
                start,
                path: [0; 20],
            };
            sample.visit(n, 0);
            assert!(sample.used > 0);
            sample.output
        })
    }
}
