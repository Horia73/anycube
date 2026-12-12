//! An offline control for learning to select prefixes after phase C.
//! The larger solve supplies a label, never a result for the narrow solve.
use super::{tables5, Params5, Partial, Solution5, Solver5, Study};
use crate::stage5::Staged;

pub struct Audit {
    pub ordinary: Solution5,
    pub expanded: Solution5,
    pub replay: Option<Solution5>,
    pub replaced: bool,
    pub kept: usize,
    pub expanded_kept: usize,
}

#[derive(Default)]
pub(super) struct Pool {
    winner: Option<Partial>,
    injection: Option<Partial>,
    replaced: bool,
    kept: usize,
}

impl Pool {
    pub(super) fn select(
        &mut self,
        candidates: &mut [Partial],
        staged: &[(usize, Staged)],
    ) -> Result<(), String> {
        self.kept = candidates.len();
        self.replaced = false;
        let Some(extra) = &self.injection else {
            return Ok(());
        };
        if candidates
            .iter()
            .any(|c| c.frame == extra.frame && c.moves == extra.moves)
        {
            return Ok(());
        }
        let Some((root, staging)) = staged.get(extra.stage) else {
            return Err("missing centre staging during phase C replay".into());
        };
        if *root != extra.root || staging.moves != extra.moves[..extra.ends[1]] {
            return Err("centre staging changed between audit searches".into());
        }
        if let Some(last) = candidates.last_mut() {
            *last = extra.clone();
            self.replaced = true;
        }
        Ok(())
    }

    pub(super) fn record(&mut self, winner: &Partial) {
        // Phase P may have turned the cube a quarter about the split axis.
        // Its two frames share one even-numbered phase C frame.
        let mut prefix = winner.clone();
        prefix.frame &= !1;
        prefix.moves.truncate(prefix.ends[2]);
        prefix.ends.truncate(3);
        self.winner = Some(prefix);
    }
}

impl Solver5 {
    /// Compare ordinary and expanded phase C pools. When the latter wins,
    /// replay the ordinary search with just its last C candidate replaced
    /// by the winning prefix (if absent). All later limits are unchanged.
    pub fn audit_c(&self, facelets: &[u8], p: &Params5, target: usize) -> Result<Audit, String> {
        if p.time_ms != 0 || target <= p.c_keep || target > usize::MAX / 4096 {
            return Err("phase C audit needs a larger feasible target and no deadline".into());
        }
        let cubes = [(facelets.to_vec(), 0)];
        let observe = |params: &Params5, pool: &mut Pool| {
            let study = Study::AfterC(pool);
            self.run(&cubes, params, true, None, Some(study))
                .map(|(_, s)| s)
        };
        let mut ordinary_pool = Pool::default();
        let ordinary = observe(p, &mut ordinary_pool)?;
        let mut wide = Pool::default();
        let expanded = observe(
            &Params5 {
                c_keep: target,
                ..p.clone()
            },
            &mut wide,
        )?;
        let mut probe = Pool {
            injection: wide.winner,
            ..Pool::default()
        };
        let replay = if expanded.moves.len() < ordinary.moves.len() {
            let r = observe(p, &mut probe)?;
            if probe.kept != ordinary_pool.kept {
                return Err("phase C replay changed the number of candidates".into());
            }
            Some(r)
        } else {
            None
        };
        let g = &tables5().geometry;
        for x in [&ordinary, &expanded].into_iter().chain(replay.iter()) {
            let mut f = facelets.to_vec();
            g.apply_seq(
                &mut f,
                &x.moves.iter().map(|&m| m as usize).collect::<Vec<_>>(),
            );
            if !g.is_solved(&f) {
                return Err("invalid phase C audit solution".into());
            }
        }
        Ok(Audit {
            ordinary,
            expanded,
            replay,
            replaced: probe.replaced,
            kept: ordinary_pool.kept,
            expanded_kept: wide.kept,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_changes_only_one_slot_and_resets_the_phase_p_frame() {
        let winner = Partial {
            moves: vec![1, 2, 3, 4, 5],
            frame: 3,
            ends: vec![1, 2, 3, 4, 5],
            root: 0,
            stage: 0,
        };
        let mut wide = Pool::default();
        wide.record(&winner);
        let mut replay = Pool {
            injection: wide.winner,
            ..Pool::default()
        };
        let mut candidates = [winner.clone(), winner];
        let mut stages = [(
            0,
            Staged {
                len_a: 1,
                moves: vec![1, 2],
            },
        )];
        replay.select(&mut candidates, &stages).unwrap();
        assert_eq!(replay.kept, 2);
        assert!(replay.replaced);
        assert_eq!(candidates[0].moves, [1, 2, 3, 4, 5]);
        assert_eq!(candidates[1].frame, 2);
        assert_eq!(candidates[1].moves, [1, 2, 3]);
        assert_eq!(candidates[1].ends, [1, 2, 3]);
        replay.select(&mut candidates, &stages).unwrap();
        assert!(!replay.replaced);
        stages[0].1.moves[0] = 9;
        assert!(replay.select(&mut candidates[..1], &stages).is_err());
    }
}
