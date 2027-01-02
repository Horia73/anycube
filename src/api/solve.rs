//! From a checked cube to a solution, by the solver for its size.
//!
//! This is what `solve` in the command line does, without the command line:
//! the solvers are loaded once and kept, the cube goes in as stickers and
//! the answer is applied to the sticker model before it is returned.

use crate::api::check::{sticker, ApiError, Checked};
use crate::c2::T2;
use crate::c3::{C3, T3};
use crate::cube::Cube;
use crate::cuben::Geometry;
use std::sync::OnceLock;

/// How a cube is solved.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Engine {
    /// Searches made by hand over tables.
    Classic,
    /// Searches led by networks that have learned which turn leads back. A
    /// size without networks is solved the classic way.
    Neural,
}

impl Engine {
    pub const ALL: [Engine; 2] = [Engine::Classic, Engine::Neural];

    pub fn parse(s: &str) -> Option<Engine> {
        Engine::ALL.into_iter().find(|e| e.name() == s)
    }

    pub fn name(self) -> &'static str {
        match self {
            Engine::Classic => "classic",
            Engine::Neural => "neural",
        }
    }

    /// The engine for a size when none is asked for: the neural one where it has networks.
    pub fn usual(size: usize) -> Engine {
        if Engine::Neural.knows(size) { Engine::Neural } else { Engine::Classic }
    }

    /// Its speed when none is asked for. The neural engine is shorter than the other already when it is quick.
    pub fn speed(self) -> Mode {
        match self {
            Engine::Classic => Mode::Normal,
            Engine::Neural => Mode::Fast,
        }
    }

    /// Whether it has something of its own for a size.
    pub fn knows(self, size: usize) -> bool {
        match self {
            Engine::Classic => true,
            #[cfg(not(target_arch = "wasm32"))]
            Engine::Neural => crate::neural::solve::knows(size),
            #[cfg(target_arch = "wasm32")]
            Engine::Neural => size == 0,
        }
    }
}

/// How long to look for a short solution.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// A fraction of the time for a move or so more.
    Fast,
    /// As long as is worth it.
    Normal,
    /// Several times as long, for fewer moves.
    Deep,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Fast, Mode::Normal, Mode::Deep];

    /// By its name. `shorter` and `full` are what the deep mode was called before.
    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "shorter" | "full" => Some(Mode::Deep),
            _ => Mode::ALL.into_iter().find(|m| m.name() == s),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Fast => "fast",
            Mode::Normal => "normal",
            Mode::Deep => "deep",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Solved {
    /// The moves in the numbering of the sticker model.
    pub moves: Vec<usize>,
    /// The same as text: `U R2 F' Rw 3Uw2`.
    pub solution: String,
    /// The steps of the solution in order and the moves each took; empty
    /// when the solver does not say, or when they do not add up to the whole.
    pub parts: Vec<(&'static str, usize)>,
    /// Whether no shorter solution exists.
    pub optimal: bool,
    /// What solved it: the classic engine also where the neural one has nothing for the size.
    pub engine: Engine,
}

pub(crate) fn t2() -> &'static T2 {
    static T: OnceLock<T2> = OnceLock::new();
    T.get_or_init(T2::load)
}

pub(crate) fn t3() -> &'static T3 {
    static T: OnceLock<T3> = OnceLock::new();
    T.get_or_init(T3::new)
}

/// The 3x3x3 search on all cores, with the table of its first phase.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn two3() -> &'static crate::two3::Two3 {
    static T: OnceLock<crate::two3::Two3> = OnceLock::new();
    T.get_or_init(|| crate::two3::Two3::load(t3()))
}

/// The bounds of the 3x3x3 that prove a solution shortest, and that find the best of very many reduced cubes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn finish3() -> crate::finish3::Finish3<'static> {
    static T: OnceLock<crate::far3::Far3> = OnceLock::new();
    crate::finish3::Finish3 { t3: t3(), far: T.get_or_init(|| crate::far3::Far3::load(t3(), crate::far3::usual())), two: Some(two3()) }
}

/// Whether the 3x3x3 is solved with them from the normal speed on: a gigabyte that is looked up all over.
#[cfg(not(target_arch = "wasm32"))]
fn exact3() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| crate::tables::memory().is_none_or(|m| m >= 3 << 30))
}

/// A 3x3x3 solved with the effort of a mode, and whether nothing shorter exists.
#[cfg(not(target_arch = "wasm32"))]
fn solve3(c3: &C3, mode: Mode) -> (Vec<u8>, bool) {
    use crate::two3::Effort;
    if mode == Mode::Fast || !exact3() {
        return (two3().solve(t3(), c3, if mode == Mode::Fast { Effort::FAST } else { Effort::NORMAL }), false);
    }
    // A tenth of a second for most cubes, less than one for the rest; the limit is for slow machines and for the few that need 20 moves.
    let limit = std::time::Duration::from_secs(if mode == Mode::Deep { 120 } else { 10 });
    finish3().optimal(c3, Some(std::time::Instant::now() + limit)).expect("the two-phase solver always has a solution")
}

/// The same for a caller who counts the time, such as a robot: past `until` the best solution so far (there always is one), and whether
/// there was time enough, so that no mode's own answer is shorter.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn solve3_until(c3: &C3, mode: Mode, until: std::time::Instant) -> (Vec<u8>, bool) {
    use crate::two3::Effort;
    if mode == Mode::Fast || !exact3() {
        return two3().solve_until(t3(), c3, if mode == Mode::Fast { Effort::FAST } else { Effort::NORMAL }, until);
    }
    finish3().optimal(c3, Some(until)).expect("the two-phase solver always has a solution")
}

/// In the browser there is one core and no file to keep a table in: the search of `c3.rs`.
#[cfg(target_arch = "wasm32")]
fn solve3(c3: &C3, mode: Mode) -> (Vec<u8>, bool) {
    let tries = match mode {
        Mode::Fast => 500,
        Mode::Normal => 30_000,
        Mode::Deep => 300_000,
    };
    (t3().solve(c3, tries, None), false)
}

/// Loads the tables that the classic engine has for a size, building any
/// that are missing. A solve does this by itself; a server calls it first
/// so that a request does not wait.
pub fn load(size: usize) {
    match size {
        2 => {
            t2();
        }
        3 => {
            t3();
            #[cfg(not(target_arch = "wasm32"))]
            two3();
        }
        #[cfg(not(target_arch = "wasm32"))]
        n => big::load(n),
        #[cfg(target_arch = "wasm32")]
        _ => {}
    }
}

/// `load` for an engine and a mode: what a solve with them will need.
pub fn load_for(size: usize, engine: Engine, mode: Mode) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if engine == Engine::Neural && engine.knows(size) {
            finish3();
            match neural::load(size, mode) {
                Ok(()) => return,
                // The solve will say so again, and go the classic way.
                Err(e) => eprintln!("the neural engine cannot be used: {e}"),
            }
        }
        if size == 3 && mode != Mode::Fast && exact3() {
            finish3();
        } else if size > 3 && mode == Mode::Deep || size == 4 && mode == Mode::Normal {
            big::load_deep(size);
        }
    }
    let _ = (engine, mode);
    load(size);
}

/// `load_for` the classic engine, and the 3x3x3's tables read through. They
/// are mapped from their files, so loading reads nothing: each page is read
/// when a search first looks at it, which spreads thousands of waits over
/// the first searches of a program. A solve that is timed from the first one
/// on (a robot's) asks for this instead. The tables of larger cubes are
/// gigabytes and are left to be read as they are needed.
pub fn warm(size: usize, mode: Mode) {
    load_for(size, Engine::Classic, mode);
    #[cfg(not(target_arch = "wasm32"))]
    if size == 3 {
        t3().warm();
        two3().warm();
        if mode != Mode::Fast && exact3() {
            finish3().far.warm();
        }
    }
}

/// A cube of even size has no middle stickers to say which colour belongs
/// on which face, so the same cube can be written down in 24 ways. This
/// picks the one in which the corner at D, B and L is at home: the colours
/// are renamed, no sticker moves, and a solution of the result is a
/// solution of the cube as given.
fn renamed(n: usize, f: &[u8]) -> Vec<u8> {
    let far = -(n as i32 - 1);
    let mut name = [0u8; 6];
    for (i, &colour) in f.iter().enumerate() {
        let s = sticker(n, i);
        if s.cubie == [far, far, far] {
            name[colour as usize] = s.face as u8;
            name[(colour as usize + 3) % 6] = (s.face as u8 + 3) % 6;
        }
    }
    f.iter().map(|&c| name[c as usize]).collect()
}

/// Solves a checked cube with the classic engine.
pub fn solve(c: &Checked, mode: Mode) -> Result<Solved, ApiError> {
    solve_with(c, Engine::Classic, mode)
}

/// Solves a checked cube, with an engine unless it is only a few moves from
/// solved. The solution is applied to the stickers as they were given before
/// it is returned.
pub fn solve_with(c: &Checked, engine: Engine, mode: Mode) -> Result<Solved, ApiError> {
    near(c, engine, mode).map_or_else(|| far(c, engine, mode), Ok)
}

/// The way back of a cube from 4x4x4 up that is only a few moves from
/// solved, found without any table and whatever the engine (`direct.rs`).
/// None if it is not so near, or the way is not found.
pub fn near(c: &Checked, engine: Engine, mode: Mode) -> Option<Solved> {
    #[cfg(not(target_arch = "wasm32"))]
    if c.size > 3 {
        let g = Geometry::new(c.size);
        if g.is_solved(&c.facelets) {
            return None;
        }
        let searches = match mode {
            Mode::Fast => 2,
            Mode::Normal => 3,
            Mode::Deep => 4,
        };
        let (moves, optimal) = crate::direct::Direct::new(&g).solve(&c.facelets, searches)?;
        let parts = vec![("straight back", moves.len())];
        return finished(c, &g, engine, (moves, parts, optimal)).ok();
    }
    let _ = (c, engine, mode);
    None
}

/// `solve_with` for a cube that is not near.
pub fn far(c: &Checked, engine: Engine, mode: Mode) -> Result<Solved, ApiError> {
    let owned;
    let g = if c.size == 2 {
        Geometry::pocket()
    } else {
        owned = Geometry::new(c.size);
        &owned
    };
    if g.is_solved(&c.facelets) {
        return Ok(Solved { moves: Vec::new(), solution: String::new(), parts: Vec::new(), optimal: true, engine });
    }
    // Scrambles go to the solvers as the command line gives them; a picture
    // of an even cube is first written the standard way round.
    let work = if c.size % 2 == 0 && c.scramble.is_none() { renamed(c.size, &c.facelets) } else { c.facelets.clone() };
    let (engine, answer) = by_engine(g, &work, engine, mode)?;
    finished(c, g, engine, answer)
}

/// An answer as it is returned, if it does solve the cube.
fn finished(c: &Checked, g: &Geometry, engine: Engine, (mut moves, mut parts, optimal): Answer) -> Result<Solved, ApiError> {
    if c.size > 3 {
        let before = moves.len();
        moves = g.joined(&moves);
        if let Some(longest) = parts.iter_mut().max_by_key(|p| p.1) {
            longest.1 = longest.1.saturating_sub(before - moves.len());
        }
    }
    let mut after = c.facelets.clone();
    g.apply_seq(&mut after, &moves);
    if !g.is_solved(&after) {
        return Err(ApiError::new("solver_failed", "the solver's answer does not solve the cube; this is a bug in the solver"));
    }
    let names: Vec<String> = moves.iter().map(|&m| g.move_name(m)).collect();
    let parts: Vec<(&'static str, usize)> = parts.into_iter().filter(|p| p.1 > 0).collect();
    let whole = parts.iter().map(|p| p.1).sum::<usize>() == moves.len();
    Ok(Solved { solution: names.join(" "), moves, parts: if whole { parts } else { Vec::new() }, optimal, engine })
}

type Answer = (Vec<usize>, Vec<(&'static str, usize)>, bool);

fn failed(e: String) -> ApiError {
    ApiError::new("solver_failed", format!("the solver gave up: {}", e))
}

/// The answer of an engine, or of the classic one where the other has none.
fn by_engine(g: &Geometry, f: &[u8], engine: Engine, mode: Mode) -> Result<(Engine, Answer), ApiError> {
    #[cfg(not(target_arch = "wasm32"))]
    if engine == Engine::Neural && engine.knows(g.n) {
        match neural::run(g, f, mode) {
            Ok(answer) => return Ok((engine, answer)),
            Err(e) => eprintln!("the neural engine gave up ({e}); the classic one goes on"),
        }
    }
    let _ = engine;
    Ok((Engine::Classic, run(g, f, mode)?))
}

fn run(g: &Geometry, f: &[u8], mode: Mode) -> Result<Answer, ApiError> {
    match g.n {
        2 => {
            let cube = Cube::from_small_facelets(&g.to_string(f)).map_err(failed)?;
            let sol = t2().solve(&cube);
            Ok((sol.iter().map(|&m| m as usize).collect(), Vec::new(), true))
        }
        3 => {
            let c3 = Cube::from_small_facelets(&g.to_string(f))
                .ok()
                .and_then(|c| c.with_home_centres())
                .and_then(|c| C3::from_cube(&c))
                .ok_or_else(|| failed("not a 3x3x3 state".into()))?;
            let (sol, optimal) = solve3(&c3, mode);
            Ok((sol.iter().map(|&m| m as usize).collect(), Vec::new(), optimal))
        }
        #[cfg(not(target_arch = "wasm32"))]
        _ => big::run(g, f, mode),
        #[cfg(target_arch = "wasm32")]
        _ => Err(ApiError::new("not_in_browser", "sizes from 4x4x4 up are solved on the server")),
    }
}

/// The searches led by networks.
#[cfg(not(target_arch = "wasm32"))]
mod neural {
    use super::{finish3, Answer, Mode};
    use crate::cuben::Geometry;
    use crate::neural::solve::{Effort, Neural};
    use std::sync::OnceLock;

    fn solver() -> &'static Neural {
        static S: OnceLock<Neural> = OnceLock::new();
        S.get_or_init(Neural::default)
    }

    fn effort(mode: Mode) -> Effort {
        match mode {
            Mode::Fast => Effort::Fast,
            Mode::Normal => Effort::Normal,
            Mode::Deep => Effort::Deep,
        }
    }

    /// A solver that panics is as good as one that gives up.
    fn caught<T>(work: impl FnOnce() -> Result<T, String>, what: &str) -> Result<T, String> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err(format!("it stopped {what}; this is a bug")))
    }

    pub fn load(size: usize, mode: Mode) -> Result<(), String> {
        caught(|| solver().load(size, effort(mode)), "while it was made ready")
    }

    pub fn run(g: &Geometry, f: &[u8], mode: Mode) -> Result<Answer, String> {
        let s = caught(|| solver().solve(g.n, f, effort(mode), &finish3()), "on this cube")?;
        let mut after = f.to_vec();
        g.apply_seq(&mut after, &s.moves);
        if !g.is_solved(&after) {
            return Err("its answer does not solve the cube; this is a bug".into());
        }
        Ok((s.moves, s.parts, false))
    }
}

/// Sizes from 4x4x4 up: their tables are gigabytes, so they exist only
/// where there is a file system to map them from.
#[cfg(not(target_arch = "wasm32"))]
mod big {
    use super::{failed, Answer, Mode};
    use crate::api::check::ApiError;
    use crate::cube::Cube;
    use crate::cuben::Geometry;
    use crate::nnn::SolverN;
    use crate::solver::{LongTables, Params, Solver};
    use crate::solver5::{Params5, Solver5};
    use crate::solver6::{Params6, Solver6};
    use crate::solver7::{Params7, Solver7};
    use std::sync::OnceLock;

    fn s4() -> &'static Solver {
        static S: OnceLock<Solver> = OnceLock::new();
        S.get_or_init(Solver::new)
    }

    /// The limits of the long search of the 4x4x4 in the normal and the deep mode, in milliseconds.
    const LONG: [u64; 2] = [1_500, 20_000];

    /// What that search needs besides; none where there is not the memory for it.
    fn long4() -> Option<&'static LongTables> {
        static S: OnceLock<Option<LongTables>> = OnceLock::new();
        S.get_or_init(|| LongTables::load(s4()).map_err(|e| eprintln!("{e}; the ordinary one goes on")).ok()).as_ref()
    }

    fn s5() -> &'static Solver5 {
        static S: OnceLock<Solver5> = OnceLock::new();
        S.get_or_init(Solver5::load)
    }

    fn s6() -> &'static Solver6 {
        static S: OnceLock<Solver6> = OnceLock::new();
        S.get_or_init(Solver6::load)
    }

    fn s7() -> &'static Solver7 {
        static S: OnceLock<Solver7> = OnceLock::new();
        S.get_or_init(Solver7::load)
    }

    pub fn sn() -> &'static SolverN {
        static S: OnceLock<SolverN> = OnceLock::new();
        S.get_or_init(SolverN::load)
    }

    pub fn load(size: usize) {
        match size {
            4 => {
                s4();
            }
            5 => {
                s5();
            }
            6 => {
                s6();
            }
            7 => {
                s7();
            }
            _ => {
                sn();
            }
        }
    }

    /// `load`, and what the deep speed of a size needs besides; at 4x4x4 the normal one too.
    pub fn load_deep(size: usize) {
        load(size);
        match size {
            0..4 => {}
            4 => drop(long4()),
            5 => s5().load_deep(),
            6 => s6().load_deep(),
            7 => s7().load_deep(),
            _ => sn().load_deep(),
        }
    }

    pub fn run(g: &Geometry, f: &[u8], mode: Mode) -> Result<Answer, ApiError> {
        // A solver that panics takes this request with it, not the process.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Answer, String> {
            Ok(match g.n {
                4 => {
                    let cube = Cube::from_facelets(&g.to_string(f))?;
                    let sol = match mode {
                        Mode::Fast => s4().solve(&cube, &Params::fast())?,
                        Mode::Normal => s4().solve_long(&cube, long4(), LONG[0])?,
                        Mode::Deep => s4().solve_long(&cube, long4(), LONG[1])?,
                    };
                    let l = sol.lens;
                    let parts = vec![("centres and edge parity", l[0] + l[1]), ("edge pairing", l[2]), ("3x3x3", l[3])];
                    (sol.moves.iter().map(|&m| m as usize).collect(), parts, false)
                }
                5 => {
                    let sol = match mode {
                        Mode::Fast => s5().solve(f, &Params5::fast())?,
                        Mode::Normal => s5().solve(f, &Params5::normal())?,
                        Mode::Deep => s5().solve(f, &Params5::deep())?,
                    };
                    let l = sol.lens;
                    let parts = vec![("centres", l[0] + l[1]), ("edges", l[2] + l[3] + l[4]), ("3x3x3", l[5])];
                    (sol.moves.iter().map(|&m| m as usize).collect(), parts, false)
                }
                6 => {
                    let sol = match mode {
                        Mode::Fast => s6().solve(f, &Params6::fast())?,
                        Mode::Normal => s6().solve(f, &Params6::normal())?,
                        Mode::Deep => s6().solve_deep(f)?,
                    };
                    let l = sol.lens;
                    let outer = sol.outer_lens;
                    let parts = vec![
                        ("centre staging", l[0]),
                        ("inner cube set-up", l[1]),
                        ("inner reduction", l[2]),
                        ("outer centres", outer[0] + outer[1]),
                        ("outer edges", outer[2] + outer[3] + outer[4]),
                        ("3x3x3", outer[5]),
                    ];
                    (sol.moves.iter().map(|&m| m as usize).collect(), parts, false)
                }
                7 => {
                    let sol = match mode {
                        Mode::Fast => s7().solve(f, &Params7::fast())?,
                        Mode::Normal => s7().solve(f, &Params7::normal())?,
                        Mode::Deep => s7().solve_deep(f)?,
                    };
                    let l = sol.lens;
                    let parts = vec![
                        ("centre staging", l[0]),
                        ("centre matching", l[1]),
                        ("inner edges", l[2]),
                        ("outer edges", l[3]),
                        ("3x3x3", l[4]),
                    ];
                    (sol.moves.iter().map(|&m| m as usize).collect(), parts, false)
                }
                _ => {
                    // One solver for every size from 8 up, and narrower searches save it no time.
                    let sol = if mode == Mode::Deep { sn().solve_deep(g, f)? } else { sn().solve(g, f)? };
                    let l = sol.lens;
                    (sol.moves, vec![("centres", l[0]), ("edges", l[1]), ("3x3x3", l[2])], false)
                }
            })
        }));
        match result {
            Ok(answer) => answer.map_err(failed),
            Err(_) => Err(ApiError::new("solver_failed", "the solver stopped on this cube; this is a bug in the solver")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::check::{check, Input};

    /// These load the tables of the 2x2x2 and the 3x3x3 from the tables directory
    /// (`ANYCUBE_TABLES`), 190 MB, and build them if they are missing.
    #[test]
    fn small_cubes_from_moves_and_from_facelets() {
        for (size, scramble) in [(2, "R U2 F' R2 U F R' U'"), (3, "R U R' U' F2 D L' B U2 R D' F L2 B' U")] {
            let from_moves = check(size, Input::Moves(scramble), 3).unwrap();
            let a = solve(&from_moves, Mode::Fast).unwrap();
            assert!(!a.moves.is_empty() && a.moves.len() <= if size == 2 { 11 } else { 24 });
            assert_eq!(a.optimal, size == 2);
            let g = Geometry::new(size);
            let from_facelets = check(size, Input::Facelets(&g.to_string(&from_moves.facelets)), 3).unwrap();
            let b = solve(&from_facelets, Mode::Fast).unwrap();
            assert_eq!(a.moves.len(), b.moves.len());
        }
    }

    #[test]
    fn a_2x2x2_held_another_way_is_renamed_and_solved() {
        let g = Geometry::new(2);
        let c = check(2, Input::Moves("R U2 F' R2 U F R' U' L D"), 3).unwrap();
        let turned = g.turned(&c.facelets, &[0, 2, 2, 1]);
        let other = check(2, Input::Facelets(&g.to_string(&turned)), 3).unwrap();
        let r = renamed(2, &other.facelets);
        assert_eq!((r[14], r[18], r[23]), (3, 4, 5), "the corner at D, L and B is at home");
        assert!(solve(&other, Mode::Normal).unwrap().moves.len() <= 11);
    }

    /// What `solve` returns has been applied to the stickers.
    #[test]
    #[ignore = "needs the tables of every size and of the deep searches, 11 GB, and minutes"]
    fn every_size_has_a_deep_answer() {
        for size in 3..=8 {
            let g = Geometry::new(size);
            let word: Vec<String> = (0..80).map(|i| g.move_name((i * i * 31 + i * 17 + size) % g.move_count())).collect();
            let cube = check(size, Input::Moves(&word.join(" ")), 21).unwrap();
            load_for(size, Engine::Classic, Mode::Deep);
            let [normal, deep] = [Mode::Normal, Mode::Deep].map(|mode| {
                let now = std::time::Instant::now();
                let s = solve(&cube, mode).unwrap();
                println!("{size}: {} {} in {:.1} s, {:?}", mode.name(), s.moves.len(), now.elapsed().as_secs_f64(), s.parts);
                s
            });
            assert!(!deep.moves.is_empty() && deep.parts.is_empty() == (size == 3), "the parts add up to the whole");
            assert!(size > 3 || (deep.optimal && deep.moves.len() <= normal.moves.len()));
        }
    }

    /// Without any table, and without a search that leads every cube the same way.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn a_cube_a_few_moves_from_solved_goes_straight_back() {
        for (size, scramble) in [(4, "Rw U2 F' Bw2 D"), (5, "Lw2 D' Fw R2 Uw"), (8, "3Rw U2 4Fw' D Lw2 3Uw B'"), (21, "10Rw U2 7Fw' 2Dw F 9Lw2 3Uw B'")] {
            let as_moves = check(size, Input::Moves(scramble), 21).unwrap();
            // As a picture, and held another way where the middles do not say how.
            let g = Geometry::new(size);
            let turned = if size % 2 == 0 { g.turned(&as_moves.facelets, &[0, 2, 2, 1]) } else { as_moves.facelets.clone() };
            let as_picture = check(size, Input::Facelets(&g.to_string(&turned)), 21).unwrap();
            for cube in [as_moves, as_picture] {
                for (engine, mode) in [(Engine::Classic, Mode::Normal), (Engine::Neural, Mode::Fast)] {
                    let s = solve_with(&cube, engine, mode).unwrap();
                    assert!(s.optimal && s.moves.len() == scramble.split(' ').count(), "{size}: {}", s.solution);
                    assert_eq!((s.engine, s.parts), (engine, vec![("straight back", s.moves.len())]));
                }
            }
        }
        let word: Vec<String> = (0..80).map(|i| Geometry::new(6).move_name((i * i * 31 + i * 17) % 54)).collect();
        assert!(near(&check(6, Input::Moves(&word.join(" ")), 6).unwrap(), Engine::Classic, Mode::Deep).is_none());
    }

    #[test]
    fn a_solved_cube_needs_no_moves() {
        let c = check(3, Input::Moves("R R'"), 3).unwrap();
        let s = solve(&c, Mode::Normal).unwrap();
        assert!(s.moves.is_empty() && s.solution.is_empty());
    }

    #[test]
    fn modes() {
        assert_eq!(Mode::parse("fast"), Some(Mode::Fast));
        assert_eq!(Mode::parse("normal"), Some(Mode::Normal));
        assert_eq!(Mode::parse("deep"), Some(Mode::Deep));
        // The names it had before.
        assert_eq!((Mode::parse("shorter"), Mode::parse("full")), (Some(Mode::Deep), Some(Mode::Deep)));
        assert_eq!(Mode::parse("deeper"), None);
        assert!(Mode::ALL.iter().all(|&m| Mode::parse(m.name()) == Some(m)));
    }

    #[test]
    fn engines() {
        assert!(Engine::ALL.iter().all(|&e| Engine::parse(e.name()) == Some(e)));
        assert_eq!(Engine::parse("magic"), None);
        // There is no network for a 2x2x2, so the classic engine answers.
        let cube = check(2, Input::Moves("R U2 F'"), 2).unwrap();
        let s = solve_with(&cube, Engine::Neural, Mode::Fast).unwrap();
        assert_eq!((s.moves.len(), s.engine), (3, Engine::Classic));
    }
}
