//! Prepare many 4x4 prefixes and their remaining outer-turn problems.
//! File layout per cube: 96 facelets, then records of 48 bytes.
use anycube::c3::C3;
use anycube::cube::{parse_moves, Cube};
use anycube::solver::{Params, Solver};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

fn pack(c: &Cube, path: &[u8]) -> Result<[u8; 48], String> {
    let mut at = *c;
    at.apply_seq(path);
    let home = at.with_home_centres().ok_or("centres")?;
    let t = C3::from_cube(&home).ok_or("wings")?;
    let mut record = [255; 48];
    record[0] = path.len() as u8;
    record[1..=path.len()].copy_from_slice(path);
    for i in 0..8 {
        record[28 + i] = t.cp[i] + 8 * t.co[i];
    }
    for i in 0..12 {
        record[36 + i] = t.ep[i] + 12 * t.eo[i];
    }
    Ok(record)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("need directory, length, joint nodes in millions")?,
    );
    let through: u8 = args.next().ok_or("length")?.parse()?;
    let millions: u32 = args.next().ok_or("nodes")?.parse()?;
    if !(1..=27).contains(&through) || millions == 0 || args.next().is_some() {
        return Err("expected directory, length 1..27, positive node count in millions".into());
    }
    std::fs::create_dir_all(&dir)?;
    let p = Params {
        n2: 2_000_000,
        k3: 2_000_000,
        joint_nodes: i64::from(millions) * 1_000_000,
        n3: 1_000_000,
        ..Params::default()
    };
    let solver = Solver::new();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let s = line.trim();
        let c = if s.len() == 96 && s.bytes().all(|b| b"URFDLB".contains(&b)) {
            Cube::from_facelets(s)?
        } else {
            Cube::from_moves(&parse_moves(s)?)
        };
        let name = dir.join(format!("{i:04}.pool"));
        let start = Instant::now();
        let paths = solver.prefixes_through(&c, &p, through)?;
        let tmp = name.with_extension("tmp");
        let mut out = io::BufWriter::new(std::fs::File::create(&tmp)?);
        out.write_all(c.to_facelets().as_bytes())?;
        let mut counts = std::collections::BTreeMap::new();
        for path in &paths {
            out.write_all(&pack(&c, path)?)?;
            *counts.entry(path.len()).or_insert(0usize) += 1;
        }
        out.flush()?;
        std::fs::rename(tmp, name)?;
        eprintln!("{i} {:.3} {counts:?}", start.elapsed().as_secs_f64());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use anycube::cube::inv_seq;

    #[test]
    fn rejects_split_centres_and_encodes_oriented_pieces() {
        let c = Cube::from_moves(&parse_moves("R F2 U Rw'").unwrap());
        assert!(pack(&c, &[]).is_err());
        let r = pack(&c, &[21]).unwrap();
        assert_eq!(&r[..2], &[1, 21]);
        assert_eq!(&r[2..28], &[255; 26]);
        let mut t = C3::identity();
        for i in 0..8 {
            t.cp[i] = r[28 + i] % 8;
            t.co[i] = r[28 + i] / 8;
        }
        for i in 0..12 {
            t.ep[i] = r[36 + i] % 12;
            t.eo[i] = r[36 + i] / 12;
        }
        let inverse = Cube::from_moves(&inv_seq(&parse_moves("R F2 U").unwrap()));
        assert_eq!(t.inverse(), C3::from_cube(&inverse).unwrap());
    }

    #[test]
    #[ignore = "uses the 4x4 tables"]
    fn fixed_cap_includes_earlier_reductions() {
        let solver = Solver::new();
        let c = Cube::from_moves(
            &parse_moves(
                include_str!("../bench/scrambles-1000.txt")
                    .lines()
                    .next()
                    .unwrap(),
            )
            .unwrap(),
        );
        let p = Params {
            joint_nodes: 3_000_000,
            extra3: 0,
            ..Params::default()
        };
        let early = solver.reduction_prefixes(&c, &p).unwrap();
        let depth = early[0].len() as u8;
        assert!(solver
            .prefixes_through(&c, &p, depth - 1)
            .unwrap()
            .is_empty());
        let longer = solver.prefixes_through(&c, &p, depth + 1).unwrap();
        assert!(longer.starts_with(&early));
        assert!(longer
            .iter()
            .all(|w| w.len() <= depth as usize + 1 && pack(&c, w).is_ok()));
    }
}
