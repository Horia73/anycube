//! Draw uniform 4x4 positions from independent random bytes on stdin.
//! Replay every solution on the exact sampled facelets before printing it.
use anycube::cube::{format_moves, Cube};
use anycube::solver::{Params, Solver};
use std::io::{self, Read, Write};

fn below(input: &mut impl Read, n: u8) -> io::Result<u8> {
    let mut b = [0];
    loop {
        input.read_exact(&mut b)?;
        if u16::from(b[0]) < 256 - 256 % u16::from(n) {
            return Ok(b[0] % n);
        }
    }
}

fn shuffle(input: &mut impl Read, values: &mut [u8]) -> io::Result<()> {
    for k in (1..values.len()).rev() {
        let j = below(input, (k + 1) as u8)?;
        values.swap(k, usize::from(j));
    }
    Ok(())
}

fn draw(input: &mut impl Read) -> io::Result<Cube> {
    let mut cube = Cube::solved();
    shuffle(input, &mut cube.ct)?;
    shuffle(input, &mut cube.ep)?;
    shuffle(input, &mut cube.cp)?;
    for v in &mut cube.co[..7] {
        *v = below(input, 3)?;
    }
    cube.co[7] = (3 - cube.co[..7].iter().sum::<u8>() % 3) % 3;
    Ok(cube)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args()
        .nth(1)
        .ok_or("expected sample size")?
        .parse()?;
    let mut input = io::stdin().lock();
    let cubes = (0..n)
        .map(|_| draw(&mut input))
        .collect::<io::Result<Vec<_>>>()?;
    let params = Params::default();
    let solver = Solver::new();
    let mut out = io::stdout().lock();
    writeln!(out, "case\tfacelets\tmoves\tsolution")?;
    for (i, cube) in cubes.into_iter().enumerate() {
        cube.validate()?;
        let faces = cube.to_facelets();
        let mut check = Cube::from_facelets(&faces)?;
        assert_eq!(cube, check);
        let path = solver.solve(&cube, &params)?.moves;
        check.apply_seq(&path);
        assert!(check.is_solved());
        writeln!(
            out,
            "{}\t{}\t{}\t{}",
            i + 1,
            faces,
            path.len(),
            format_moves(&path)
        )?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_draw_rejects_nonuniform_tail() {
        let mut bytes = &[255, 254, 253, 17][..];
        assert_eq!(below(&mut bytes, 3).unwrap(), 2);
        assert_eq!(below(&mut bytes, 8).unwrap(), 5);
        assert_eq!(below(&mut bytes, 24).unwrap(), 17);
        assert!(below(&mut bytes, 24).is_err());
    }

    #[test]
    fn random_bytes_produce_legal_facelets() {
        let mut bytes = (0..=255u8).cycle().take(5000).collect::<Vec<_>>();
        let mut input = bytes.as_slice();
        for _ in 0..50 {
            let cube = draw(&mut input).unwrap();
            cube.validate().unwrap();
            assert_eq!(Cube::from_facelets(&cube.to_facelets()).unwrap(), cube);
        }
        bytes.clear();
        assert!(draw(&mut bytes.as_slice()).is_err());
    }
}
