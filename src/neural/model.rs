//! Inference only. Layout is produced by ml/direct444/export_local.py.
use crate::c3::C3;
use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

const W: usize = 768;
const BLOCKS: usize = 5;
const OUTPUTS: usize = 19;
const FLOATS: usize = (1 + 20 * 24) * W + BLOCKS * 2 * (W + 1) * W + (W + 1) * OUTPUTS;
const MAGIC: &[u8; 8] = b"ACOUT01\0";

pub(super) struct Net(Vec<f32>);

fn path() -> Option<PathBuf> {
    std::env::var_os("ANYCUBE_NEURAL")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            let dir = exe.parent()?;
            if dir.ends_with("Contents/MacOS") {
                Some(dir.parent()?.join("Resources/outer-v1.bin"))
            } else {
                Some(dir.join("outer-v1.bin"))
            }
        })
}

pub fn installed() -> bool {
    path()
        .and_then(|p| p.metadata().ok())
        .is_some_and(|m| m.is_file() && m.len() == (8 + 4 * FLOATS) as u64)
}

pub(super) fn model() -> Result<&'static Net, &'static str> {
    static MODEL: OnceLock<Result<Net, &'static str>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let path = path().ok_or("cannot locate outer-v1.bin")?;
            let file = std::fs::File::open(path)
                .map_err(|_| "set ANYCUBE_NEURAL to the exported outer-v1.bin file")?;
            let mut bytes = Vec::with_capacity(8 + 4 * FLOATS);
            file.take((9 + 4 * FLOATS) as u64)
                .read_to_end(&mut bytes)
                .map_err(|_| "failed to read neural model")?;
            Net::decode(&bytes)
        })
        .as_ref()
        .map_err(|e| *e)
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        layout: i32,
        a_op: i32,
        b_op: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

fn mul(a: &[f32], b: &[f32], dest: &mut [f32], cols: usize) {
    let rows = a.len() / W;
    assert!((1..=4096).contains(&rows) && (cols == W || cols == OUTPUTS));
    assert_eq!(a.len(), rows * W);
    assert_eq!(b.len(), W * cols);
    assert_eq!(dest.len(), rows * cols);
    // SAFETY: disjoint output and immutable inputs, sizes checked above.
    // All three matrices are contiguous row-major with no transposition.
    unsafe {
        #[cfg(target_os = "macos")]
        cblas_sgemm(
            101,
            111,
            111,
            rows as i32,
            cols as i32,
            W as i32,
            1.,
            a.as_ptr(),
            W as i32,
            b.as_ptr(),
            cols as i32,
            0.,
            dest.as_mut_ptr(),
            cols as i32,
        );
        #[cfg(not(target_os = "macos"))]
        matrixmultiply::sgemm(
            rows,
            W,
            cols,
            1.,
            a.as_ptr(),
            W as isize,
            1,
            b.as_ptr(),
            cols as isize,
            1,
            0.,
            dest.as_mut_ptr(),
            cols as isize,
            1,
        );
    }
}

#[derive(Default)]
pub(super) struct Workspace {
    input: Vec<f32>,
    hidden: Vec<f32>,
    skip: Vec<f32>,
    scores: Vec<f32>,
}

impl Net {
    fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != 8 + FLOATS * 4 || !bytes.starts_with(MAGIC) {
            return Err("wrong size or format for outer-v1.bin");
        }
        let data: Vec<f32> = bytes[8..]
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        if data.iter().any(|v| !v.is_finite()) {
            return Err("non-finite neural weights");
        }
        Ok(Self(data))
    }

    pub(super) fn score<'a>(&self, cubes: &[C3], work: &'a mut Workspace) -> &'a [f32] {
        let n = cubes.len();
        let Workspace {
            input,
            hidden,
            skip,
            scores,
        } = work;
        input.resize(n * W, 0.);
        hidden.resize(n * W, 0.);
        skip.resize(n * W, 0.);
        scores.resize(n * OUTPUTS, 0.);
        let (lookup, body) = self.0.split_at((1 + 20 * 24) * W);
        for (c, row) in cubes.iter().zip(input.chunks_exact_mut(W)) {
            row.copy_from_slice(&lookup[..W]);
            let corners = (0..8).map(|i| c.cp[i] + 8 * c.co[i]);
            let edges = (0..12).map(|i| c.ep[i] + 12 * c.eo[i]);
            for (slot, piece) in corners.chain(edges).enumerate() {
                let start = (1 + 24 * slot + piece as usize) * W;
                let weight = &lookup[start..start + W];
                for j in 0..W {
                    row[j] += weight[j];
                }
            }
            for x in row {
                *x = x.max(0.);
            }
        }
        let size = W * (W + 1);
        let (blocks, head) = body.split_at(2 * BLOCKS * size);
        for block in blocks.chunks_exact(2 * size) {
            let (w1, b1) = block[..size].split_at(W * W);
            let (w2, b2) = block[size..].split_at(W * W);
            mul(input, w1, hidden, W);
            for row in hidden.chunks_exact_mut(W) {
                for j in 0..W {
                    row[j] = (row[j] + b1[j]).max(0.);
                }
            }
            mul(hidden, w2, skip, W);
            for (x, y) in input.chunks_exact_mut(W).zip(skip.chunks_exact(W)) {
                for j in 0..W {
                    x[j] = (x[j] + y[j] + b2[j]).max(0.);
                }
            }
        }
        let (w, bias) = head.split_at(W * OUTPUTS);
        mul(input, w, scores, OUTPUTS);
        for row in scores.chunks_exact_mut(OUTPUTS) {
            for j in 0..OUTPUTS {
                row[j] += bias[j];
            }
            row[0] = row[0] * 8. + 16.;
        }
        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_the_wrong_format() {
        assert!(Net::decode(MAGIC).is_err());
    }

    #[test]
    fn correct_matrix_layout() {
        let mut a = vec![0.; W * 2];
        a[17] = 2.;
        a[W + 14] = -3.;
        let b: Vec<f32> = (0..W * OUTPUTS).map(|x| (x % 79) as f32).collect();
        let mut result = vec![0.; 2 * OUTPUTS];
        mul(&a, &b, &mut result, OUTPUTS);
        for j in 0..OUTPUTS {
            assert_eq!(result[j], 2. * b[17 * OUTPUTS + j]);
            assert_eq!(result[OUTPUTS + j], -3. * b[14 * OUTPUTS + j]);
        }
    }
}

#[test]
#[ignore = "requires ANYCUBE_NEURAL pointing to the exported outer checkpoint and the 3x3 tables"]
fn agrees_with_pytorch() {
    let model = model().unwrap();
    let t = crate::c3::T3::new();
    let cubes = ["", "U F R2 D' B2 L F'", "B2 D' F2 L B L' F D2 U"].map(|word| {
        crate::cube::parse_moves(word)
            .unwrap()
            .iter()
            .fold(C3::identity(), |c, &m| c.mul(&t.moves[m as usize]))
    });
    let mut buffer = Workspace::default();
    let result = model.score(&cubes, &mut buffer);
    let expected = [
        [0.396533, -2.496657, 1.073130, -3.278332],
        [7.939396, -2.316842, -1.852643, -1.353095],
        [10.761789, 1.150862, -2.677586, 0.888283],
    ];
    for (row, want) in result.chunks_exact(OUTPUTS).zip(expected) {
        for (i, y) in [0, 1, 5, 18].into_iter().zip(want) {
            assert!((row[i] - y).abs() < 0.0005, "{} versus {}", row[i], y);
        }
    }
}
