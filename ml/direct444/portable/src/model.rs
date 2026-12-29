//! All trainable tensors stay in fp32. Only the linear algebra backend
//! changes across platforms. The 28 outputs are value and 27 move logits.
use crate::Reduction;
use anycube::{c3::C3, cube::Cube};
use rayon::prelude::*;
use std::path::Path;
const OUT: usize = 28;

#[cfg(all(target_os = "macos", not(feature = "generic-cpu")))]
fn gemm(x: &[f32], weights: &[f32], y: &mut [f32], k: usize, n: usize) {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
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
    let m = y.len() / n;
    assert!(x.len() >= m * k && weights.len() == k * n && m <= 1024);
    // The three buffers do not overlap. Both input matrices are row-major.
    unsafe {
        cblas_sgemm(
            101,
            111,
            111,
            m as i32,
            n as i32,
            k as i32,
            1.,
            x.as_ptr(),
            k as i32,
            weights.as_ptr(),
            n as i32,
            0.,
            y.as_mut_ptr(),
            n as i32,
        );
    }
}

#[cfg(any(not(target_os = "macos"), feature = "generic-cpu"))]
fn gemm(x: &[f32], weights: &[f32], y: &mut [f32], k: usize, n: usize) {
    let rows = y.len() / n;
    assert!(x.len() >= rows * k && weights.len() == k * n);
    let step = rows
        .div_ceil(rayon::current_num_threads())
        .div_ceil(8)
        .max(1)
        * 8;
    y.par_chunks_mut(n * step)
        .zip(x.par_chunks(k * step))
        .for_each(|(dest, src)| {
            // One disjoint row block per task, with unit column strides.
            unsafe {
                matrixmultiply::sgemm(
                    dest.len() / n,
                    k,
                    n,
                    1.,
                    src.as_ptr(),
                    k as isize,
                    1,
                    weights.as_ptr(),
                    n as isize,
                    1,
                    0.,
                    dest.as_mut_ptr(),
                    n as isize,
                    1,
                );
            }
        });
}

pub fn stickers(c: &Cube) -> [u8; 96] {
    let mut a = [0u8; 96];
    for (x, u) in a.iter_mut().zip(c.to_facelets().bytes()) {
        *x = match u {
            b'U' => 0,
            b'R' => 1,
            b'F' => 2,
            b'D' => 3,
            b'L' => 4,
            b'B' => 5,
            _ => unreachable!(),
        };
    }
    a
}
fn outer(x: &C3) -> [u8; 96] {
    let mut c = Cube::solved();
    c.cp = x.cp;
    c.co = x.co;
    for i in 0..12 {
        c.ep[i] = x.ep[i] + 12 * x.eo[i];
        c.ep[i + 12] = (c.ep[i] + 12) % 24;
    }
    stickers(&c)
}
struct Layer {
    weights: Vec<f32>,
    bias: Vec<f32>,
}
pub struct Model {
    width: usize,
    features: usize,
    layers: Vec<Layer>,
    head: Layer,
    relations: Vec<u8>,
}
impl Model {
    pub fn load(path: &Path) -> Result<Self, String> {
        use std::io::{BufReader, Read};
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut file = BufReader::new(file);
        let mut header = [0; 20];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        if &header[..8] != b"CUBE444\x01" {
            return Err("expected a CUBE444 model".into());
        }
        let param = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize;
        let (width, blocks, features) = (param(8), param(12), param(16));
        if !matches!(
            (width, blocks, features),
            (768, 5, 576) | (2048 | 4096, 6, 1792)
        ) {
            return Err("unsupported network shape".into());
        }
        let rel = features - 576;
        let floats = (features + 4 + 2 * blocks * (width + 4)) * width + OUT * (width + 1);
        if len != (20 + rel + 4 * floats) as u64 {
            return Err("incorrect model length".into());
        }
        let mut relations = vec![0; rel];
        file.read_exact(&mut relations).map_err(|e| e.to_string())?;
        if rel != 0 && relations[..64].iter().any(|&p| p >= 96) {
            return Err("invalid relation sites".into());
        }
        let mut read = |n: usize| -> Result<Vec<f32>, String> {
            let mut b = vec![0; 4 * n];
            file.read_exact(&mut b).map_err(|e| e.to_string())?;
            let w: Vec<_> = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| f32::from_le_bytes(*p))
                .collect();
            if w.iter().any(|v| !v.is_finite()) {
                return Err("invalid model parameters".into());
            }
            Ok(w)
        };
        let mut layers = Vec::new();
        for j in 0..=2 * blocks {
            let k = if j == 0 { features } else { width };
            let mut weights = read(k * width)?;
            let mut scale = read(width)?;
            let mut bias = read(width)?;
            let mean = read(width)?;
            let variance = read(width)?;
            for i in 0..width {
                if variance[i] < 0. {
                    return Err("negative running variance".into());
                }
                scale[i] /= (variance[i] + 1e-5).sqrt();
                bias[i] -= scale[i] * mean[i];
            }
            for row in weights.chunks_mut(width) {
                for (v, m) in row.iter_mut().zip(&scale) {
                    *v *= m;
                }
            }
            layers.push(Layer { weights, bias });
        }
        let head = Layer {
            weights: read(width * OUT)?,
            bias: read(OUT)?,
        };
        Ok(Self {
            width,
            features,
            layers,
            head,
            relations,
        })
    }
    pub fn is_full(&self) -> bool {
        !self.relations.is_empty()
    }
    fn encode(&self, state: &[u8; 96], input: &mut [f32]) {
        for (i, &c) in state.iter().enumerate() {
            input[i * 6 + c as usize] = 1.;
        }
        if !self.is_full() {
            return;
        }
        let mut rotation = [0; 32];
        for (i, v) in rotation.iter_mut().enumerate() {
            let a = state[self.relations[2 * i] as usize];
            let b = state[self.relations[2 * i + 1] as usize];
            *v = self.relations[64 + i * 36 + (6 * a + b) as usize];
        }
        let mut at = 576;
        for labels in state
            .as_chunks::<16>()
            .0
            .iter()
            .map(|f| f.as_slice())
            .chain(std::iter::once(rotation.as_slice()))
        {
            for (i, v) in labels.iter().enumerate() {
                for other in &labels[i + 1..] {
                    input[at] = f32::from(v == other);
                    at += 1;
                }
            }
        }
    }
    pub fn values(&self, roots: &[Reduction]) -> Vec<f32> {
        let states = roots
            .iter()
            .flat_map(|x| [x.state, x.state.inverse()])
            .collect::<Vec<_>>();
        self.eval(&states).into_iter().map(|x| x[0]).collect()
    }
    pub fn eval(&self, roots: &[C3]) -> Vec<[f32; OUT]> {
        self.predict(&roots.iter().map(outer).collect::<Vec<_>>())
    }
    pub fn predict(&self, roots: &[[u8; 96]]) -> Vec<[f32; OUT]> {
        let w = self.width;
        let mut scores = Vec::with_capacity(roots.len());
        for rows in roots.chunks(1024) {
            let n = rows.len();
            let mut x = vec![0.; n * w];
            let mut y = x.clone();
            let mut res = x.clone();
            x[..n * self.features]
                .par_chunks_mut(self.features)
                .zip(rows)
                .for_each(|(a, r)| self.encode(r, a));
            for (j, layer) in self.layers.iter().enumerate() {
                let k = if j == 0 { self.features } else { w };
                let add = j > 0 && j % 2 == 0;
                if j % 2 == 1 {
                    res.copy_from_slice(&x);
                }
                gemm(&x, &layer.weights, &mut y, k, w);
                let bias = &layer.bias;
                y.par_chunks_mut(w)
                    .zip(res.par_chunks(w))
                    .for_each(|(v, r)| {
                        if add {
                            for i in 0..w {
                                v[i] = (v[i] + bias[i] + r[i]).max(0.);
                            }
                        } else {
                            for i in 0..w {
                                v[i] = (v[i] + bias[i]).max(0.);
                            }
                        }
                    });
                std::mem::swap(&mut x, &mut y);
            }
            gemm(&x, &self.head.weights, &mut y[..n * OUT], w, OUT);
            scores.extend(y[..n * OUT].as_chunks::<OUT>().0.iter().map(|v| {
                let mut out = std::array::from_fn(|i| v[i] + self.head.bias[i]);
                out[0] = out[0] * 8. + 16.;
                out
            }));
        }
        scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn row_major_gemm_handles_partial_blocks() {
        for n in [1, 11, 33, 207] {
            let a = vec![1.; n * 3];
            let b = vec![1., -1., 2., -3., 3., 1.];
            let mut out = vec![0.; n * 2];
            gemm(&a, &b, &mut out, 3, 2);
            assert_eq!(out, [6., -3.].repeat(n));
        }
    }
}
