//! A network, and the puzzle it was trained for, read from a file of `nets/`.
//!
//! The network looks at a state from every side: its layers hold one copy of
//! their channels for each of the 24 rotations of the cube (or the 48
//! symmetries), and turning the state only exchanges the copies. Such a layer is a convolution over the
//! rotation group, and in the basis of the group's irreducible
//! representations (of dimensions 1, 1, 2, 3 and 3) it is no longer one
//! matrix of 24 x 24 blocks but five small ones: nine times fewer products.
//! Only the rectifier needs the copies themselves, one product with the
//! fixed matrix `F` away.
//!
//! Entries of the file, `G` rotations, `K` input channels, `S` channels of
//! the stream, `H` of the inner layers, `M` answers:
//!
//! - `seen` (K, G): the input that each rotation sees in place of the first
//!   one of its orbit; `flip`: inputs that are turned over.
//! - `in.d`, `a{q}.d`, `b{q}.d`: the matrices of the representations of
//!   dimension d, rows are what comes in.
//! - `M` (K): the usual value of every input channel, taken off it.
//! - `P{q}` (S): what is added to every view of the stream before block q,
//!   the same for all states. `C{q}` (4, H): the constants of the inner
//!   layer, multiplied by 1 over the deviation, by the mean over the
//!   deviation and not at all, and the usual value of what comes out of the
//!   rectifier, taken off it. So the numbers between the layers stay small
//!   enough for half precision.
//! - `W` (G S, M), `Q` (3, M): the last layer and its constants.
//! - `test.x`, `test.y`: states, and what the trained network says of them.

pub enum Tensor {
    Half(Vec<u16>),
    Float(Vec<f32>),
    Byte(Vec<u8>),
    Short(Vec<u16>),
    Long(Vec<u32>),
}

impl Tensor {
    pub fn halves(&self) -> &[u16] {
        if let Tensor::Half(v) = self { v } else { panic!("not stored in half precision") }
    }

    pub fn floats(&self) -> &[f32] {
        if let Tensor::Float(v) = self { v } else { panic!("not stored as floats") }
    }

    pub fn bytes(&self) -> &[u8] {
        if let Tensor::Byte(v) = self { v } else { panic!("not stored as bytes") }
    }

    pub fn shorts(&self) -> &[u16] {
        if let Tensor::Short(v) = self { v } else { panic!("not stored as 16-bit numbers") }
    }

    /// Numbers of either precision as floats.
    pub fn wide(&self) -> Vec<f32> {
        match self {
            Tensor::Half(v) => v.iter().map(|&h| widen(h)).collect(),
            Tensor::Float(v) => v.clone(),
            _ => panic!("not stored as real numbers"),
        }
    }
}

/// A number in half precision as a float.
fn widen(h: u16) -> f32 {
    let (sign, exponent, fraction) = ((h as u32 & 0x8000) << 16, h as u32 >> 10 & 31, h as u32 & 0x3FF);
    match exponent {
        // Below the normal range: fraction units of 2^-24.
        0 => f32::from_bits(sign | (fraction as f32 * 2f32.powi(-24)).to_bits()),
        31 => f32::from_bits(sign | 0x7F80_0000 | fraction << 13),
        e => f32::from_bits(sign | (e + 112) << 23 | fraction << 13),
    }
}

pub struct Net {
    /// Rotations, input channels, stream channels, inner channels, answers, blocks.
    pub shape: [usize; 6],
    entries: Vec<(String, Tensor)>,
}

impl Net {
    pub fn read(bytes: &[u8]) -> Result<Net, String> {
        let short = || "the network file is too short".to_string();
        if bytes.get(..8) != Some(b"ACNET2\0\0") {
            return Err("not a network of this program".into());
        }
        let mut at = 8usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let part = bytes.get(at..at.checked_add(n).ok_or_else(short)?).ok_or_else(short)?;
            at += n;
            Ok(part)
        };
        let number = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap()) as usize;
        let count = number(take(4)?);
        let mut entries = Vec::new();
        for _ in 0..count {
            let length = take(1)?[0] as usize;
            let name = String::from_utf8_lossy(take(length)?).into_owned();
            let kind = take(1)?[0];
            let n = number(take(4)?);
            let data = take(n * [2, 4, 1, 2, 4].get(kind as usize).ok_or("unknown numbers in the network file")?)?;
            let pairs = || data.chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect();
            entries.push((name, match kind {
                0 => Tensor::Half(pairs()),
                1 => Tensor::Float(data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()),
                2 => Tensor::Byte(data.to_vec()),
                3 => Tensor::Short(pairs()),
                _ => Tensor::Long(data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()),
            }));
        }
        let mut net = Net { shape: [0; 6], entries };
        let Tensor::Long(shape) = net.get("shape") else { return Err("the network file has no shape".into()) };
        net.shape = std::array::from_fn(|i| shape[i] as usize);
        Ok(net)
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.0 == name)
    }

    pub fn get(&self, name: &str) -> &Tensor {
        &self.entries.iter().find(|e| e.0 == name).unwrap_or_else(|| panic!("the network file has no {name}")).1
    }

    /// Where the numbers of each representation begin in a state of a layer, in units of its channels, and their dimensions.
    pub fn parts(&self) -> Vec<(usize, usize)> {
        let mut at = 0;
        [1, 1, 2, 3, 3]
            .repeat(self.shape[0] / 24)
            .into_iter()
            .map(|d| {
                at += d * d;
                (at - d * d, d)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::widen;

    #[test]
    fn half_precision() {
        for (h, x) in [(0x3C00, 1.0), (0xC000, -2.0), (0x3555, 0.33325195), (0, 0.0), (1, 5.9604645e-8), (0x7BFF, 65504.0), (0x0400, 6.1035156e-5)] {
            assert_eq!(widen(h), x);
        }
    }
}
