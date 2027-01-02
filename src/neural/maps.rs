//! Linear maps of 24 bits: what a turn or another view of the cube does to
//! an orbit of 24 places with a bit for each.

/// A map by bytes: every bit of the result is one bit of what goes in.
struct Map(Box<[[u32; 256]; 3]>);

impl Map {
    /// Bit `k` of the result is bit `from[k]`.
    fn new(from: &[u8; 24]) -> Map {
        let mut t = Box::new([[0u32; 256]; 3]);
        for (b, table) in t.iter_mut().enumerate() {
            for (v, out) in table.iter_mut().enumerate() {
                *out = from.iter().enumerate().filter(|(_, &i)| i as usize / 8 == b && v >> (i % 8) & 1 == 1).fold(0, |a, (k, _)| a | 1 << k);
            }
        }
        Map(t)
    }
}

/// Maps without repetitions, by number.
#[derive(Default)]
pub(super) struct Maps(Vec<([u8; 24], Map)>);

impl Maps {
    pub(super) fn number(&mut self, from: [u8; 24]) -> u8 {
        let at = self.0.iter().position(|m| m.0 == from).unwrap_or_else(|| {
            self.0.push((from, Map::new(&from)));
            self.0.len() - 1
        });
        u8::try_from(at).expect("few different maps")
    }

    #[inline(always)]
    pub(super) fn of<const N: usize>(&self, number: u8, x: [u32; N]) -> [u32; N] {
        let t = &self.0[number as usize].1 .0;
        x.map(|x| t[0][(x & 255) as usize] ^ t[1][(x >> 8 & 255) as usize] ^ t[2][(x >> 16 & 255) as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_go_where_the_list_says() {
        let mut maps = Maps::default();
        let from: [u8; 24] = std::array::from_fn(|k| (7 * k + 5) as u8 % 24);
        let same = maps.number(std::array::from_fn(|k| k as u8));
        let map = maps.number(from);
        assert_ne!(map, same);
        assert_eq!(maps.number(from), map);
        for x in [0x00_0001u32, 0x80_4001, 0xFF_FFFF, 0x12_3456] {
            let want = from.iter().enumerate().fold(0, |a, (k, &i)| a | (x >> i & 1) << k);
            assert_eq!(maps.of(map, [x, 0]), [want, 0]);
            assert_eq!(maps.of(same, [x]), [x]);
        }
    }
}
