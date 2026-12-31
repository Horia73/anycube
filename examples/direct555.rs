//! Export sticker permutations for the independent neural search. No solver tables needed.
use anycube::cuben::Geometry;

fn main() {
    let g = Geometry::new(5);
    let id: Vec<u8> = (0..150).collect();
    let mut frames = vec![id];
    let mut i = 0;
    while i < frames.len() {
        for axis in 0..3 {
            let frame = g.turned(&frames[i], &[axis]);
            if !frames.contains(&frame) {
                frames.push(frame);
            }
        }
        i += 1;
    }
    assert_eq!(frames.len(), 24);
    let names: Vec<_> = (0..g.move_count()).map(|m| g.move_name(m)).collect();
    let moves: Vec<_> = (0..g.move_count()).map(|m| g.move_src(m)).collect();
    // Only ASCII move names and arrays of unsigned integers.
    println!(r#"{{"names":{names:?},"moves":{moves:?},"frames":{frames:?}}}"#);
}
