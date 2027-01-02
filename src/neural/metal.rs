//! The network on the GPU of a Mac, through Metal and nothing else: a dozen calls of the Objective-C runtime.

use super::cpu::{check, factor};
use super::net::{Net, Tensor};
use std::sync::{Arc, Mutex};
use std::ffi::{c_char, c_void, CStr, CString};

type Id = *mut c_void;
type Sel = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    width: usize,
    height: usize,
    depth: usize,
}

#[link(name = "objc", kind = "dylib")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}
extern "C" {
    fn clock_gettime_nsec_np(clock: i32) -> u64;
}

/// Seconds on the clock that Metal tells the times of its work by.
fn now() -> f64 {
    const UPTIME: i32 = 8;
    unsafe { clock_gettime_nsec_np(UPTIME) as f64 * 1e-9 }
}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
// Without these two a program that draws nothing is given no device.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}

/// `[object selector: arguments]` with the types of the call written out.
macro_rules! send {
    ($object:expr, $selector:literal, ($($t:ty),*) -> $r:ty $(, $x:expr)*) => {{
        let call: extern "C" fn(Id, Sel $(, $t)*) -> $r = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        call($object, sel_registerName(concat!($selector, "\0").as_ptr() as *const c_char) $(, $x)*)
    }};
}

unsafe fn string(s: &str) -> Id {
    let c = CString::new(s).unwrap();
    send!(objc_getClass(c"NSString".as_ptr()), "stringWithUTF8String:", (*const c_char) -> Id, c.as_ptr())
}

unsafe fn message(error: Id) -> String {
    if error.is_null() {
        return "no reason given".into();
    }
    let text = send!(error, "localizedDescription", () -> Id);
    let p = send!(text, "UTF8String", () -> *const c_char);
    CStr::from_ptr(p).to_string_lossy().into_owned()
}

/// Memory that the processor and the GPU both see.
pub struct Buffer {
    id: Id,
    at: *mut u8,
    bytes: usize,
}

impl Buffer {
    /// The contents as numbers of type `X`.
    #[allow(clippy::mut_from_ref)]
    pub fn slice<X: Copy>(&self) -> &mut [X] {
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut X, self.bytes / std::mem::size_of::<X>()) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { send!(self.id, "release", () -> ()) }
    }
}

struct Pipeline(Id);

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { send!(self.0, "release", () -> ()) }
    }
}

/// States that go through the network together: few enough for the layers between to stay in the caches.
const CHUNK: usize = 4096;
/// Chunks handed to the GPU as one piece of work, which the screen has to wait for.
const TOGETHER: usize = 4;

/// How a product with so many columns is split: rows of tiles that go
/// together, and parts of the columns. Measured on an M1 Pro.
fn plan(columns: usize) -> (usize, usize) {
    let q = columns / 8;
    let wide = if q >= 24 { [12, 8, 16].into_iter().find(|w| q % w == 0) } else { None };
    match wide {
        Some(w) => (1, q / w),
        None => (2, q / (1..=6).rev().filter(|&w| w != 6).find(|w| q % w == 0).unwrap()),
    }
}

pub struct Gpu {
    device: Id,
    queue: Id,
    pub name: String,
}

// Metal devices and queues may be used from any thread.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

impl Gpu {
    pub fn open() -> Option<Gpu> {
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let device = MTLCreateSystemDefaultDevice();
            let gpu = (!device.is_null()).then(|| {
                // The kernels multiply 8 x 8 tiles, which the GPUs of family 7 (M1, A14) and later can do.
                let fits = send!(device, "supportsFamily:", (isize) -> bool, 1007);
                let name = CStr::from_ptr(send!(send!(device, "name", () -> Id), "UTF8String", () -> *const c_char));
                (fits, Gpu { device, queue: send!(device, "newCommandQueue", () -> Id), name: name.to_string_lossy().into_owned() })
            });
            objc_autoreleasePoolPop(pool);
            gpu.and_then(|(fits, g)| fits.then_some(g))
        }
    }

    pub fn buffer(&self, bytes: usize) -> Result<Buffer, String> {
        unsafe {
            let id = send!(self.device, "newBufferWithLength:options:", (usize, usize) -> Id, bytes.max(16), 0);
            if id.is_null() {
                return Err(format!("the GPU has no room for {bytes} bytes"));
            }
            Ok(Buffer { id, at: send!(id, "contents", () -> *mut u8), bytes: bytes.max(16) })
        }
    }

    fn filled<X: Copy>(&self, data: &[X]) -> Result<Buffer, String> {
        let b = self.buffer(std::mem::size_of_val(data))?;
        b.slice::<X>()[..data.len()].copy_from_slice(data);
        Ok(b)
    }

    fn library(&self, source: &str) -> Result<Id, String> {
        unsafe {
            let mut error: Id = std::ptr::null_mut();
            let lib = send!(self.device, "newLibraryWithSource:options:error:", (Id, Id, *mut Id) -> Id, string(source), std::ptr::null_mut(), &mut error);
            if lib.is_null() { Err(message(error)) } else { Ok(lib) }
        }
    }

    fn pipeline(&self, lib: Id, name: &str) -> Result<Pipeline, String> {
        unsafe {
            let f = send!(lib, "newFunctionWithName:", (Id) -> Id, string(name));
            if f.is_null() {
                return Err(format!("no kernel {name}"));
            }
            let mut error: Id = std::ptr::null_mut();
            let p = send!(self.device, "newComputePipelineStateWithFunction:error:", (Id, *mut Id) -> Id, f, &mut error);
            send!(f, "release", () -> ());
            if p.is_null() { Err(message(error)) } else { Ok(Pipeline(p)) }
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            send!(self.queue, "release", () -> ());
            send!(self.device, "release", () -> ());
        }
    }
}

/// One product by blocks: weights, first entries of the representations and their number, for the dimensions 3, 2 and 1.
struct Layer(Vec<(Buffer, Buffer, usize)>);

/// A network ready to run.
pub struct Runner {
    gpu: Arc<Gpu>,
    pipes: Vec<(String, Pipeline)>,
    layers: Vec<Layer>,
    means: Buffer,
    stats: Vec<Buffer>,
    consts: Vec<Buffer>,
    last: Buffer,
    answers: Buffer,
    /// What goes between the layers, for one chunk.
    between: [Buffer; 5],
    shape: [usize; 6],
    /// Bits of the states in, logarithms of probabilities out.
    input: Buffer,
    output: Buffer,
    /// The most states of one call.
    room: usize,
    /// Work handed in and not yet waited for.
    running: Mutex<Vec<Work>>,
    /// When the last batch was handed in, and when the GPU was done with it.
    times: Mutex<[f64; 2]>,
}

struct Work(Id);
unsafe impl Send for Work {}

struct Encoder(Id);

impl Encoder {
    unsafe fn set(&self, at: usize, b: &Buffer, offset: usize) {
        send!(self.0, "setBuffer:offset:atIndex:", (Id, usize, usize) -> (), b.id, offset, at)
    }

    unsafe fn go(&self, p: &Pipeline, groups: [usize; 3]) {
        send!(self.0, "setComputePipelineState:", (Id) -> (), p.0);
        send!(self.0, "dispatchThreadgroups:threadsPerThreadgroup:", (Size, Size) -> (),
            Size { width: groups[0], height: groups[1], depth: groups[2] }, Size { width: 32, height: 1, depth: 1 })
    }

    /// What follows sees what was written before.
    unsafe fn barrier(&self) {
        send!(self.0, "memoryBarrierWithScope:", (usize) -> (), 1)
    }
}

impl Runner {
    pub fn new(gpu: Arc<Gpu>, net: &Net, room: usize) -> Result<Runner, String> {
        check(net)?;
        let [g, k, s, h, m, blocks] = net.shape;
        let mut source = String::from(include_str!("net.metal"));
        let mut names: Vec<String> = ["norm", "act", "enter", "leave", "close"].map(String::from).into();
        for (kind, a, b, add) in [("in", k, s, false), ("a", s, h, false), ("b", h, s, true)] {
            for d in [3, 2, 1] {
                let (r, j) = plan(d * b);
                names.push(format!("{kind}{d}"));
                source += &format!(
                    "template [[host_name(\"{kind}{d}\")]] kernel void layer<{g},{d},{a},{b},{r},{j},{add}>(device const T*, device const T*, device T*, constant uint*, uint3);\n"
                );
            }
        }
        source += &format!(
            "template [[host_name(\"norm\")]] kernel void norm<{g},{s}>(device const T*, device const float*, device half2*, uint, uint);
template [[host_name(\"act\")]] kernel void act<{g},{h}>(device T*, device const half2*, device const T*, uint, uint);
template [[host_name(\"enter\")]] kernel void enter<{g},{k}>(device const uint*, device T*, device const T*, uint, uint);
template [[host_name(\"leave\")]] kernel void leave<{g},{s},{m}>(device const T*, device const T*, device T*, uint);
template [[host_name(\"close\")]] kernel void close<{g},{s},{m}>(device const T*, device const T*, device const float*, device const float*, device float*, uint, uint);\n"
        );
        let pool = unsafe { objc_autoreleasePoolPush() };
        let pipes = gpu.library(&source).and_then(|lib| {
            let pipes = names.iter().map(|n| gpu.pipeline(lib, n).map(|p| (n.clone(), p))).collect::<Result<Vec<_>, _>>();
            unsafe { send!(lib, "release", () -> ()) };
            pipes
        });
        unsafe { objc_autoreleasePoolPop(pool) };
        let parts = net.parts();
        let half = |t: &Tensor| gpu.filled(t.halves());
        let layer = |name: &str| -> Result<Layer, String> {
            let blocks = [3, 2, 1].map(|d| {
                let first: Vec<u32> = parts.iter().filter(|p| p.1 == d).map(|p| p.0 as u32).collect();
                // With the factors of F, which the kernels leave out.
                let weights: Vec<u16> = net.get(&format!("{name}.{d}")).wide().iter().map(|x| half_of(x * factor(d, g))).collect();
                Ok((gpu.filled(&weights)?, gpu.filled(&first)?, first.len()))
            });
            Ok(Layer(blocks.into_iter().collect::<Result<_, String>>()?))
        };
        let mut layers = vec![layer("in")?];
        for q in 0..blocks {
            layers.push(layer(&format!("a{q}"))?);
            layers.push(layer(&format!("b{q}"))?);
        }
        let chunk = |numbers: usize| gpu.buffer((CHUNK + 64) * numbers * 2);
        Ok(Runner {
            layers,
            means: half(net.get("M"))?,
            stats: (0..=blocks).map(|q| gpu.filled(net.get(&format!("P{q}")).floats())).collect::<Result<_, _>>()?,
            consts: (0..blocks).map(|q| half(net.get(&format!("C{q}")))).collect::<Result<_, _>>()?,
            last: half(net.get("W"))?,
            answers: gpu.filled(net.get("Q").floats())?,
            between: [chunk(g * k)?, chunk(g * s)?, chunk(g * h)?, chunk(m.next_multiple_of(8))?, chunk(2)?],
            input: gpu.buffer(room.next_multiple_of(4) * k * g / 24 * 4)?,
            output: gpu.buffer((room + 64) * m * 4)?,
            shape: net.shape,
            room,
            running: Mutex::new(Vec::new()),
            times: Mutex::new([0.0; 2]),
            pipes: pipes?,
            gpu,
        })
    }

    pub fn name(&self) -> &str {
        &self.gpu.name
    }

    pub fn room(&self) -> usize {
        self.room
    }

    #[allow(clippy::mut_from_ref)]
    pub fn input(&self) -> &mut [u32] {
        self.input.slice()
    }

    pub fn output(&self) -> &[f32] {
        self.output.slice()
    }

    fn pipe(&self, name: &str) -> &Pipeline {
        &self.pipes.iter().find(|p| p.0 == name).unwrap().1
    }

    unsafe fn layer(&self, e: &Encoder, kind: &str, at: usize, from: &Buffer, to: &Buffer, n: usize) {
        let out = if kind == "a" { self.shape[3] } else { self.shape[2] };
        for (d, (weights, first, count)) in [3, 2, 1].into_iter().zip(&self.layers[at].0) {
            let (r, j) = plan(d * out);
            for (i, b) in [from, weights, to, first].into_iter().enumerate() {
                e.set(i, b, 0);
            }
            e.go(self.pipe(&format!("{kind}{d}")), [n.div_ceil(8 * r), j, count * d]);
        }
        e.barrier();
    }

    unsafe fn chunk(&self, e: &Encoder, from: usize, n: usize) {
        let [g, k, _, _, m, blocks] = self.shape;
        let [bits, stream, inner, answer, norms] = &self.between;
        e.set(0, &self.input, from * k * g / 24 * 4);
        e.set(1, bits, 0);
        e.set(2, &self.means, 0);
        e.go(self.pipe("enter"), [n.div_ceil(4), 1, 1]);
        e.barrier();
        self.layer(e, "in", 0, bits, stream, n);
        for q in 0..blocks {
            for (i, b) in [stream, &self.stats[q], norms].into_iter().enumerate() {
                e.set(i, b, 0);
            }
            e.go(self.pipe("norm"), [n, 1, 1]);
            self.layer(e, "a", 2 * q + 1, stream, inner, n);
            for (i, b) in [inner, norms, &self.consts[q]].into_iter().enumerate() {
                e.set(i, b, 0);
            }
            e.go(self.pipe("act"), [n, 1, 1]);
            e.barrier();
            self.layer(e, "b", 2 * q + 2, inner, stream, n);
        }
        for (i, b) in [stream, &self.last, answer].into_iter().enumerate() {
            e.set(i, b, 0);
        }
        e.go(self.pipe("leave"), [n.div_ceil(16), 1, 1]);
        e.barrier();
        for (i, b) in [stream, answer, &self.stats[blocks], &self.answers].into_iter().enumerate() {
            e.set(i, b, 0);
        }
        e.set(4, &self.output, from * m * 4);
        e.go(self.pipe("close"), [n, 1, 1]);
        e.barrier();
    }

    /// Hands in the first `n` states of `input`; nothing may be written there before `wait`.
    pub fn start(&self, n: usize) {
        assert!(n <= self.room);
        let mut running = self.running.lock().unwrap();
        assert!(running.is_empty(), "the work before was not waited for");
        self.times.lock().unwrap()[0] = now();
        unsafe {
            let pool = objc_autoreleasePoolPush();
            for piece in (0..n).step_by(CHUNK * TOGETHER) {
                let commands = send!(self.gpu.queue, "commandBuffer", () -> Id);
                send!(commands, "retain", () -> Id);
                let e = Encoder(send!(commands, "computeCommandEncoderWithDispatchType:", (usize) -> Id, 1));
                for from in (piece..n.min(piece + CHUNK * TOGETHER)).step_by(CHUNK) {
                    self.chunk(&e, from, CHUNK.min(n - from));
                }
                send!(e.0, "endEncoding", () -> ());
                send!(commands, "commit", () -> ());
                running.push(Work(commands));
            }
            objc_autoreleasePoolPop(pool);
        }
    }

    /// Until the answers are in `output`.
    pub fn wait(&self) -> Result<(), String> {
        let mut result = Ok(());
        for Work(commands) in self.running.lock().unwrap().drain(..) {
            unsafe {
                let pool = objc_autoreleasePoolPush();
                send!(commands, "waitUntilCompleted", () -> ());
                self.times.lock().unwrap()[1] = send!(commands, "GPUEndTime", () -> f64);
                if send!(commands, "status", () -> usize) == 5 {
                    result = Err(format!("the GPU stopped: {}", message(send!(commands, "error", () -> Id))));
                }
                send!(commands, "release", () -> ());
                objc_autoreleasePoolPop(pool);
            }
        }
        result
    }
}

impl Runner {
    /// Seconds from handing in the last batch to the end of the GPU's work on it.
    pub fn took(&self) -> f64 {
        let [from, to] = *self.times.lock().unwrap();
        to - from
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

/// A number in half precision, rounded; none of them is as large as 65,520.
fn half_of(x: f32) -> u16 {
    let (sign, bits) = ((x.to_bits() >> 16 & 0x8000) as u16, x.abs().to_bits());
    // Below 2^-14 the steps are all of 2^-24.
    if x.abs() < 6.103_515_6e-5 {
        return sign | (x.abs() * 16_777_216.0).round_ties_even() as u16;
    }
    sign | ((bits + 0xFFF + (bits >> 13 & 1) - (112 << 23)) >> 13) as u16
}
