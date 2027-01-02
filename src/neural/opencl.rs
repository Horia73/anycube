//! The network on a graphics card of any make, through OpenCL.
//!
//! The OpenCL library is looked for when the program runs: on a machine
//! without it there is no such engine, and nothing else happens.

use super::cpu::{check, factor};
use super::net::Net;
use super::Engine;
use crate::tables::table_dir;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Handle = *mut c_void;
type Told = unsafe extern "system" fn(Handle, i32, *mut c_void);

/// Where the system keeps the library, and how it opens one.
mod system {
    use super::*;

    #[cfg(unix)]
    extern "C" {
        fn dlopen(name: *const c_char, how: i32) -> Handle;
        fn dlsym(library: Handle, name: *const c_char) -> Handle;
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExA(name: *const c_char, file: Handle, how: u32) -> Handle;
        fn GetProcAddress(library: Handle, name: *const c_char) -> Handle;
    }

    #[cfg(target_os = "macos")]
    const NAMES: &[&CStr] = &[c"/System/Library/Frameworks/OpenCL.framework/OpenCL"];
    #[cfg(all(unix, not(target_os = "macos")))]
    const NAMES: &[&CStr] = &[c"libOpenCL.so.1", c"libOpenCL.so"];

    #[cfg(unix)]
    pub fn open() -> Option<Handle> {
        const NOW: i32 = 2;
        NAMES.iter().map(|n| unsafe { dlopen(n.as_ptr(), NOW) }).find(|h| !h.is_null())
    }

    #[cfg(windows)]
    pub fn open() -> Option<Handle> {
        // Only from the folder of the system, where the drivers put it.
        const SYSTEM32: u32 = 0x800;
        let h = unsafe { LoadLibraryExA(c"OpenCL.dll".as_ptr(), null_mut(), SYSTEM32) };
        (!h.is_null()).then_some(h)
    }

    pub fn find(library: Handle, name: &CStr) -> Option<Handle> {
        #[cfg(unix)]
        let f = unsafe { dlsym(library, name.as_ptr()) };
        #[cfg(windows)]
        let f = unsafe { GetProcAddress(library, name.as_ptr()) };
        (!f.is_null()).then_some(f)
    }
}

/// The functions of the library that are used here.
macro_rules! library {
    ($($name:ident($($t:ty),*) -> $r:ty;)*) => {
        #[allow(non_snake_case)]
        struct Library { $($name: unsafe extern "system" fn($($t),*) -> $r,)* }

        impl Library {
            fn open() -> Option<Library> {
                let h = system::open()?;
                Some(Library { $($name: unsafe {
                    std::mem::transmute::<Handle, unsafe extern "system" fn($($t),*) -> $r>(system::find(h, CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap())?)
                },)* })
            }
        }
    };
}

library! {
    clGetPlatformIDs(u32, *mut Handle, *mut u32) -> i32;
    clGetDeviceIDs(Handle, u64, u32, *mut Handle, *mut u32) -> i32;
    clGetDeviceInfo(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clCreateContext(*const isize, u32, *const Handle, *const c_void, *mut c_void, *mut i32) -> Handle;
    clReleaseContext(Handle) -> i32;
    clCreateCommandQueue(Handle, Handle, u64, *mut i32) -> Handle;
    clReleaseCommandQueue(Handle) -> i32;
    clCreateBuffer(Handle, u64, usize, *mut c_void, *mut i32) -> Handle;
    clReleaseMemObject(Handle) -> i32;
    clCreateProgramWithSource(Handle, u32, *const *const c_char, *const usize, *mut i32) -> Handle;
    clBuildProgram(Handle, u32, *const Handle, *const c_char, *const c_void, *mut c_void) -> i32;
    clGetProgramBuildInfo(Handle, Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clReleaseProgram(Handle) -> i32;
    clCreateKernel(Handle, *const c_char, *mut i32) -> Handle;
    clSetKernelArg(Handle, u32, usize, *const c_void) -> i32;
    clReleaseKernel(Handle) -> i32;
    clEnqueueNDRangeKernel(Handle, Handle, u32, *const usize, *const usize, *const usize, u32, *const Handle, *mut Handle) -> i32;
    clEnqueueWriteBuffer(Handle, Handle, u32, usize, usize, *const c_void, u32, *const Handle, *mut Handle) -> i32;
    clEnqueueReadBuffer(Handle, Handle, u32, usize, usize, *mut c_void, u32, *const Handle, *mut Handle) -> i32;
    clEnqueueMapBuffer(Handle, Handle, u32, u64, usize, usize, u32, *const Handle, *mut Handle, *mut i32) -> *mut c_void;
    clGetEventInfo(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clGetEventProfilingInfo(Handle, u32, usize, *mut c_void, *mut usize) -> i32;
    clSetEventCallback(Handle, i32, Told, *mut c_void) -> i32;
    clReleaseEvent(Handle) -> i32;
    clFlush(Handle) -> i32;
    clFinish(Handle) -> i32;
}

/// What a function said, as a result.
fn fine(code: i32, what: &str) -> Result<(), String> {
    if code == 0 { Ok(()) } else { Err(format!("OpenCL could not {what} ({code})")) }
}

/// A graphics card.
#[derive(Clone)]
pub struct Card {
    library: Arc<Library>,
    device: Handle,
    pub name: String,
    /// Compute units and megahertz.
    pub units: [usize; 2],
    /// The most work items of a group.
    group: usize,
}

// Devices, contexts, queues and buffers may be used from any thread.
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

/// The graphics cards of this machine, those that can multiply the most first.
pub fn cards() -> Vec<Card> {
    const GPU: u64 = 4;
    let Some(library) = Library::open().map(Arc::new) else { return Vec::new() };
    let mut all = Vec::new();
    let (mut platforms, mut count) = ([null_mut(); 8], 0u32);
    if unsafe { (library.clGetPlatformIDs)(8, platforms.as_mut_ptr(), &mut count) } != 0 {
        return all;
    }
    for &p in platforms.iter().take(count as usize) {
        let (mut devices, mut count) = ([null_mut(); 8], 0u32);
        if unsafe { (library.clGetDeviceIDs)(p, GPU, 8, devices.as_mut_ptr(), &mut count) } != 0 {
            continue;
        }
        all.extend(devices.iter().take(count as usize).map(|&device| {
            let mut card = Card { library: library.clone(), device, name: String::new(), units: [0; 2], group: 0 };
            card.name = card.text(0x102B);
            card.units = [card.number(0x1002) as usize, card.number(0x100C) as usize];
            card.group = card.number(0x1004) as usize;
            card
        }));
    }
    all.sort_by_key(|c| std::cmp::Reverse(c.most()));
    all
}

impl Card {
    fn about(&self, what: u32) -> Vec<u8> {
        let mut size = 0;
        unsafe {
            (self.library.clGetDeviceInfo)(self.device, what, 0, null_mut(), &mut size);
            let mut data = vec![0u8; size];
            (self.library.clGetDeviceInfo)(self.device, what, size, data.as_mut_ptr() as Handle, null_mut());
            data
        }
    }

    fn text(&self, what: u32) -> String {
        String::from_utf8_lossy(&self.about(what)).trim_matches(['\0', ' ']).to_string()
    }

    /// A number of 32 or 64 bits.
    fn number(&self, what: u32) -> u64 {
        self.about(what).iter().rev().fold(0, |a, &b| a << 8 | b as u64)
    }

    fn maker(&self) -> String {
        self.text(0x102C)
    }

    /// About how many products it makes in a microsecond; what is called a unit differs between the makers.
    fn most(&self) -> usize {
        let maker = self.maker();
        let lanes = if maker.contains("NVIDIA") || maker.contains("Apple") { 128 } else if maker.contains("Intel") { 8 } else { 64 };
        self.units[0] * self.units[1] * lanes
    }
}

/// What belongs to one network on one card: context, queue, and everything made there.
struct Place {
    card: Card,
    context: Handle,
    queue: Handle,
    buffers: Mutex<Vec<Handle>>,
    kernels: Mutex<Vec<Handle>>,
}

unsafe impl Send for Place {}
unsafe impl Sync for Place {}

impl Place {
    fn new(card: &Card, timed: bool) -> Result<Place, String> {
        let (l, mut code) = (&card.library, 0);
        unsafe {
            let context = (l.clCreateContext)(null(), 1, &card.device, null(), null_mut(), &mut code);
            fine(code, "open the card")?;
            let queue = (l.clCreateCommandQueue)(context, card.device, if timed { 2 } else { 0 }, &mut code);
            let place = Place { card: card.clone(), context, queue, buffers: Mutex::default(), kernels: Mutex::default() };
            fine(code, "open a queue")?;
            Ok(place)
        }
    }

    fn buffer(&self, flags: u64, bytes: usize, data: *const c_void) -> Result<Handle, String> {
        let mut code = 0;
        let b = unsafe { (self.card.library.clCreateBuffer)(self.context, flags, bytes.max(16), data as Handle, &mut code) };
        fine(code, &format!("find {bytes} bytes on the card"))?;
        self.buffers.lock().unwrap().push(b);
        Ok(b)
    }

    /// Memory of the card.
    fn empty(&self, bytes: usize) -> Result<Handle, String> {
        const READ_WRITE: u64 = 1;
        self.buffer(READ_WRITE, bytes, null())
    }

    /// Numbers that stay as they are.
    fn filled(&self, data: &[f32]) -> Result<Handle, String> {
        const READ_ONLY_COPY: u64 = 4 | 32;
        self.buffer(READ_ONLY_COPY, std::mem::size_of_val(data), data.as_ptr() as *const c_void)
    }

    /// Memory of the machine that the card can reach quickly.
    fn near<X>(&self, numbers: usize) -> Result<Near<X>, String> {
        const READ_WRITE_HOST: u64 = 1 | 16;
        let bytes = (numbers * std::mem::size_of::<X>()).max(16);
        let (b, mut code) = (self.buffer(READ_WRITE_HOST, bytes, null())?, 0);
        // Mapped for reading and writing, for as long as the buffer lives.
        let at = unsafe { (self.card.library.clEnqueueMapBuffer)(self.queue, b, 1, 3, 0, bytes, 0, null(), null_mut(), &mut code) };
        fine(code, "reach the memory of the machine")?;
        Ok(Near { at: at as *mut X, numbers })
    }

    /// The program of `net.cl` with what is set for it.
    fn program(&self, set: &[(&str, String)]) -> Result<Handle, String> {
        let l = &self.card.library;
        let source: String = set.iter().map(|(k, v)| format!("#define {k} {v}\n")).collect::<String>() + include_str!("net.cl");
        let (text, mut code) = (source.as_ptr() as *const c_char, 0);
        let options = CString::new("-cl-mad-enable -cl-no-signed-zeros -cl-denorms-are-zero -cl-finite-math-only").unwrap();
        unsafe {
            let program = (l.clCreateProgramWithSource)(self.context, 1, &text, &source.len(), &mut code);
            fine(code, "read the program")?;
            let code = (l.clBuildProgram)(program, 1, &self.card.device, options.as_ptr(), null(), null_mut());
            if code != 0 {
                let mut log = vec![0u8; 1 << 16];
                (l.clGetProgramBuildInfo)(program, self.card.device, 0x1183, log.len(), log.as_mut_ptr() as Handle, null_mut());
                (l.clReleaseProgram)(program);
                return Err(format!("OpenCL could not build the program ({code}): {}", String::from_utf8_lossy(&log).trim_matches(['\0', '\n', ' '])));
            }
            Ok(program)
        }
    }

    fn kernel(&self, program: Handle, name: &str, buffers: &[Handle]) -> Result<Handle, String> {
        let (l, mut code) = (&self.card.library, 0);
        unsafe {
            let k = (l.clCreateKernel)(program, CString::new(name).unwrap().as_ptr(), &mut code);
            fine(code, &format!("find the kernel {name}"))?;
            self.kernels.lock().unwrap().push(k);
            for (i, b) in buffers.iter().enumerate() {
                fine((l.clSetKernelArg)(k, i as u32, std::mem::size_of::<Handle>(), b as *const Handle as *const c_void), "hand a buffer over")?;
            }
            Ok(k)
        }
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let l = &self.card.library;
        unsafe {
            (l.clFinish)(self.queue);
            self.kernels.lock().unwrap().iter().for_each(|&k| {
                (l.clReleaseKernel)(k);
            });
            self.buffers.lock().unwrap().iter().for_each(|&b| {
                (l.clReleaseMemObject)(b);
            });
            (l.clReleaseCommandQueue)(self.queue);
            (l.clReleaseContext)(self.context);
        }
    }
}

/// Memory of the machine, for as long as its `Place` is there.
struct Near<X> {
    at: *mut X,
    numbers: usize,
}

/// How the work of a layer is cut: states and channels that a work item makes, and the items of a group along both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub item: [usize; 2],
    pub group: [usize; 2],
}

/// How the work is cut for a card.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// States that go through the layers together.
    pub chunk: usize,
    /// Neighbouring states that the steps between the layers work on.
    pub beside: usize,
    /// Keep the numbers between the layers in single precision.
    pub single: bool,
    /// For the first layer, the two of a block, and the last.
    pub cuts: [Cut; 4],
}

/// Cuts worth a try, the numbers of a `Cut` one after the other. The first is the best for cards of NVIDIA; cards with fewer registers
/// want smaller pieces.
const CUTS: [[usize; 4]; 7] = [[8, 8, 8, 4], [4, 8, 8, 4], [8, 4, 8, 8], [8, 4, 16, 4], [4, 4, 16, 4], [4, 4, 32, 1], [4, 16, 16, 2]];

impl Shape {
    /// The shape for a card: known for those of NVIDIA, for others tried out once and kept in a file beside the tables.
    pub fn of(card: &Card, net: &Net) -> Shape {
        if card.maker().contains("NVIDIA") {
            return Shape::default();
        }
        // Another driver or other kernels may want another shape.
        let sum = include_bytes!("net.cl").iter().fold(0u32, |a, &b| a.wrapping_mul(16_777_619) ^ b as u32);
        let (file, key) = (table_dir().join("opencl.txt"), format!("{} {} {sum:08x}:", card.name, card.text(0x102D)));
        let known = std::fs::read_to_string(&file).unwrap_or_default();
        let read = |l: &str| -> Option<[usize; 4]> { l.strip_prefix(&key)?.split_whitespace().map(|x| x.parse().ok()).collect::<Option<Vec<_>>>()?.try_into().ok() };
        if let Some(cut) = known.lines().find_map(read).filter(|c| CUTS.contains(c)) {
            return Shape::cut(cut);
        }
        let speed = |cut: [usize; 4]| Runner::new(card, net, 4096, &Shape::cut(cut), false).and_then(|r| Engine::OpenCl(r).speed()).unwrap_or(0.0);
        let (fastest, best) = CUTS.into_iter().map(|c| (speed(c), c)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        if fastest > 0.0 {
            let line = format!("{key} {}\n", best.map(|x| x.to_string()).join(" "));
            // Without the file it is only tried out again.
            let _ = std::fs::create_dir_all(table_dir()).and_then(|()| std::fs::write(&file, known + &line));
        }
        Shape::cut(best)
    }

    fn cut([r, c, states, tiles]: [usize; 4]) -> Shape {
        Shape { cuts: [Cut { item: [r, c], group: [states, tiles] }; 4], ..Shape::default() }
    }
}

impl Default for Shape {
    fn default() -> Shape {
        let cut = Cut { item: [8, 8], group: [8, 4] };
        // Two states beside each other: of 48 symmetries four would be more numbers than a card of NVIDIA has registers for.
        Shape { chunk: 2048, beside: 2, single: false, cuts: [cut; 4] }
    }
}

/// One step of a chunk: its kernel, for how many states one work item is, the items along the other side, and the size of a group.
struct Step {
    name: &'static str,
    kernel: Handle,
    states: usize,
    others: usize,
    group: Option<[usize; 2]>,
    /// Place of the argument that says where the chunk begins.
    offset: Option<u32>,
}

/// When a batch was done, as the card says.
type Done = Mutex<Option<Instant>>;

/// Called by the driver when the answers of a batch are there.
unsafe extern "system" fn done(_: Handle, _: i32, at: *mut c_void) {
    *Arc::from_raw(at as *const Done).lock().unwrap() = Some(Instant::now());
}

/// A network ready to run on a card.
pub struct Runner {
    steps: Vec<Step>,
    shape: Shape,
    bits: Handle,
    says: Handle,
    input: Near<u32>,
    output: Near<f32>,
    words: usize,
    answers: usize,
    room: usize,
    place: Place,
    /// By step, the seconds that the card spent on it, if it was asked to tell.
    spent: Mutex<Vec<(&'static str, Handle)>>,
    timed: bool,
    /// The batch under way: when it began, when it was done, and its last piece of work once that is handed in.
    running: Mutex<Option<(Instant, Arc<Done>, Handle)>>,
    /// Seconds of the last batch.
    took: Mutex<f64>,
}

unsafe impl Send for Runner {}
unsafe impl Sync for Runner {}

impl Runner {
    /// Ready for batches of up to `room` states, in the shape that suits the card.
    pub fn open(card: &Card, net: &Net, room: usize) -> Result<Runner, String> {
        Runner::new(card, net, room, &Shape::of(card, net), false)
    }

    pub fn new(card: &Card, net: &Net, room: usize, shape: &Shape, timed: bool) -> Result<Runner, String> {
        check(net)?;
        let [g, k, s, h, m, blocks] = net.shape;
        let place = Place::new(card, timed)?;
        let (n, size) = (shape.chunk, if shape.single { 4 } else { 2 });
        let words = k * g / 24;
        let whole = room.next_multiple_of(n);
        let set = |more: Vec<(&'static str, String)>| -> Vec<(&'static str, String)> {
            let mut all = vec![("N", n.to_string()), ("G", g.to_string())];
            if shape.single {
                all.push(("SINGLE", String::new()));
            }
            all.extend(more);
            all
        };
        let parts = net.parts();
        let list = |f: &dyn Fn(usize, usize) -> usize| parts.iter().flat_map(|&(first, d)| std::iter::repeat_n(f(first, d).to_string(), d * d)).collect::<Vec<_>>().join(",");
        let (first, dim) = (list(&|f, _| f), list(&|_, d| d));
        // The program of a layer, and how many tiles it has.
        let layer = |cut: &Cut, from: usize, to: usize, kind: &'static str, tables: [&str; 2]| -> Result<(Handle, usize), String> {
            let mut all = set(vec![("LAYER", String::new()), ("IN", from.to_string()), ("OUT", to.to_string()), ("R", cut.item[0].to_string()), ("C", cut.item[1].to_string())]);
            all.extend([("GROUP_STATES", cut.group[0].to_string()), ("GROUP_TILES", cut.group[1].to_string()), ("FIRST", tables[0].into()), ("DIM", tables[1].into())]);
            all.push((kind, String::new()));
            Ok((place.program(&all)?, g * to / cut.item[1]))
        };
        let [enters, a, b, leaves] = &shape.cuts;
        let wide = m.next_multiple_of(leaves.item[1]);
        // The last layer makes a part of the answers from every entry.
        let (each, one) = ((0..g).map(|i| i.to_string()).collect::<Vec<_>>().join(","), vec!["1"; g].join(","));
        let programs = [layer(enters, k, s, "FRESH", [&first, &dim])?, layer(a, s, h, "FRESH", [&first, &dim])?, layer(b, h, s, "ADD", [&first, &dim])?, layer(leaves, s, wide, "PARTS", [&each, &one])?];
        // Groups of at most 256 items, which every card takes, and of 32 or 64 where the numbers allow it.
        let (by_entry, by_answer) = (192 / g, 1 << (256 / m).ilog2());
        let mut numbers = vec![("K", k), ("S", s), ("H", h), ("M", m), ("WIDE", wide), ("V", shape.beside), ("GROUP_SPREAD", by_entry), ("GROUP_CLOSE", by_answer)];
        let rest = place.program(&set(numbers.drain(..).map(|(name, x)| (name, x.to_string())).collect()))?;
        let weights = |name: &str, from: usize, to: usize| -> Result<Handle, String> {
            let all = [1, 2, 3].map(|d| net.get(&format!("{name}.{d}")).wide());
            let mut seen = [0; 3];
            let mut w = Vec::with_capacity(g * from * to);
            for &(_, d) in &parts {
                let size = d * d * from * to;
                w.extend(all[d - 1][seen[d - 1]..][..size].iter().map(|x| x * factor(d, g)));
                seen[d - 1] += size;
            }
            place.filled(&w)
        };
        let last = {
            let (w, columns) = (net.get("W").wide(), m.next_multiple_of(8));
            let at = |i: usize, j: usize| if j < m { w[i * columns + j] } else { 0.0 };
            place.filled(&(0..g * s).flat_map(|i| (0..wide).map(move |j| (i, j))).map(|(i, j)| at(i, j)).collect::<Vec<_>>())?
        };
        let between = |channels: usize| place.empty(n * channels * size);
        let (first_in, stream, inner, answer) = (between(g * k)?, between(g * s)?, between(g * h)?, place.empty(n * g * wide * 4)?);
        let (bits, says, spreads) = (place.empty(whole * words * 4)?, place.empty(whole * m * 4)?, place.empty(n * 8)?);
        let product = |name, at: usize, buffers: [Handle; 3]| -> Result<Step, String> {
            let (cut, (program, tiles)) = (&shape.cuts[at], programs[at]);
            Ok(Step { name, kernel: place.kernel(program, "layer", &buffers)?, states: cut.item[0], others: tiles, group: Some(cut.group), offset: None })
        };
        let other = |name: &'static str, others: usize, buffers: &[Handle], group: Option<[usize; 2]>, offset: Option<u32>| -> Result<Step, String> {
            Ok(Step { name, kernel: place.kernel(rest, name, buffers)?, states: shape.beside, others, group, offset })
        };
        let stats = |q: usize| place.filled(&net.get(&format!("P{q}")).wide());
        let mut steps = vec![other("enter", k, &[bits, place.filled(&net.get("M").wide())?, first_in], None, Some(3))?, product("in", 0, [first_in, weights("in", k, s)?, stream])?];
        for q in 0..blocks {
            steps.push(other("spread", g, &[stream, stats(q)?, spreads], Some([by_entry, g]), None)?);
            steps.push(product("a", 1, [stream, weights(&format!("a{q}"), s, h)?, inner])?);
            steps.push(other("act", h, &[inner, spreads, place.filled(&net.get(&format!("C{q}")).wide())?], None, None)?);
            steps.push(product("b", 2, [inner, weights(&format!("b{q}"), h, s)?, stream])?);
        }
        steps.push(other("spread", g, &[stream, stats(blocks)?, spreads], Some([by_entry, g]), None)?);
        steps.push(product("leave", 3, [stream, last, answer])?);
        steps.push(other("close", m, &[answer, spreads, place.filled(net.get("Q").floats())?, says], Some([by_answer, m]), Some(4))?);
        let programs: Vec<Handle> = programs.iter().map(|p| p.0).chain([rest]).collect();
        // The kernels keep what they need of their programs.
        programs.iter().for_each(|&p| unsafe {
            (card.library.clReleaseProgram)(p);
        });
        Ok(Runner { steps, shape: shape.clone(), bits, says, input: place.near(room * words)?, output: place.near(room * m)?, words, answers: m, room, place, spent: Mutex::default(), timed, running: Mutex::default(), took: Mutex::default() })
    }

    pub fn name(&self) -> &str {
        &self.place.card.name
    }

    /// The most states of a batch.
    pub fn room(&self) -> usize {
        self.room
    }

    #[allow(clippy::mut_from_ref)]
    pub fn input(&self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.input.at, self.input.numbers) }
    }

    pub fn output(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.output.at, self.output.numbers) }
    }

    fn step(&self, step: &Step, from: usize, n: usize) -> Result<(), String> {
        let (l, mut event) = (&self.place.card.library, null_mut());
        let whole = n.next_multiple_of(step.states * step.group.map_or(1, |g| g[0]));
        let global = [whole / step.states, step.others];
        let local = step.group.as_ref().map_or(null(), |g| g.as_ptr());
        unsafe {
            if let Some(i) = step.offset {
                fine((l.clSetKernelArg)(step.kernel, i, 4, &(from as i32) as *const i32 as *const c_void), "hand a number over")?;
            }
            let told = if self.timed { &mut event as *mut Handle } else { null_mut() };
            fine((l.clEnqueueNDRangeKernel)(self.place.queue, step.kernel, 2, null(), global.as_ptr(), local, 0, null(), told), &format!("start the step {}", step.name))?;
        }
        if self.timed {
            self.spent.lock().unwrap().push((step.name, event));
        }
        Ok(())
    }

    /// Hands in the first `n` states of `input`; nothing may be written there before `wait`.
    pub fn start(&self, n: usize) -> Result<(), String> {
        assert!(n <= self.room);
        if n == 0 {
            return Ok(());
        }
        let (l, q) = (&self.place.card.library, self.place.queue);
        let (ended, mut last) = (Arc::new(Done::default()), null_mut());
        *self.running.lock().unwrap() = Some((Instant::now(), ended.clone(), null_mut()));
        unsafe {
            fine((l.clEnqueueWriteBuffer)(q, self.bits, 0, 0, n * self.words * 4, self.input.at as *const c_void, 0, null(), null_mut()), "send the states")?;
            for from in (0..n).step_by(self.shape.chunk) {
                for step in &self.steps {
                    self.step(step, from, self.shape.chunk.min(n - from))?;
                }
                fine((l.clFlush)(q), "start")?;
            }
            fine((l.clEnqueueReadBuffer)(q, self.says, 0, 0, n * self.answers * 4, self.output.at as *mut c_void, 0, null(), &mut last), "fetch the answers")?;
            let to = Arc::into_raw(ended);
            if (l.clSetEventCallback)(last, 0, done, to as *mut c_void) != 0 {
                drop(Arc::from_raw(to));
            }
            self.running.lock().unwrap().iter_mut().for_each(|r| r.2 = last);
            fine((l.clFlush)(q), "start")
        }
    }

    /// Until the answers are in `output`.
    pub fn wait(&self) -> Result<(), String> {
        let l = &self.place.card.library;
        let finished = fine(unsafe { (l.clFinish)(self.place.queue) }, "finish");
        let Some((begun, ended, last)) = self.running.lock().unwrap().take() else { return finished };
        // The word of the driver may come after the answers.
        let ended = ended.lock().unwrap().unwrap_or_else(Instant::now);
        *self.took.lock().unwrap() = (ended - begun).as_secs_f64();
        // Some drivers say only of the piece of work itself that it failed: how it stands is then below zero.
        let mut stands = 0i32;
        if !last.is_null() {
            unsafe {
                (l.clGetEventInfo)(last, 0x11D3, 4, &mut stands as *mut i32 as *mut c_void, null_mut());
                (l.clReleaseEvent)(last);
            }
        }
        finished.and(fine(stands.min(0), "fetch the answers"))
    }

    /// Seconds from `start` of the last batch until its answers were there.
    pub fn took(&self) -> f64 {
        *self.took.lock().unwrap()
    }

    /// Seconds that the card spent on every kind of step since the last time it was asked.
    pub fn spent(&self) -> Vec<(&'static str, f64)> {
        let l = &self.place.card.library;
        let mut all: Vec<(&'static str, f64)> = Vec::new();
        for (name, event) in self.spent.lock().unwrap().drain(..) {
            let time = |what: u32| {
                let mut t = 0u64;
                unsafe { (l.clGetEventProfilingInfo)(event, what, 8, &mut t as *mut u64 as Handle, null_mut()) };
                t
            };
            let seconds = (time(0x1283).saturating_sub(time(0x1282))) as f64 * 1e-9;
            unsafe { (l.clReleaseEvent)(event) };
            match all.iter_mut().find(|x| x.0 == name) {
                Some(x) => x.1 += seconds,
                None => all.push((name, seconds)),
            }
        }
        all
    }
}
