// The application: one cube to enter, turn, solve and follow.
//
// `mount(root, options)` builds it inside an element of the hosting page.
// What differs from host to host comes in as options, never as text here:
//
//   top        nodes for the bar at the top (a host's own links and words)
//   playMax    the largest cube drawn and turned by hand (50 unless given)
//   overLimit  (size, largest) => what to say about a cube larger than the
//              solver behind the page takes, as text or nodes
//
// What the solver behind the page can do (largest size, time cap) is read
// from its `/api/config`.

import { CameraScanner } from "./camera.js";
import { BLACK_STICKER, named, oppositeCentres, STICKERS } from "./colour.js";
import { CubeModel, FACE_LETTERS, scrambleLength, ScrambleError } from "./cube-model.js";
import { BLANK, CubeView } from "./cube-view.js";
import { APP_HTML } from "./markup.js";
import { MEASURED } from "./measured.js";
import { FACE_NAMES, PaintEditor } from "./paint.js";
import { MAX_SPEED, MIN_SPEED, Player } from "./player.js";
// (`arrange` here is the page's own layout; the scan's is `placed`.)
import { arrange as placed, assembleScan, reviewStickers } from "./scan-fit.js";
import { Solver } from "./solver.js";
import { ViewCube } from "./view-cube.js";

// Cubes larger than this are entered as scrambles: nobody paints, or shows
// a camera, 384 stickers and more.
const PAINT_MAX = 7;

const TOP_COLOUR = "anycube.top-colour";
const SCAN_ORIENTATION = "anycube.scan-orientation";
// Turning the cube 180° with the front held fixed exchanges both pairs.
const YELLOW_TOP = [3, 4, 2, 0, 1, 5].map((face) => STICKERS[face]);
const CENTRE_PROBLEM = "The centre colours don't form opposite pairs: white (or black) and yellow, red and orange, green and blue.";
const SCAN_REVIEW_NOTE = "Check the outlined stickers first. Pick the right colour, then tap a sticker to correct it.";
const SCAN_RETAKE_NOTE = "The scan could not be reconstructed. Compare the colours in Paint or retake the scan.";

const el = (tag, attrs = {}, children = []) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
};

const name = (n) => `${n}x${n}x${n}`;
const count = (k, thing) => `${k} ${thing}${k === 1 ? "" : "s"}`;

// What each way of being impossible means, in words for someone holding a
// cube, and in a few words for the line above Solve.
const IMPOSSIBLE = {
  colour_count: ["Too many of one colour", "The colours do not add up: each belongs on the same number of stickers."],
  fixed_centres: ["A middle sticker has the wrong colour", "On a cube of odd size the middle sticker of each face never moves, so it must have the colour of its own face."],
  centre_colours: ["Too many centres of one colour", "The centre stickers are not a set that exists: some ring of centres has too many of one colour."],
  bad_corner: ["A corner that no cube has", "One corner shows colours that no corner piece has. Look for a wrong sticker on a corner."],
  duplicate_corner: ["The same corner twice", "The same corner piece appears twice, so another is missing. One corner sticker is wrong."],
  twisted_corner: ["One corner is twisted", "One corner is twisted in its place: the three stickers of a corner are in the wrong order."],
  bad_edge: ["An edge that no cube has", "One edge piece shows colours that no edge has. Look for a wrong sticker on an edge."],
  duplicate_edge: ["The same edge twice", "The same edge piece appears twice, so another is missing. One edge sticker is wrong."],
  flipped_edge: ["One edge is flipped", "One edge is flipped in its place: its two stickers are exchanged."],
  swapped_pieces: ["Two pieces are exchanged", "Two pieces have changed places, which no sequence of turns does: two corners, or two edges, are exchanged."],
};

const CAMERA_PROBLEMS = {
  NotAllowedError: "The browser did not allow the camera. Allow it for this page in the address bar, or paint the cube instead.",
  NotFoundError: "No camera was found on this device. Paint the cube instead.",
  NotReadableError: "The camera is in use by another program. Close it there and try again.",
  OverconstrainedError: "The camera could not be opened with these settings. Paint the cube instead.",
  InsecureContextError: "Browsers give a page the camera only over https. Open the page by its https address.",
  NotSupportedError: "This browser does not give pages a camera. Paint the cube instead.",
};

// What the engines and the speeds are, for their "i".
const CHOICES = {
  classic: ["Classic engine", "Searches written by hand, over tables of exact distances. It runs on the processor."],
  neural: ["Neural engine", "Networks that taught themselves which turn leads back steer the search, and exact tables end it. Shorter solutions; it runs on the graphics card and the processor together where it can."],
  fast: ["Fast", "The shortest wait."],
  normal: ["Normal", "Looks at several times as many ways, for fewer moves."],
  deep: ["Deep", "Takes its time for the fewest moves it can find: up to minutes on a hard cube."],
};

const FAILURES = {
  queue_full: "The server is busy",
  rate_limited: "Too many solves in a short time",
  too_many_jobs: "You already have solves waiting",
  timeout: "The search took too long",
  network: "No connection to the server",
  shutting_down: "The server is restarting",
};

export async function mount(root, options = {}) {
  root.innerHTML = APP_HTML;
  const $ = (id) => root.querySelector(`#${id}`);
  if (options.top) $("top-extra").append(options.top);

  // The largest cube the page draws and lets a hand turn. Measured on a
  // laptop (M1 Pro, a canvas of 1100 pixels): a frame with layers mid-turn
  // takes 5 ms at 20x20x20, 9 ms at 30, 22 ms at 50, 60 ms at 75 and 145 ms
  // at 101. Up to 50 a layer follows the finger.
  const PLAY_MAX = options.playMax ?? 50;

  const canvas = $("cube");
  const cubeLabel = canvas.getAttribute("aria-label");
  const view = new CubeView(canvas);
  const player = new Player(view);
  view.busy = () => player.moving;
  const solver = new Solver();
  let ready = false;
  let defaultPalette = STICKERS;
  let scanOrientation = "capture";
  try {
    if (localStorage.getItem(TOP_COLOUR) === "yellow") defaultPalette = YELLOW_TOP;
    if (localStorage.getItem(SCAN_ORIENTATION) === "standard") scanOrientation = "standard";
  } catch {
    // Storage can be disabled. The choice still works for this visit.
  }

  const state = {
    size: 3,
    model: new CubeModel(3),
    tab: "scramble", // the tab in view
    input: "scramble", // where the cube comes from: "scramble", "paint" or "camera"
    mode: null, // the speed and the engine that were chosen: none, and the solver's own choice for the size holds
    engine: null,
    scramble: { moves: [], problem: null },
    scramblePlayback: false,
    painted: new Map(), // size -> { facelets, palette, review? }
    carried: null, // the scramble's cube as it stood when Paint was last left for it (see setTab)
    shows: "scramble", // whose cube is on screen, with any solution of it: the scramble's or the painted one
    scan: null, // while the camera reads a cube: the colours seen so far, per facelet
    job: null, // an AbortController while a solve is under way
    ticker: 0,
    solution: null,
    valid: false, // whether the cube as entered can be solved
    detail: null, // what is wrong with it, at length, for the line over the cube
    result: null, // how the last solve went, for the same line
  };

  const narrow = window.matchMedia("(max-width: 759px)");

  // ------------------------------------------------- kept over a reload

  // A reload restores the cube, its input and how far playback had got.
  // A new tab starts afresh.
  const KEPT = "anycube.page";
  let keeping = false; // not before the page has started: a reload then keeps what was kept
  let keepSoon = 0;

  function keep() {
    if (!keeping) return;
    const { size, model, solution } = state;
    const p = size <= PAINT_MAX ? state.painted.get(size) : null;
    const page = {
      v: 1,
      size,
      input: state.input,
      tab: state.tab,
      mode: state.mode,
      engine: state.engine,
      speed: player.speed,
      scramble: $("scramble").value,
      scramblePlayback: state.scramblePlayback,
      painted: p
        ? { facelets: Array.from(p.facelets), palette: p.palette, followsDefault: p.palette === defaultPalette,
            review: p.review?.active ? p.review.stickers : undefined, capture: p.capture,
            note: $("paint-note").textContent }
        : null,
      carried: state.carried,
      shows: state.shows,
      solution: solution
        ? { moves: model.names(solution.moves), parts: solution.parts ?? [], label: solution.label ?? "", optimal: !!solution.optimal, found: solution.found ?? solution.moves.length }
        : null,
      position: player.position,
      turns: {
        partial: model.names(player.partial?.made ?? []),
        detour: model.names(player.detour),
      },
      rot: Array.from(view.rot),
    };
    try {
      sessionStorage.setItem(KEPT, JSON.stringify(page));
    } catch {
      // No storage here: a reload starts afresh.
    }
  }

  function keepLater() {
    clearTimeout(keepSoon);
    keepSoon = setTimeout(keep, 250);
  }

  const viewCube = new ViewCube($("view-cube"), (direction) => view.lookAlong(direction));
  viewCube.update(view.rot);
  view.onorientation = (rot) => {
    viewCube.update(rot);
    keepLater();
  };

  function showPalette(palette) {
    viewCube.setPalette(palette);
    view.setColours({ palette });
  }

  // What was kept, with the cube it shows worked out: null if there is
  // nothing, or if it does not hold together.
  function kept() {
    try {
      const page = JSON.parse(sessionStorage.getItem(KEPT) ?? "null");
      if (page?.v !== 1 || !Number.isInteger(page.size) || page.size < 2 || page.size > PLAY_MAX) return null;
      if (!["scramble", "paint", "camera"].includes(page.input)) return null;
      const model = new CubeModel(page.size);
      const scramble = model.normalise(String(page.scramble ?? "")).moves;
      let palette = defaultPalette;
      let start = model.applyAll(model.solved(), scramble);
      if (page.painted) {
        if (page.painted.facelets?.length !== model.count || page.painted.palette?.length !== 6) return null;
        page.painted.facelets = model.withCentres(Uint8Array.from(page.painted.facelets));
      }
      if (page.input !== "scramble" && page.painted && page.size <= PAINT_MAX && page.shows !== "scramble") {
        start = page.painted.facelets;
        palette = page.painted.followsDefault ? defaultPalette : page.painted.palette;
      }
      const scramblePlayback = page.scramblePlayback === true && page.input === "scramble" && scramble.length > 0;
      let moves = [];
      if (scramblePlayback) {
        page.solution = null;
        start = model.solved();
        moves = scramble;
      } else if (page.solution) {
        moves = model.parse(String(page.solution.moves), { slices: true });
        // A solution is kept only with the cube it solves.
        if (!model.isSolved(model.applyAll(start, moves))) {
          page.solution = null;
          moves = [];
        }
      }
      const position = Math.max(0, Math.min(moves.length, Math.round(Number(page.position) || 0)));
      const turns = position < moves.length
        ? { partial: model.parse(page.turns?.partial ?? "", { slices: true }), detour: model.parse(page.turns?.detour ?? "", { slices: true }) }
        : { partial: [], detour: [] };
      const rot = Array.isArray(page.rot) && page.rot.length === 9 && page.rot.every(Number.isFinite) ? page.rot : null;
      const shown = model.applyAll(start, [...moves.slice(0, position), ...turns.partial, ...turns.detour]);
      return { ...page, scramblePlayback, model, start, palette, moves, position, turns, rot, shown };
    } catch {
      return null;
    }
  }

  // The first thing drawn is the cube as it was: before anything is asked
  // of a server or a solver, and with nothing else drawn before it.
  view.waiting = true;
  let page = kept();
  if (page) {
    showPalette(page.palette);
    if (page.rot) view.rot = page.rot;
    view.setCube(page.size, page.shown);
    view.waiting = false;
    view.draw();
  }

  // -------------------------------------------------------------- colours

  function themeColours() {
    const css = getComputedStyle(root);
    const get = (v) => css.getPropertyValue(v).trim();
    view.setColours({ body: get("--cube-body"), inside: get("--cube-inside"), blank: get("--cube-blank") });
  }
  themeColours();
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", themeColours);

  // --------------------------------------------------------------- layout

  // Everything has one place and keeps it: the cube and its playback on one
  // side, the input, the solution and Solve on the other. On a narrow
  // screen the sizes go into the bar at the top and the solution into a tab
  // of its own. While the camera reads a cube its picture takes the stage,
  // and the cube being filled in sits where the solution will be.
  function arrange() {
    const sizes = root.querySelector(".size-row");
    if (narrow.matches) {
      root.querySelector(".top").insertBefore(sizes, $("top-extra"));
      $("panel-moves").append($("solution"));
    } else {
      root.querySelector(".panel").prepend(sizes);
      $("panel-lower").prepend($("solution"));
      if (state.tab === "moves") setTab(state.input);
    }
    placeCube();
  }

  function placeCube() {
    const scanning = scanner.running;
    const host = scanning ? (narrow.matches ? $("scan-slot-narrow") : $("scan-slot")) : $("stage");
    if (canvas.parentElement !== host) host.prepend(canvas);
    canvas.setAttribute("aria-label", scanning ? "The cube from your perspective. The outline marks the face to point towards the camera. Drag or use the arrow keys to look around." : cubeLabel);
    $("stage").classList.toggle("scanning", scanning);
    $("panel-lower").classList.toggle("scanning", scanning);
    $("camera-frame").hidden = !scanning;
    $("camera-scan").hidden = !scanning;
    $("camera-intro").hidden = scanning;
  }

  // -------------------------------------------- the line over the cube

  function drawStatus(kind, text, more = "", extra = null) {
    const box = $("status");
    clearInterval(state.ticker);
    if (!kind) {
      box.hidden = true;
      drawWait(null);
      return;
    }
    box.hidden = false;
    box.className = `status ${kind}`;
    if (kind !== "busy") drawWait(null);
    const mark =
      kind === "busy"
        ? el("span", { class: "busy", "aria-hidden": "true" }, [el("i"), el("i"), el("i"), el("i")])
        : el("span", { class: "mark", "aria-hidden": "true", text: kind === "good" ? "✓" : "!" });
    const body = el("p", { class: "text" });
    body.append(...(Array.isArray(text) ? text : [text]));
    box.replaceChildren(mark, body);
    if (more) box.append(el("p", { class: "more-line", text: more }));
    if (extra) box.append(extra);
  }

  // While a solve is under way the same is said large where the solution
  // will be: a place in the line is not to be missed.
  function drawWait(title, more = "", extra = null) {
    const box = $("wait");
    $("solution").classList.toggle("waiting", Boolean(title));
    box.hidden = !title;
    if (!title) return box.replaceChildren();
    const head = el("p", { class: "wait-title" });
    head.append(...(Array.isArray(title) ? title : [title]));
    box.replaceChildren(head);
    if (extra) box.append(extra);
    if (more) box.append(el("p", { class: "wait-more", text: more }));
  }

  // What it says when no solve is under way: what is wrong with the cube
  // at length, else how the last solve went, else nothing.
  function restStatus() {
    if (state.job) return;
    if (state.detail) drawStatus("bad", state.detail);
    else if (state.result) drawStatus(...state.result);
    else drawStatus(null);
  }

  // ------------------------------------------- the line above Solve

  // Whether the cube as it stands can be solved, in a few words, always in
  // view; Solve works only when it can.
  function setValid(kind, text, title = "") {
    const line = $("valid");
    line.className = `valid ${kind}`;
    line.replaceChildren(...(Array.isArray(text) ? text : [text]));
    // The line is one line long; its whole text, or the longer explanation, is there on hover.
    line.title = title || line.textContent;
    state.valid = kind === "ok";
    setBusy(!!state.job);
  }

  // ---------------------------------------------------------------- input

  // The painted cube of a size. The middle of each face of an odd cube
  // names the face, whatever way the cube came to be here.
  function painted(n = state.size) {
    let p = state.painted.get(n);
    if (!p) {
      p = { facelets: new CubeModel(n).solved(), palette: defaultPalette };
      state.painted.set(n, p);
    }
    p.facelets = new CubeModel(n).withCentres(p.facelets);
    return p;
  }

  function solvable(n = state.size) {
    return solver.inBrowser(n) || (!solver.config.offline && n <= solver.config.max_size);
  }

  // The cube as entered: what to send to a solver and what to show, or what is wrong with it.
  function entered() {
    const { model, size } = state;
    if (state.scan || scanner.running) {
      return { problem: state.scan ? "Capture all six faces first" : "Show one complete face to detect the cube size", start: new Uint8Array(model.count).fill(BLANK), palette: defaultPalette };
    }
    if (state.input === "scramble") {
      if (state.scramble.problem) return { problem: state.scramble.problem, start: model.solved(), palette: defaultPalette };
      const moves = state.scramble.moves;
      return { kind: "moves", input: model.names(moves), start: model.applyAll(model.solved(), moves), palette: defaultPalette, moves: moves.length };
    }
    const p = painted();
    const cube = { start: p.facelets, palette: p.palette };
    if (size % 2 === 1 && !oppositeCentres(p.palette)) {
      return { ...cube, problem: `${CENTRE_PROBLEM} Scan the cube again.` };
    }
    const nn = size * size;
    const placed = new Array(6).fill(0);
    let blank = 0;
    for (const c of p.facelets) c === BLANK ? blank++ : placed[c]++;
    if (blank > 0) {
      cube.problem = `${count(blank, "sticker")} not painted yet`;
    } else if (placed.some((k) => k !== nn)) {
      const over = placed.findIndex((k) => k > nn);
      cube.problem = `Too many of one colour: ${placed[over]} of ${nn}`;
    } else {
      cube.kind = "facelets";
      cube.input = model.toText(p.facelets);
    }
    return cube;
  }

  function showScanReview() {
    const review = state.painted.get(state.size)?.review;
    const stickers = review?.active && state.input !== "scramble" && !state.scan ? review.stickers : null;
    view.setScanReview(stickers);
    paint.setScanReview(stickers);
  }

  function lookAtReview(review) {
    const face = Math.floor(review.stickers[0] / (state.size * state.size));
    paint.select(face);
  }

  // Shows the cube as entered, or loads the scramble for playback from
  // solved. Either way, discard the previous solution and validate the input.
  let checking = 0;
  function show(scramblePlayback = false, solveScan = false) {
    state.job?.abort();
    state.job = null;
    state.solution = null;
    state.scramblePlayback = scramblePlayback;
    state.result = null;
    state.detail = null;
    const cube = entered();
    showPalette(cube.palette);
    state.shows = state.input === "scramble" ? "scramble" : "painted";
    view.setRaw(state.scan);
    showScanReview();
    renderMoves();
    if (scramblePlayback) player.load(state.model, state.model.solved(), state.scramble.moves);
    else player.load(state.model, cube.start, []);
    restStatus();
    judge(cube, solveScan);
    keepLater();
  }

  // The tab changed and the cube on screen is the one the new tab is about:
  // it stays as it is, a solution and how far it was played with it. Only
  // what the tab says about it is brought up to date.
  function stay() {
    const cube = entered();
    showScanReview();
    restStatus();
    judge(cube);
    keepLater();
  }

  async function judge(cube, solveScan = false) {
    const mine = ++checking;
    const { size } = state;
    const where = solver.where(size, choice().mode);
    const good = (what) => [el("b", { text: "Valid" }), ` · ${what} · ${where}`];
    if (cube.problem) {
      setValid("bad", cube.problem);
      return;
    }
    if (!solvable(size)) {
      const largest = solver.config.offline ? 3 : solver.config.max_size;
      setValid("play", options.overLimit?.(size, largest) ?? `Larger than the ${name(largest)} solved here: this one is for playing.`);
      return;
    }
    if (cube.kind === "moves") {
      // The moves are those of the scramble as written, not how far the cube is from solved.
      setValid("ok", cube.moves ? good(`a scramble of ${count(cube.moves, "move")}`) : "Solved already: turn it, or scramble it");
      return;
    }
    // Painted or scanned: every piece is looked at before Solve may be pressed.
    // The check is back at once as a rule; only one that takes a moment is
    // said, so that the line and the button do not blink at every change.
    const slow = setTimeout(() => {
      if (mine === checking) setValid("wait", "Checking the cube…");
    }, 400);
    const error = await solver.check(size, "facelets", cube.input);
    clearTimeout(slow);
    if (mine !== checking) return;
    const paintedCube = state.painted.get(size);
    const review = paintedCube?.review;
    if (!error) {
      setValid("ok", good("every piece checked"));
      if (review) {
        delete paintedCube.review;
        if (review.active) {
          $("paint-note").textContent = "Every piece checks out. Compare the scan against your cube before solving.";
          showScanReview();
          keepLater();
        }
      }
      if (solveScan) void solve();
    } else if (error.impossible) {
      const [brief, long] = IMPOSSIBLE[error.code] ?? [error.message, error.message];
      setValid("bad", `Cannot be solved: ${brief.toLowerCase()}`, long);
      state.detail = problemNodes(error);
      restStatus();
      if (review && !review.active) {
        review.active = true;
        $("paint-note").textContent = SCAN_REVIEW_NOTE;
        showScanReview();
        if (state.tab === "paint") lookAtReview(review);
        keepLater();
      }
    } else {
      setValid("bad", error.message);
    }
  }

  function problemNodes(error) {
    if (!error.impossible) return [error.message];
    const nodes = [el("b", { text: "This cube cannot be solved. " }), IMPOSSIBLE[error.code]?.[1] ?? error.message];
    // The solver's own sentence, where it names the piece or the colours.
    if (/\b[URFDLB]\b/.test(error.message)) {
      nodes.push(el("small", { text: `${error.message}. U, R, F, D, L and B stand for the colours of the top, right, front, bottom, left and back faces.` }));
    }
    return nodes;
  }

  // What a touch on the cube does, by what the page is doing.
  function setTouch() {
    view.mode = scanner.running ? "look" : state.input !== "scramble" && state.size <= PAINT_MAX ? "paint" : "turn";
  }

  // ----------------------------------------------------------------- size

  function renderSizes() {
    const sizes = [2, 3, 4, 5, 6, 7];
    $("sizes").replaceChildren(
      ...sizes.map((n) => {
        const b = el("button", { type: "button", role: "radio", "aria-checked": "false", "aria-label": name(n), text: String(n) });
        b.addEventListener("click", () => setSize(n));
        return b;
      }),
    );
    const custom = $("custom-size");
    custom.max = String(PLAY_MAX);
    custom.title = `Any size from 2 to ${PLAY_MAX}`;
    const take = () => {
      const n = Math.round(Number(custom.value));
      if (!custom.value || !Number.isFinite(n)) return;
      setSize(Math.max(2, Math.min(PLAY_MAX, n)));
    };
    custom.addEventListener("change", take);
    custom.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        take();
        custom.blur();
      }
    });
  }

  function setSize(n, { keepCamera = false } = {}) {
    if (!keepCamera) scanner.stop();
    if (state.tab === "moves") setTab(state.input);
    state.size = n;
    state.model = new CubeModel(n);
    let onButton = false;
    for (const b of $("sizes").children) {
      const on = Number(b.textContent) === n;
      b.setAttribute("aria-checked", String(on));
      onButton ||= on;
      if (on) b.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
    const custom = $("custom-size");
    custom.classList.toggle("on", !onButton);
    custom.value = onButton ? "" : String(n);
    $("stage-size").textContent = name(n);
    const here = solver.hasRandomState(n);
    drawChoices();
    const half = Math.floor(n / 2);
    const wide = half === 1 ? "" : half === 2 ? ", wide turns as <code>Rw</code>" : `, wide turns as <code>Rw</code> to <code>${half}Rw</code>`;
    $("notation").innerHTML =
      `Face turns <code>U R F D L B</code> with <code>'</code> and <code>2</code>${wide}. ` +
      `Also read: lower case, <code>x y z</code>${n % 2 ? ", <code>M E S</code>" : ""}. Or drag a layer of the cube.`;
    $("scramble-kind").textContent = here
      ? "Random scramble: a random state, every position equally likely."
      : `Random scramble: ${scrambleLength(n)} random moves, none undoing the one before.`;
    // What can be painted and scanned at this size.
    const paintable = n <= PAINT_MAX;
    $("paint").hidden = $("paint-note").hidden = $("paint-buttons").hidden = !paintable;
    $("paint-large").hidden = paintable;
    $("paint-large").textContent = `Painting is offered up to ${name(PAINT_MAX)}: a ${name(n)} has ${6 * n * n} stickers. Enter it as a scramble, or turn it by hand.`;
    placeCube();
    if (paintable) {
      const p = painted();
      paint.set(n, p.facelets, p.palette);
    }
    setTouch();
    readScramble();
    if (state.input !== "scramble") show();
    if (here) solver.warm(n);
  }

  // ----------------------------------------------------------------- tabs

  const TABS = ["scramble", "paint", "camera", "moves"];

  const PAINT_NOTE = "Pick a colour, then tap or drag over the stickers.";

  // Which tab is in view, and nothing else.
  function showTab(tab) {
    state.tab = tab;
    root.classList.toggle("camera-mode", tab === "camera");
    for (const t of TABS) {
      const on = t === tab;
      $(`tab-${t}`).setAttribute("aria-selected", String(on));
      $(`tab-${t}`).tabIndex = on ? 0 : -1;
      $(`panel-${t}`).hidden = !on;
    }
  }

  function setTab(tab, focus = false) {
    if (tab !== "camera") scanner.stop();
    else void scanner.feed.refresh();
    setHelp(false);
    const from = state.tab;
    showTab(tab);
    if (focus) $(`tab-${tab}`).focus();
    // The solution's tab only shows what there is; the cube stays as it is.
    if (tab === "moves" || (from === "moves" && tab === state.input)) return;
    const came = state.input;
    const paintable = state.size <= PAINT_MAX;
    // Whether the cube on screen is the cube the new tab is about: then it
    // stays, with its solution and how far that was played.
    let same = false;
    if (tab !== "scramble" && came === "scramble" && paintable && !state.scramble.problem) {
      // Paint (and the camera's tab, before a scan) start from the cube on
      // screen: the scramble's, with as much of a solution as was played,
      // there to be corrected sticker by sticker. Only a cube painted before
      // and not changed under Scramble since is left as it was painted.
      const shown = state.model.toText(player.facelets);
      if (state.scramblePlayback || shown !== state.carried) {
        state.painted.set(state.size, { facelets: player.facelets.slice(), palette: defaultPalette });
        $("paint-note").textContent = PAINT_NOTE;
      }
      same = !state.scramblePlayback && state.model.toText(painted().facelets) === shown;
    } else if (tab === "scramble" && came !== "scramble") {
      // Back to the scramble: its cube is still on screen if nothing was painted meanwhile.
      same = state.shows === "scramble" && !state.scramble.problem;
    } else if (tab !== "scramble" && came !== "scramble") {
      same = true;
    }
    state.input = tab;
    setTouch();
    if (tab !== "scramble" && paintable) {
      const p = painted();
      paint.set(state.size, p.facelets, p.palette);
    }
    if (same && !state.scan) stay();
    else show();
    if (tab === "scramble" && came !== "scramble") state.carried = state.model.toText(player.facelets);
  }

  for (const t of TABS) {
    $(`tab-${t}`).addEventListener("click", () => setTab(t));
    $(`tab-${t}`).addEventListener("keydown", (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      const shown = TABS.filter((x) => x !== "moves" || narrow.matches);
      setTab(shown[(shown.indexOf(t) + step + shown.length) % shown.length], true);
      e.preventDefault();
    });
  }

  // ------------------------------------------------------------- scramble

  const scrambleBox = $("scramble");
  const scrambleMirror = $("scramble-mirror");

  function syncScrambleScroll() {
    scrambleMirror.scrollTop = scrambleBox.scrollTop;
  }

  function markScrambleError(range) {
    scrambleMirror.hidden = !range;
    if (!range) {
      scrambleMirror.replaceChildren();
      return;
    }
    const { start, end } = range;
    const text = scrambleBox.value;
    scrambleMirror.replaceChildren(
      text.slice(0, start),
      el("mark", { text: text.slice(start, end) }),
      text.slice(end),
    );
    // The textarea has a blank line after a final newline.
    if (text.endsWith("\n")) scrambleMirror.append("\n");
    syncScrambleScroll();
  }

  let typing = 0;
  function updateScrambleButtons() {
    const empty = state.scramble.moves.length === 0;
    const canPlay = !empty && !state.scramble.problem;
    $("undo").disabled = empty;
    $("play-scramble").disabled = !ready || !canPlay;
    return canPlay;
  }

  function readScramble(scramblePlayback = false) {
    clearTimeout(typing);
    let range = null;
    try {
      state.scramble = { moves: state.model.normalise(scrambleBox.value).moves, problem: null };
      if (state.scramble.moves.length > solver.config.max_scramble_moves && solvable()) {
        state.scramble.problem = `${state.scramble.moves.length} moves: the solver takes scrambles up to ${solver.config.max_scramble_moves}`;
      }
    } catch (error) {
      if (!(error instanceof ScrambleError)) throw error;
      state.scramble = { moves: [], problem: error.message };
      range = error.range;
    }
    scrambleBox.setAttribute("aria-invalid", String(!!state.scramble.problem));
    markScrambleError(range);
    const canPlay = updateScrambleButtons();
    if (state.input === "scramble") show(scramblePlayback && canPlay);
  }

  scrambleBox.addEventListener("scroll", syncScrambleScroll);
  scrambleBox.addEventListener("input", () => {
    scrambleMirror.hidden = true;
    clearTimeout(typing);
    typing = setTimeout(readScramble, 150);
  });

  function setScramble(moves) {
    $("scramble").value = state.model.names(moves);
    readScramble();
  }

  let scrambling = 0;
  async function randomScramble() {
    const { size, model } = state;
    const mine = ++scrambling;
    const was = $("scramble").value;
    // The small cubes: a random state, from the solver in this browser.
    let text = await solver.randomState(size);
    // It took a moment: if the cube was changed meanwhile, that stands.
    if (mine !== scrambling || state.size !== size || $("scramble").value !== was) return;
    if (text === null) {
      const random = () => crypto.getRandomValues(new Uint32Array(1))[0] / 2 ** 32;
      text = model.names(model.randomScramble(scrambleLength(size), random));
    }
    if (state.input !== "scramble") setTab("scramble");
    $("scramble").value = text;
    readScramble();
  }
  $("random").addEventListener("click", randomScramble);
  $("play-scramble").addEventListener("click", () => {
    ++scrambling;
    readScramble(true);
    if (!state.scramblePlayback) return;
    if (narrow.matches) setTab("moves");
    player.play();
    $("play").focus();
  });

  // The "i": what a random scramble is here and what may be typed. It lies
  // over the panel by the buttons, and goes at the next click or Escape.
  function setHelp(open) {
    const box = $("help-text");
    $("help").setAttribute("aria-expanded", String(open));
    box.hidden = !open;
    if (open) lay(box, $("help"));
  }

  // Puts a card under a row of buttons where there is room on the screen, over it where there is not.
  function lay(box, buttons) {
    const panel = root.querySelector(".panel").getBoundingClientRect();
    const row = buttons.getBoundingClientRect();
    const under = row.bottom + 6 + box.offsetHeight <= window.innerHeight - 6;
    box.style.top = `${Math.round((under ? row.bottom + 6 : row.top - 6 - box.offsetHeight) - panel.top)}px`;
  }

  $("help").addEventListener("click", (e) => {
    e.stopPropagation();
    setHelp($("help-text").hidden);
  });
  document.addEventListener("click", (e) => {
    if (!$("help-text").hidden && !e.target.closest?.("#help-text")) setHelp(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      setHelp(false);
      tell(null);
    }
  });
  $("clear").addEventListener("click", () => setScramble([]));
  $("undo").addEventListener("click", () => setScramble(state.scramble.moves.slice(0, -1)));

  // ---------------------------------------------------- turning by hand

  // Follow a solution by hand, or edit the cube when there is no solution to follow.
  function turned(face, layer, quarters) {
    const { model } = state;
    const { moves, rotate } = model.handTurn(face, layer, quarters);
    // The middle layer of an odd cube: the stickers say "both halves turned
    // the other way"; turning the picture along keeps it where the hand left it.
    if (rotate) view.spin(face, quarters);
    if (state.input === "scramble") {
      if (state.scramble.problem) return;
      // What led to the cube shown: the scramble and, of a solution, the part played.
      const done = state.solution && model.isSolved(player.facelets);
      if (player.position < player.length && !done) {
        const slice = model.handSlice(face, layer, quarters);
        player.turnByHand(slice === null ? moves : [slice]);
        return;
      }
      const played = state.scramblePlayback ? [] : model.plain([...player.moves.slice(0, player.position), ...player.manualMoves]);
      const before = done ? [] : [...state.scramble.moves, ...played];
      setScramble(model.simplify([...before, ...moves]));
    } else {
      const facelets = model.applyAll(player.facelets, moves);
      const { palette, review } = painted();
      state.painted.set(state.size, { facelets, palette });
      if (review?.active) $("paint-note").textContent = PAINT_NOTE;
      paint.set(state.size, facelets, palette);
      show();
    }
  }
  view.onturn = turned;

  // U R F D L B turn the faces; with Shift, the other way.
  function keyTurn(face, quarters) {
    if (player.moving || view.turn || view.mode === "look") return;
    view.animateTurn({ face, from: 0, to: 1 }, 0, (quarters * Math.PI) / 2, 170).then(() => {
      view.setTurn(null);
      turned(face, 0, quarters);
    });
  }

  // ---------------------------------------------------------------- paint

  const paint = new PaintEditor($("paint"), {
    onchange: (facelets, sticker) => {
      const cube = painted();
      cube.facelets = facelets;
      if (cube.review?.stickers.includes(sticker)) {
        cube.review.stickers = cube.review.stickers.filter((i) => i !== sticker);
        if (!cube.review.stickers.length) {
          if (cube.review.active) $("paint-note").textContent = PAINT_NOTE;
          delete cube.review;
        }
      }
      if (cube.palette === defaultPalette) cube.palette = defaultPalette.slice();
      show();
    },
    onface: (face) => view.look(face),
  });
  view.onpaint = (i) => paint.paint(i);

  function repaint(facelets) {
    state.painted.set(state.size, { facelets, palette: defaultPalette });
    const p = painted();
    paint.set(state.size, p.facelets, p.palette);
    $("paint-note").textContent = PAINT_NOTE;
    show();
  }
  $("paint-reset").addEventListener("click", () => repaint(state.model.solved()));
  $("paint-blank").addEventListener("click", () => repaint(new Uint8Array(state.model.count).fill(BLANK)));

  // --------------------------------------------------------------- camera

  const diagnosticsStatus = $("camera-diagnostics-status");
  let latestDiagnostic = 0;
  function saveScan(report) {
    const attempt = ++latestDiagnostic;
    diagnosticsStatus.hidden = true;
    fetch("/api/scan-diagnostics", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(report),
      keepalive: true,
    }).then((response) => {
      if (!response.ok) throw new Error("Could not save scan diagnostics");
    }).catch(() => {
      if (attempt !== latestDiagnostic) return;
      diagnosticsStatus.textContent = "This scan could not be saved for debugging.";
      diagnosticsStatus.hidden = false;
    });
  }

  // Six faces' colours to the cube they make, as a scan (the camera's, or a
  // robot's) reads them: `read` is assembleScan's answer if it is at hand.
  // What to say about it goes to the note over the painted cube.
  function readScan(n, samples, sources, lastFace, read = assembleScan(n, samples)) {
    const { sorted, made } = read;
    const lying = placed(n, made.labels, made);
    const { facelets: reconstructed, palette } = named(n, sorted, lying);
    const centreMismatch = n % 2 === 1 && !oppositeCentres(palette);
    const model = state.model;
    const facelets = centreMismatch ? reconstructed : model.withCentres(reconstructed);
    const doubt = placed(n, sorted.doubt, made);
    if (solver.config.scan_diagnostics) {
      saveScan({
        size: n,
        rgb: samples,
        sources,
        facelets: model.toText(facelets),
        palette,
        assembly: { kind: made.kind, from: made.from, rot: made.rot, swapped: made.swapped, hidden: made.hidden },
        uncertainty: Array.from(doubt, (value) => Math.round(value * 1000) / 1000),
        centre_mismatch: centreMismatch,
      });
    }
    if (centreMismatch) return { centreMismatch };
    const stickers = reviewStickers(n, doubt);
    const review = stickers.length ? { stickers, active: made.kind === "none" } : undefined;
    const face = made.from.indexOf(lastFace);
    const capture = { face, quarters: made.rot[face] };
    const canSolve = made.kind !== "none" && made.kind !== "several";
    const faces = (list) => list.map((f) => FACE_NAMES[f].toLowerCase()).join(", ").replace(/, ([^,]*)$/, " and $1");
    let note = "Read from the camera.";
    if (made.kind === "placed" && made.moved.length === 0) {
      note = `Reoriented the ${faces(made.turned)} ${made.turned.length > 1 ? "faces" : "face"}. Check against your cube.`;
    } else if (made.kind === "placed") {
      note = `${made.moved.length > 2 ? "Some" : "Two"} faces were shown out of order and moved into place. Check against your cube.`;
    } else if (made.kind === "recoloured") {
      note = "Two similar sticker colours were swapped to make a valid cube. Check against your cube.";
    } else if (made.kind === "several" && made.hidden?.length) {
      note = "Glare hid the colour of some stickers. Move the light or tilt the cube, then scan again.";
    } else if (made.kind === "several") {
      note = "These pictures fit together as more than one cube. Scan again, or correct it here.";
    } else if (made.kind === "none") {
      note = review?.active ? SCAN_REVIEW_NOTE : SCAN_RETAKE_NOTE;
    }
    return { scan: { facelets, palette, review, capture, canSolve }, note };
  }

  // A finished scan becomes the painted cube, on screen: solved at once if `solveIt`.
  function takeScan(scan, solveIt) {
    const { facelets, palette, review, capture } = scan;
    state.painted.set(state.size, { facelets, palette, review, capture });
    showTab("paint");
    state.input = "paint";
    paint.set(state.size, facelets, palette);
    setTouch();
    show(false, solveIt);
    if (review?.active) lookAtReview(review);
    else lookAtScan(scan, 0);
  }

  let guiding = 0;
  let finishedScan = null;
  const scanner = new CameraScanner($("camera-frame"), $("camera-side"), {
    onsize(n) {
      state.scan = null;
      if (state.size !== n) setSize(n, { keepCamera: true });
      state.scan = new Array(6 * n * n).fill(null);
      show();
    },
    // Show both moves when the next face takes two turns to reach the camera.
    onstep: (face, via) => {
      clearTimeout(guiding);
      view.setFrame(face);
      if (via === undefined) {
        view.lookForCapture(face, state.scan ? 450 : 0);
      } else {
        view.lookForCapture(via.face, 420, via.quarters);
        guiding = setTimeout(() => view.lookForCapture(face, 520), 560);
      }
    },
    onface: (face, colours) => {
      const nn = state.size * state.size;
      for (let i = 0; i < nn; i++) {
        state.scan[face * nn + i] = colours ? `rgb(${colours[i].map(Math.round).join(",")})` : null;
      }
      view.setRaw(state.scan);
    },
    ondone: (samples, sources, lastFace) => {
      const read = readScan(state.size, samples, sources, lastFace);
      if (read.centreMismatch) {
        return `${CENTRE_PROBLEM} Select a face below to retake it.`;
      }
      finishedScan = read.scan;
      $("paint-note").textContent = read.note;
    },
    ondevices: cameras => {
      const picker = $("camera-source");
      const selected = picker.value;
      const choices = cameras.filter(c => c.deviceId && c.label);
      picker.replaceChildren(new Option("Automatic camera", ""), ...choices.map(c => new Option(c.label, c.deviceId)));
      if (choices.some(c => c.deviceId === selected)) picker.value = selected;
      picker.hidden = !choices.length;
    },
    onstop: () => {
      // What was read of an unfinished scan is dropped; the painted cube is as it was.
      clearTimeout(guiding);
      view.setFrame(null);
      state.scan = null;
      placeCube();
      const scan = finishedScan;
      finishedScan = null;
      if (scan) {
        takeScan(scan, scan.canSolve);
      } else {
        setTouch();
        show(false, undefined);
        view.look(null);
      }
    },
  });

  $("camera-start").addEventListener("click", async () => {
    ++scrambling;
    try {
      await scanner.start($("camera-source").value);
    } catch (error) {
      if (error.name === "AbortError") return;
      state.detail = error.name === "CameraChoiceError" ? error.message : CAMERA_PROBLEMS[error.name] ?? "The camera could not be started. Paint the cube instead.";
      restStatus();
      return;
    }
    placeCube();
    setTouch();
    show();
    scanner.capture.focus({ preventScroll: true });
  });

  // ---------------------------------------------------------------- solve

  // 1st, 2nd, 3rd, 4th, 11th, 21st.
  const ordinal = (k) => k + (k % 100 >= 11 && k % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][k % 10] ?? "th");

  function onJob(job) {
    if (job.status === "browser") {
      drawStatus("busy", "Solving in your browser…");
      drawWait("Solving in your browser…");
    } else if (job.status === "queued") {
      // The line as it stands: those ahead, this one, those behind.
      const line = () => {
        const row = el("div", { class: "line", "aria-hidden": "true" });
        for (let k = 1; k <= job.waiting; k++) row.append(el("i", { class: k < job.position ? "ahead" : k === job.position ? "you" : "" }));
        return row;
      };
      // The place is the server's own number: 1 is the next cube to be solved.
      const place = job.position === 1 ? "next" : ordinal(job.position);
      const ahead = job.position === 1 ? "The cube before yours is being solved." : `${job.position - 1} waiting ahead of you, and one being solved.`;
      drawStatus("busy", ["You are ", el("b", { text: place }), " in line"], `${ahead} One cube is solved at a time.`, line());
      drawWait(["You are ", el("b", { text: place }), " in line"], `${ahead} One cube is solved at a time.`, line());
    } else if (job.status === "running" && job.phase === "loading") {
      // The first solve of a size builds its tables: what the solver says it is doing is shown as it goes.
      const what = job.progress || "The first time a size is solved its tables are built, which takes minutes.";
      drawStatus("busy", `Loading the tables for the ${name(job.size)}…`, what);
      drawWait(`Loading the tables for the ${name(job.size)}…`, what);
    } else if (job.status === "running") {
      const since = performance.now() - job.for_ms;
      // The seconds are for the eye only: a screen reader hears "Solving" once.
      const clocks = [el("span", { "aria-hidden": "true" }), el("span", { "aria-hidden": "true" })];
      const say = () => {
        const s = (performance.now() - since) / 1000;
        for (const clock of clocks) clock.textContent = ` ${s.toFixed(s < 10 ? 1 : 0)} s`;
      };
      const cap = solver.config.time_cap_s ? `A search may take ${solver.config.time_cap_s} s here.` : job.progress || "";
      drawStatus("busy", ["Solving…", clocks[0]], cap);
      drawWait(["Solving…", clocks[1]], cap);
      say();
      state.ticker = setInterval(say, 100);
    }
  }

  // Solve is one button in one place: it solves, and while a solve waits
  // on the server it cancels.
  function scrambleInProgress() {
    return state.scramblePlayback && player.position < player.length;
  }

  function setBusy(busy) {
    const button = $("solve");
    const cancellable = busy && !solver.inBrowser(state.size, choice().mode);
    const waitingForScramble = scrambleInProgress();
    button.textContent = cancellable ? "Cancel" : "Solve";
    button.classList.toggle("primary", !cancellable);
    button.disabled = !cancellable && (busy || !state.valid || !solvable() || waitingForScramble);
    button.title = button.disabled && !busy
      ? waitingForScramble && solvable() ? "Finish the scramble or skip to the end." : $("valid").textContent
      : "";
  }

  async function solve() {
    if (state.job) {
      state.job.abort();
      state.job = null;
      setBusy(false);
      restStatus();
      return;
    }
    if (!state.valid || !solvable() || scrambleInProgress()) return;
    let cube = entered();
    if (!cube.kind) return;
    const { size, model } = state;
    const { engine, mode } = choice();
    const shown = player.facelets;
    let newScramble;
    let newPaint;
    // Take the cube on screen, including any turns made by hand.
    if (state.solution && (player.position > 0 || player.manualMoves.length)) {
      if (model.isSolved(shown)) {
        state.result = ["good", "This cube is solved.", "Scramble it, or turn a layer, to go again."];
        restStatus();
        return;
      }
      if (cube.kind === "moves") {
        const played = model.plain([...player.moves.slice(0, player.position), ...player.manualMoves]);
        newScramble = model.simplify([...state.scramble.moves, ...played]);
        if (newScramble.length > solver.config.max_scramble_moves) {
          state.result = ["bad", `The current cube needs ${newScramble.length} scramble moves. The limit is ${solver.config.max_scramble_moves}.`];
          restStatus();
          return;
        }
        cube = { ...cube, start: shown, input: model.names(newScramble) };
      } else {
        newPaint = { ...painted(), facelets: shown };
        cube = { ...cube, start: shown, input: model.toText(shown) };
      }
    }
    const job = new AbortController();
    state.job = job;
    state.result = null;
    setBusy(true);
    const first = solver.inBrowser(size, mode) ? "Solving in your browser…" : solver.config.local ? "Solving…" : "Sending the cube to the server…";
    drawStatus("busy", first);
    drawWait(first);
    let result = null;
    let failure = null;
    try {
      result = await solver.solve({ size, kind: cube.kind, input: cube.input, mode, engine }, onJob, job.signal);
    } catch (error) {
      failure = error;
    }
    if (state.job !== job) return; // cancelled, or the cube changed meanwhile
    state.job = null;
    setBusy(false);
    if (player.facelets !== shown || player.moving || view.turn) {
      restStatus();
      return;
    }
    if (failure) {
      if (failure.name === "AbortError") {
        state.result = null;
      } else if (failure.impossible) {
        state.detail = problemNodes(failure);
        setValid("bad", `Cannot be solved: ${(IMPOSSIBLE[failure.code]?.[0] ?? failure.message).toLowerCase()}`);
      } else {
        const title = FAILURES[failure.code];
        state.result = ["bad", title ? [el("b", { text: `${title}. ` }), failure.message] : failure.message || "Something went wrong."];
      }
      restStatus();
      return;
    }
    const moves = state.model.parse(result.solution);
    // The solver checks its answer on its own model; this is the page's model agreeing.
    if (!state.model.isSolved(state.model.applyAll(cube.start, moves))) {
      state.result = ["bad", "The answer that came back does not solve this cube. That is a bug; nothing is shown."];
      restStatus();
      return;
    }
    if (newScramble) {
      $("scramble").value = cube.input;
      state.scramble = { moves: newScramble, problem: null };
      updateScrambleButtons();
      judge(entered());
    } else if (newPaint) {
      state.painted.set(size, newPaint);
      paint.set(size, newPaint.facelets, newPaint.palette);
    }
    // A cube that was only a few moves from solved needs neither engine.
    const straight = result.parts?.length === 1 && result.parts[0].name === "straight back";
    const search = straight ? "straight back" : `${result.engine === "neural" ? "neural, " : ""}${mode} search`;
    state.solution = { ...result, moves, label: size === 2 ? "the fewest there are" : search };
    state.scramblePlayback = false;
    state.shows = state.input === "scramble" ? "scramble" : "painted";
    renderMoves();
    player.load(model, cube.start, moves);
    const secs = result.ms / 1000;
    const took = secs < 1 ? `${Math.max(1, Math.round(result.ms))} ms` : `${secs.toFixed(1)} s`;
    if (moves.length === 0) {
      state.result = ["good", "This cube is already solved."];
    } else {
      const where = { browser: "in your browser", computer: "on this computer", server: "on the server" }[result.where];
      state.result = [
        "good",
        [el("b", { text: count(moves.length, "move") }), ` in ${took}, found ${where}.`],
        result.optimal ? "No shorter solution exists. Press play, or step through it." : "Press play, or step through it.",
      ];
      if (state.input !== "scramble" && !painted().capture) view.look(null);
      if (narrow.matches) setTab("moves");
    }
    restStatus();
  }

  $("solve").addEventListener("click", solve);

  // ------------------------------------------------------------- playback

  function renderMoves() {
    const { solution, scramblePlayback } = state;
    const moves = scramblePlayback ? state.scramble.moves : solution?.moves;
    const list = $("moves");
    const copy = $("copy");
    const kind = scramblePlayback ? "Scramble" : "Solution";
    $("solution").setAttribute("aria-label", scramblePlayback ? "Scramble moves" : kind);
    $("to-start").setAttribute("aria-label", scramblePlayback ? "Back to the solved cube" : "Back to the scrambled cube");
    $("to-end").setAttribute("aria-label", scramblePlayback ? "On to the scrambled cube" : "On to the solved cube");
    $("scrub").setAttribute("aria-label", `Position in the ${kind.toLowerCase()}`);
    const none = !moves?.length;
    $("placeholder").hidden = !none;
    copy.hidden = none;
    if (none) {
      list.replaceChildren();
      $("summary").textContent = "Solution";
      $("placeholder").textContent = solution
        ? "Already solved: nothing to do."
        : solvable()
          ? "The moves are listed here once the cube is solved. Nothing plays until you press play or step."
          : "A cube to turn by hand: drag a layer, or press U R F D L B.";
      return;
    }
    const parts = solution?.parts;
    const names = moves.map((m) => state.model.moveName(m));
    const groups = parts?.length ? parts : [{ name: kind, moves: moves.length }];
    let k = 0;
    list.replaceChildren(
      ...groups.map((part) => {
        const ol = el("ol");
        for (let i = 0; i < part.moves; i++, k++) {
          ol.append(el("li", {}, [el("button", { type: "button", class: "move", "data-k": k, text: names[k] })]));
        }
        const head = el("h4", { text: part.name }, [el("span", { text: String(part.moves) })]);
        return el("div", { class: "part" }, groups.length > 1 ? [head, ol] : [ol]);
      }),
    );
    const total = count(solution?.found ?? moves.length, "move");
    if (scramblePlayback) $("summary").replaceChildren(el("b", { text: kind }), total);
    else $("summary").replaceChildren(el("b", { text: total }), solution.label ?? "");
    copy.textContent = "Copy";
  }

  $("moves").addEventListener("click", (e) => {
    const chip = e.target.closest(".move");
    if (chip) player.seek(Number(chip.dataset.k) + 1);
  });

  $("copy").addEventListener("click", async () => {
    if (!player.length) return;
    try {
      await navigator.clipboard.writeText(state.model.names(player.moves));
      $("copy").textContent = "Copied";
    } catch {
      $("copy").textContent = "Not copied";
    }
  });

  let chips = [];
  let marked = -1;
  const fraction = el("small", { class: "move-progress" });
  player.onchange = () => {
    const { position, length, playing } = player;
    // Under Paint with the scramble's cube still on screen, the cube to
    // paint is the cube on screen, wherever its solution has been played to.
    if (state.input !== "scramble" && state.shows === "scramble" && !player.moving && !state.scan && state.size <= PAINT_MAX) {
      const p = painted();
      if (state.model.toText(p.facelets) !== state.model.toText(player.facelets)) {
        state.painted.set(state.size, { facelets: player.facelets.slice(), palette: defaultPalette });
        paint.set(state.size, painted().facelets, painted().palette);
      }
    }
    $("at").textContent = String(position);
    $("total").textContent = String(length);
    const scrub = $("scrub");
    scrub.max = String(length);
    scrub.value = String(position);
    scrub.disabled = length === 0;
    const play = $("play");
    play.classList.toggle("playing", playing);
    play.setAttribute("aria-label", playing ? "Pause" : "Play");
    play.disabled = length === 0;
    $("to-start").disabled = $("step-back").disabled = !player.canStepBack;
    $("to-end").disabled = $("step-on").disabled = position >= length;
    if (state.scramblePlayback) setBusy(!!state.job);
    // Once the solution is being followed, the line that announced it is in the way.
    if (state.result?.[0] === "good" && !state.result.keep && !state.job && (playing || player.canStepBack)) {
      state.result = null;
      restStatus();
    }
    const detour = player.detour.length > 0;
    const progress = player.partial?.fraction ?? "";
    const next = player.cue && position < length
      ? state.model.moveName(detour ? player.nextMove : player.moves[position])
      : null;
    $("next").hidden = next === null;
    $("next-label").textContent = detour ? "back" : "next";
    $("next-move").textContent = next && progress && !detour ? `${next} ${progress}` : next ?? "";
    const off = $("detour");
    off.hidden = !detour;
    $("solution").classList.toggle("off-solution", detour);
    const sequence = state.scramblePlayback ? "scramble" : "solution";
    const correction = detour ? `Back to the ${sequence} · ${state.model.moveName(player.nextMove)}` : "";
    const correctionChanged = off.textContent !== correction;
    if (correctionChanged) off.textContent = correction;
    // The moves done so far, and the one that is next.
    const list = $("moves");
    if (chips.length !== length || chips[0]?.isConnected === false) {
      chips = [...list.querySelectorAll(".move")];
      marked = -1;
    }
    const moved = marked !== position;
    if (moved && chips.length) {
      chips.forEach((chip, k) => {
        chip.classList.toggle("done", k < position);
        chip.classList.toggle("now", k === position);
        if (k === position) chip.setAttribute("aria-current", "step");
        else chip.removeAttribute("aria-current");
      });
      marked = position;
    }
    const fractionText = progress ? ` ${progress}` : "";
    const fractionChanged = fraction.textContent !== fractionText;
    if (fractionChanged) fraction.textContent = fractionText;
    if (progress && chips[position] && fraction.parentNode !== chips[position]) {
      chips[position].append(fraction);
    } else if (!progress) {
      fraction.remove();
    }
    if (chips.length && (moved || fractionChanged || correctionChanged)) {
      const now = chips[Math.min(position, chips.length - 1)];
      const [top, bottom] = [now.offsetTop, now.offsetTop + now.offsetHeight];
      if (top < list.scrollTop) list.scrollTop = top - 6;
      else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight + 6;
    }
    keepLater();
  };

  $("play").addEventListener("click", () => player.toggle());
  $("step-back").addEventListener("click", () => player.step(-1));
  $("step-on").addEventListener("click", () => player.step(1));
  $("to-start").addEventListener("click", () => player.seek(0));
  $("to-end").addEventListener("click", () => player.seek(player.length));
  $("scrub").addEventListener("input", (e) => player.seek(Number(e.target.value)));

  const speedButtons = [...root.querySelectorAll("[data-speed]")];
  const customSpeed = $("custom-speed");
  customSpeed.min = String(MIN_SPEED);
  customSpeed.max = String(MAX_SPEED);
  customSpeed.title = `${MIN_SPEED}× to ${MAX_SPEED}×`;
  function setSpeed(speed) {
    player.setSpeed(speed);
    customSpeed.value = String(player.speed);
    for (const b of speedButtons) b.setAttribute("aria-checked", String(Number(b.dataset.speed) === player.speed));
    keepLater();
  }
  for (const b of speedButtons) b.addEventListener("click", () => setSpeed(Number(b.dataset.speed)));
  customSpeed.addEventListener("change", () => setSpeed(customSpeed.valueAsNumber));

  // The engine and the speed that the next solve will have: what was chosen,
  // or the solver's own choice for the size. Where there is no network the
  // classic engine solves; the choice stays for the sizes that have one.
  const choices = [...root.querySelectorAll(".modes button")];
  function choice() {
    const engine = solver.engine(state.size, state.engine);
    return { engine, mode: solver.mode(engine, state.mode) };
  }

  // Why a button has nothing to offer for the cube on screen, if so.
  function idle(b) {
    const { size } = state;
    if (!solvable(size)) return `The ${name(size)} is too large to solve here.`;
    if (b.dataset.mode) return size === 2 ? "The 2x2x2 needs no choice: its one search finds the shortest solution at once." : "";
    return solver.engine(size, b.dataset.engine) === b.dataset.engine ? "" : `There is no network for the ${name(size)}: the classic engine solves it.`;
  }

  function drawChoices() {
    $("engine-field").hidden = !solver.config.engines.includes("neural");
    const { engine, mode } = choice();
    for (const b of choices) {
      // Not "disabled": its "i" has to tell why.
      b.setAttribute("aria-disabled", String(idle(b) !== ""));
      b.setAttribute("aria-checked", String((b.dataset.engine ?? b.dataset.mode) === (b.dataset.engine ? engine : mode)));
    }
  }

  // The "i" of an engine or a speed: what it is, and what it took on the size
  // on screen. A mouse or the keyboard gets it by resting on the button, a
  // finger by a tap on the "i".
  let telling = 0;
  let told = 0;
  function tell(b) {
    clearTimeout(telling);
    const box = $("choice-text");
    if (!box.hidden) told = performance.now();
    box.hidden = !b;
    for (const other of choices) other.removeAttribute("aria-describedby");
    if (!b) return;
    const { engine, mode } = { ...choice(), ...b.dataset };
    const [title, text] = CHOICES[b.dataset.engine ?? b.dataset.mode];
    const [moves, seconds] = MEASURED[`${engine} ${mode}`]?.[state.size] ?? [];
    const numbers = moves ? `The ${name(state.size)}: ${moves} moves in ${seconds} s on average, ${engine} and ${mode} on an Apple M1 Pro.` : "";
    const lines = [title, text, idle(b) || numbers].filter(Boolean).map((line) => Object.assign(document.createElement("p"), { textContent: line }));
    box.replaceChildren(...lines);
    b.setAttribute("aria-describedby", box.id);
    lay(box, b.closest(".go"));
  }
  for (const b of choices) {
    let mouse = true;
    b.addEventListener("pointerdown", (e) => (mouse = e.pointerType === "mouse"));
    b.addEventListener("pointerenter", (e) => {
      if (e.pointerType !== "mouse") return;
      // At once from one button to the next.
      telling = setTimeout(tell, performance.now() - told < 300 ? 0 : 300, b);
    });
    b.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && tell(null));
    b.addEventListener("focus", () => b.matches(":focus-visible") && tell(b));
    b.addEventListener("blur", () => tell(null));
    b.addEventListener("click", (e) => {
      if (!mouse && e.target.closest(".about")) {
        e.stopPropagation();
        tell(b.hasAttribute("aria-describedby") ? null : b);
        return;
      }
      if (idle(b)) return;
      if (b.dataset.mode) state.mode = b.dataset.mode;
      else state.engine = b.dataset.engine;
      drawChoices();
      // A 3x3x3 may now be solved somewhere else.
      if (state.size === 3) judge(entered());
      if (!$("choice-text").hidden) tell(b);
      keepLater();
    });
  }
  document.addEventListener("click", (e) => {
    if (!e.target.closest?.(".modes")) tell(null);
  });

  // The arrows for the next move: on unless switched off, and remembered on this device.
  function setArrows(on, remember = true) {
    $("arrows").setAttribute("aria-pressed", String(on));
    player.setCue(on);
    player.onchange();
    if (!remember) return;
    try {
      localStorage.setItem("anycube.arrows", on ? "on" : "off");
    } catch {
      // Private windows and the like: the choice lasts for this visit.
    }
  }
  $("arrows").addEventListener("click", () => setArrows($("arrows").getAttribute("aria-pressed") !== "true"));
  function shownScan() {
    if (state.scan || state.shows !== "painted") return null;
    const cube = state.painted.get(state.size);
    return cube?.capture ? cube : null;
  }

  function lookAtScan({ capture, palette }, ms = 450) {
    if (scanOrientation === "capture" && capture) {
      view.lookForCapture(capture.face, ms, capture.quarters);
    } else {
      const preferred = palette.indexOf(defaultPalette[0]);
      const top = preferred >= 0 ? preferred : Math.max(0, palette.indexOf(BLACK_STICKER));
      let front = palette.indexOf(STICKERS[2]);
      // Even cubes get their colour scheme from their corners. If green
      // shares the chosen top's axis, use an adjacent face instead.
      if (front < 0 || front % 3 === top % 3) front = top % 3 === 2 ? 1 : 2;
      view.lookWithTop(top, front, ms);
    }
  }

  $("reset-view").addEventListener("click", () => {
    const scan = shownScan();
    if (scan) lookAtScan(scan);
    else view.look(null);
  });

  const settingsOptions = $("settings-options");
  const scanOptions = $("scan-options");
  function setScanOrientation(orientation) {
    scanOrientation = orientation;
    scanOptions.querySelector(`input[value="${orientation}"]`).checked = true;
    const scan = shownScan();
    if (scan) lookAtScan(scan);
  }

  function setTopColour(colour) {
    settingsOptions.querySelector(`input[value="${colour}"]`).checked = true;
    const previous = defaultPalette;
    defaultPalette = colour === "yellow" ? YELLOW_TOP : STICKERS;
    if (previous === defaultPalette) return;
    for (const cube of state.painted.values()) {
      if (cube.palette === previous) cube.palette = defaultPalette;
    }
    const current = state.painted.get(state.size);
    if (current?.palette === defaultPalette && paint.palette === previous) {
      paint.set(state.size, current.facelets, current.palette);
    }
    if (view.palette === previous) showPalette(defaultPalette);
    const scan = shownScan();
    if (scan && scanOrientation === "standard") lookAtScan(scan);
    keepLater();
  }

  $("open-settings").addEventListener("click", () => $("settings").showModal());
  let savingSettings = Promise.resolve();
  $("settings").addEventListener("change", (event) => {
    const input = event.target;
    if (!input.matches('input[type="radio"]')) return;
    const top = input.name === "top-colour";
    const key = top ? "top_colour" : "scan_orientation";
    const storage = top ? TOP_COLOUR : SCAN_ORIENTATION;
    const value = input.value;
    if (top) setTopColour(value);
    else setScanOrientation(value);
    const status = $("settings-status");
    status.hidden = true;
    savingSettings = savingSettings.then(async () => {
      if (solver.config.local && key in solver.config) {
        const response = await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ [key]: value }),
        });
        if (!response.ok) throw new Error("Could not save settings");
        try { localStorage.setItem(storage, value); } catch { /* The local server already saved it. */ }
      } else {
        localStorage.setItem(storage, value);
      }
    }).catch(() => {
      if (!input.checked) return;
      status.textContent = "Could not save the preference. It will apply for this visit.";
      status.hidden = false;
    });
  });

  // Space plays and pauses, the arrows step, the face letters turn the cube,
  // wherever the keys are not needed for something else.
  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target;
    if (t.isContentEditable || t.closest?.("dialog, textarea, input, select, [role=tab], [role=combobox], [role=listbox]")) return;
    if (e.key === " " && scanner.running) {
      if (t !== scanner.capture && t.closest?.("button, [role=button]")) return;
      if (!e.repeat) scanner.capture.click();
      e.preventDefault();
      return;
    }
    const face = FACE_LETTERS.indexOf(e.key.toUpperCase());
    if (face >= 0 && e.key.length === 1) {
      if (view.mode === "turn") keyTurn(face, e.shiftKey ? -1 : 1);
      e.preventDefault();
      return;
    }
    if (!player.length) return;
    if (e.key === " " && !t.closest?.("button:not(#solve), a[href], [role=button]")) {
      if (!e.repeat) player.toggle();
      e.preventDefault();
    } else if (t.closest?.("canvas")) {
      return;
    } else if (e.key === "ArrowLeft") {
      player.step(-1);
      e.preventDefault();
    } else if (e.key === "ArrowRight") {
      player.step(1);
      e.preventDefault();
    }
  });

  // The page put back as it was kept.
  function restore(was) {
    setSize(was.size);
    $("scramble").value = String(was.scramble ?? "");
    if (was.painted && was.size <= PAINT_MAX) {
      const { facelets, palette, followsDefault, note, review: savedReview, capture: savedCapture } = was.painted;
      const stickers = Array.isArray(savedReview) ? savedReview.filter((i) => Number.isInteger(i) && i >= 0 && i < facelets.length).slice(0, 4) : [];
      const review = stickers.length ? { stickers, active: true } : undefined;
      const capture = [0, 1, 2, 3, 4, 5].includes(savedCapture?.face) && [0, 1, 2, 3].includes(savedCapture?.quarters) ? savedCapture : undefined;
      state.painted.set(was.size, { facelets, palette: followsDefault ? defaultPalette : palette, review, capture });
      if (note && !note.includes("ringed")) $("paint-note").textContent = note;
    }
    state.carried = typeof was.carried === "string" ? was.carried : null;
    // A page of a release with one engine kept its speed whether it was chosen or not.
    if ("engine" in was && solver.config.modes.includes(was.mode)) state.mode = was.mode;
    if (solver.config.engines.includes(was.engine)) state.engine = was.engine;
    drawChoices();
    setSpeed(was.speed);
    state.input = was.input;
    showTab(was.tab === "moves" && narrow.matches ? "moves" : was.input);
    setTouch();
    if (was.input !== "scramble" && was.size <= PAINT_MAX) {
      const p = painted();
      paint.set(was.size, p.facelets, p.palette);
    }
    readScramble(was.scramblePlayback);
    if (was.input !== "scramble") show();
    if (state.scramblePlayback) {
      player.seek(was.position, was.turns);
    } else if (was.solution && was.moves.length) {
      // The cube the solution is of: the scramble's even under Paint, if it was that cube on screen.
      const ofScramble = was.shows === "scramble" && !state.scramble.problem;
      const start = ofScramble ? state.model.applyAll(state.model.solved(), state.scramble.moves) : entered().start;
      // Once more against the cube the page itself arrived at.
      if (state.model.isSolved(state.model.applyAll(start, was.moves))) {
        state.solution = { moves: was.moves, parts: was.solution.parts, label: was.solution.label, optimal: was.solution.optimal, found: was.solution.found };
        player.load(state.model, start, was.moves);
        state.shows = ofScramble ? "scramble" : "painted";
        showPalette(ofScramble ? defaultPalette : entered().palette);
        renderMoves();
        player.seek(was.position, was.turns);
      }
    }
    if (was.rot) view.rot = was.rot;
    // The arrows of the move that was next are there as they were, not coming in afresh.
    view.cueSince = -1e9;
    view.draw();
  }

  // ---------------------------------------------------------------- robot

  // What the robot extension (robot.js) may do with the page. While a robot
  // is connected the scramble, paint and camera give way to its Scan button;
  // the cube, its playback and the solution stay as they are.
  function robotHost() {
    let editorSize = null;
    return {
      root,
      $,
      el,
      view,
      player,
      state,
      solver,
      name,
      count,
      setMode(on) {
        root.classList.toggle("robot-mode", on);
        if (on) {
          editorSize ??= state.size;
          scanner.stop();
          setHelp(false);
          if (state.tab === "moves" && !narrow.matches) setTab(state.input);
        } else {
          if (editorSize !== null && editorSize !== state.size) setSize(editorSize);
          editorSize = null;
          state.result = null;
          show();
        }
      },
      setSize(n) {
        if (state.size !== n) setSize(n);
      },
      // A scan begins: the cube on screen empties and fills in as faces are read.
      scanStart() {
        ++checking;
        ++scrambling;
        state.solution = null;
        state.result = null;
        state.detail = null;
        state.job?.abort();
        state.job = null;
        renderMoves();
        const raw = new Array(state.model.count).fill(null);
        player.load(state.model, new Uint8Array(state.model.count).fill(BLANK), []);
        view.setScanReview(null);
        view.setRaw(raw);
        setValid("wait", "Scanning…");
        restStatus();
        return raw;
      },
      // The robot's six faces read and put together: on screen as the
      // camera's scan would be. Returns what to say about it.
      scanned(result, sources, lastFace) {
        view.setRaw(null);
        if (result.kind === "state") {
          takeScan({ facelets: state.model.fromText(result.state), palette: defaultPalette }, false);
          return { ok: true };
        }
        if (result.kind === "detection") {
          setValid("bad", result.note);
          return { ok: false, note: result.note };
        }
        const read = readScan(state.size, result.samples, sources, lastFace, { sorted: result.sorted, made: result.made });
        if (read.centreMismatch) {
          show();
          return { ok: false, note: `${CENTRE_PROBLEM} Scan again.` };
        }
        $("paint-note").textContent = read.note;
        takeScan(read.scan, false);
        return { ok: result.ok, note: read.note };
      },
      // The robot's solution of the cube on screen, to follow move by move.
      // False if the page cannot follow it (its model disagrees).
      plan(names) {
        const start = state.input === "scramble" ? player.facelets : painted().facelets;
        let moves;
        try {
          moves = state.model.parse(names.join(" "));
        } catch {
          return false;
        }
        if (moves.length !== names.length || !state.model.isSolved(state.model.applyAll(start, moves))) return false;
        state.solution = { moves, parts: [], label: "robot-fastest", found: moves.length };
        state.scramblePlayback = false;
        renderMoves();
        player.load(state.model, start, moves);
        return true;
      },
      move(k, ms) {
        player.turnAt(k, ms);
      },
      // A line over the cube that stays until the next one (`keep`: even once the solution is followed).
      say(kind, text, more = "", extra = null, keep = false) {
        state.result = kind ? Object.assign([kind, text, more, extra], { keep }) : null;
        if (kind !== "bad") state.detail = null;
        restStatus();
      },
      wait(title, more = "") {
        drawWait(title, more);
      },
    };
  }

  // ---------------------------------------------------------------- start

  narrow.addEventListener("change", arrange);
  arrange();
  let arrows = true;
  try {
    arrows = localStorage.getItem("anycube.arrows") !== "off";
  } catch {
    // No storage: the arrows are on.
  }
  setArrows(arrows, false);
  // The kept cube is on screen already: with the arrows of the move that was next.
  if (page && arrows && page.position < page.moves.length && !page.turns.partial.length && !page.turns.detour.length) {
    const { face, from, to, quarters } = page.model.info(page.moves[page.position]);
    view.setCue({ face, from, to, quarters }, true);
  }
  renderMoves();
  await solver.loadConfig();
  $("camera-diagnostics").hidden = !solver.config.scan_diagnostics;
  const storedColour = defaultPalette === YELLOW_TOP ? "yellow" : "white";
  const preferred = solver.config.top_colour ?? storedColour;
  setTopColour(preferred === "yellow" ? "yellow" : "white");
  setScanOrientation((solver.config.scan_orientation ?? scanOrientation) === "standard" ? "standard" : "capture");
  settingsOptions.disabled = false;
  scanOptions.disabled = false;
  // Whether the browser can solve by itself decides what the page says about each size.
  await solver.startBrowser();
  renderSizes();
  if (page) {
    try {
      restore(page);
    } catch {
      page = null;
    }
  }
  if (!page) {
    // Start with a scrambled 3x3x3 unless moves were already entered.
    setSize(Math.min(3, solver.config.max_size));
    if (!scrambleBox.value.trim()) await randomScramble();
    view.waiting = false;
    view.draw();
  }
  ready = true;
  updateScrambleButtons();
  // A robot, when the server drives one: nothing of it is on the page otherwise.
  if (solver.config.robots) {
    try {
      const { mountRobot } = await import("./robot.js");
      mountRobot(robotHost());
    } catch (error) {
      console.error("The robot extension could not be started", error);
    }
  }
  keeping = true;
  keep();
  // Leaving the page (a reload is that too) keeps it as it stands at that moment.
  window.addEventListener("pagehide", keep);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") keep();
  });

  // For the host page, the curious, and testing from the console.
  const app = { view, player, solver, scanner, state, config: solver.config };
  window.anycube = app;
  return app;
}
