// Which solver a cube goes to: by size, engine and speed.
import assert from "node:assert/strict";
import { test } from "node:test";
import { Solver } from "../js/solver.js";

const local = { local: true, offline: false, max_size: 50, engines: ["classic", "neural"], neural_sizes: [4, 5] };
const solver = (config = {}) => {
  const s = new Solver();
  s.config = { ...s.config, ...config };
  return s;
};

test("a size without networks is solved by the classic engine", () => {
  const s = solver(local);
  assert.equal(s.engine(4, "neural"), "neural");
  assert.equal(s.engine(4, "classic"), "classic");
  assert.equal(s.engine(3, "neural"), "classic");
  assert.equal(s.engine(6, "neural"), "classic");
});

test("nothing chosen: neural and fast where there is a network, classic and normal elsewhere", () => {
  const s = solver(local);
  const usual = (size) => [s.engine(size), s.mode(s.engine(size))];
  assert.deepEqual(usual(4), ["neural", "fast"]);
  assert.deepEqual(usual(3), ["classic", "normal"]);
  assert.equal(s.mode("neural", "deep"), "deep");
  assert.equal(s.mode("classic", "fast"), "fast");
});

test("a server that knows nothing of engines has the classic one", () => {
  const s = solver({ offline: false });
  assert.equal(s.engine(4, "neural"), "classic");
});

test("small cubes stay in the browser, but for the shortest solution of a 3x3x3 where this computer can find it", () => {
  const s = solver(local);
  assert.equal(s.inBrowser(3), false);
  assert.equal(s.inBrowser(3, "fast"), true);
  assert.equal(s.inBrowser(3, "deep"), false);
  assert.equal(s.hasRandomState(3), true);
  assert.equal(s.hasRandomState(4), false);
  assert.equal(s.inBrowser(2, "deep"), true);
  assert.equal(s.inBrowser(4), false);
  assert.equal(solver({ offline: false }).inBrowser(3), true);
  assert.equal(solver({ offline: false }).inBrowser(3, "deep"), true);
});
