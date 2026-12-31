import assert from "node:assert/strict";
import { test } from "node:test";
import { searchSelection } from "../js/solver.js";

const local = { local: true, modes: ["fast", "normal", "shorter", "rapid", "deep"] };
const select = (size, mode, family) => searchSelection(local, size, true, mode, family);

test("the two desktop selectors keep the old protocol and effort when switching", () => {
  for (const [classic, hybrid, level] of [["fast", "rapid", "Rapid"], ["normal", "deep", "Full"]]) {
    const a = select(4, classic, "hybrid");
    assert.equal(a.mode, hybrid);
    assert.deepEqual(a.levels, ["rapid", "deep"]);
    assert.equal(a.label, `Neural hybrid · ${level}`);
    const b = select(4, hybrid, "classic");
    assert.equal(b.mode, classic);
    assert.deepEqual(b.levels, ["fast", "normal", "shorter"]);
    assert.equal(b.label, `Classic · ${level}`);
    assert.deepEqual(select(4, a.mode), a);
    assert.deepEqual(select(4, b.mode), b);
  }
  assert.equal(select(5, "shorter", "hybrid").mode, "deep");
  assert.equal(select(5, "shorter", "classic").mode, "shorter");
});

test("size changes and older saved sessions cannot select a hidden budget", () => {
  assert.equal(select(6, "shorter").mode, "normal");
  assert.deepEqual(select(7, "fast").levels, ["fast", "normal"]);
  assert.deepEqual(select(8, "fast").levels, ["normal"]);
  assert.equal(select(20, "fast").mode, "normal");
  assert.equal(select(20, "rapid", "classic").mode, "normal");
  assert.deepEqual(select(20, "deep").levels, ["rapid", "deep"]);
  for (const size of [2, 3]) {
    assert.equal(select(size, "deep").grouped, false);
    assert.equal(select(size, "rapid").mode, "normal");
  }
  for (const size of [2, 3, 4, 5, 6, 7, 8, 20, 50]) {
    for (const mode of [...local.modes, undefined, "invalid"]) {
      const current = select(size, mode);
      assert.ok(current.levels.includes(current.mode));
      assert.ok(current.levels.every((level) => current.labels[level]));
    }
  }
});

test("web, missing weights and unsupported sizes keep the single classic selector", () => {
  const web = { ...local, local: false };
  const stock = { local: true, modes: ["fast", "normal", "shorter"] };
  for (const current of [searchSelection(web, 5, true, "deep"), searchSelection(stock, 5, true, "rapid")]) {
    assert.equal(current.grouped, false);
    assert.deepEqual(current.levels, ["fast", "normal", "shorter"]);
    assert.equal(current.mode, "normal");
    assert.equal(current.labels.normal, "Normal");
  }
  assert.equal(searchSelection(local, 4, false, "deep").grouped, false);
});
