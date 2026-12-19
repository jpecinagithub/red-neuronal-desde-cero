import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { sigmoid, activate, makeDataset, createNetwork, evaluate, trainEpoch, softmax } = require("./app.js");

assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-12);
assert.equal(activate("relu", -2), 0);
assert.equal(activate("relu", 2), 2);
assert.ok(Math.abs(activate("tanh", 0)) < 1e-12);

const probabilities = softmax([2, 1, 0], 0.7);
assert.ok(Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
assert.ok(probabilities[0] > probabilities[1] && probabilities[1] > probabilities[2]);

for (const kind of ["xor", "circle", "groups"]) {
  const data = makeDataset(kind);
  const network = createNetwork(6, 7);
  const before = evaluate(network, data);
  for (let epoch = 0; epoch < 500; epoch++) trainEpoch(network, data, 0.35);
  const after = evaluate(network, data);
  assert.ok(after.loss < before.loss, `${kind}: el error debe bajar`);
  assert.ok(after.accuracy >= 0.9, `${kind}: precisión insuficiente (${after.accuracy})`);
  console.log(`${kind}: error ${before.loss.toFixed(4)} -> ${after.loss.toFixed(4)}; aciertos ${(after.accuracy * 100).toFixed(1)} %`);
}

console.log("Todas las pruebas pasan.");
