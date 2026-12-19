"use strict";

/* Núcleo matemático: también se puede probar desde Node. */
function sigmoid(z) {
  if (z >= 0) return 1 / (1 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1 + e);
}
function activate(name, z) {
  if (name === "tanh") return Math.tanh(z);
  if (name === "relu") return Math.max(0, z);
  return sigmoid(z);
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return function random() {
    a += 0x6D2B79F5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function makeDataset(kind, seed = 42) {
  const random = mulberry32(seed);
  const points = [];
  const gauss = () => (random() + random() + random() - 1.5) / 1.5;
  if (kind === "xor") {
    const centers = [[-0.58, -0.58, 0], [-0.58, 0.58, 1], [0.58, -0.58, 1], [0.58, 0.58, 0]];
    for (let i = 0; i < 128; i++) {
      const [cx, cy, label] = centers[i % centers.length];
      points.push({ x: cx + gauss() * 0.19, y: cy + gauss() * 0.19, label });
    }
  } else if (kind === "circle") {
    for (let i = 0; i < 150; i++) {
      const x = random() * 1.9 - 0.95;
      const y = random() * 1.9 - 0.95;
      points.push({ x, y, label: Math.hypot(x, y) < 0.56 ? 1 : 0 });
    }
  } else {
    for (let i = 0; i < 140; i++) {
      const label = i % 2;
      const cx = label ? 0.48 : -0.48;
      const cy = label ? 0.38 : -0.38;
      points.push({ x: cx + gauss() * 0.34, y: cy + gauss() * 0.34, label });
    }
  }
  return points;
}
function createNetwork(hidden, seed = 7) {
  const random = mulberry32(seed);
  const init = (scale) => (random() * 2 - 1) * scale;
  return {
    hidden,
    w1: Array.from({ length: hidden }, () => [init(1.15), init(1.15)]),
    b1: Array.from({ length: hidden }, () => init(0.35)),
    w2: Array.from({ length: hidden }, () => init(1.15)),
    b2: init(0.25),
  };
}
function forward(network, x, y) {
  const hiddenZ = [];
  const hiddenA = [];
  for (let j = 0; j < network.hidden; j++) {
    const z = network.w1[j][0] * x + network.w1[j][1] * y + network.b1[j];
    hiddenZ.push(z);
    hiddenA.push(Math.tanh(z));
  }
  let logit = network.b2;
  for (let j = 0; j < network.hidden; j++) logit += network.w2[j] * hiddenA[j];
  return { hiddenZ, hiddenA, logit, probability: sigmoid(logit) };
}
function evaluate(network, data) {
  let loss = 0;
  let correct = 0;
  for (const point of data) {
    const p = Math.min(1 - 1e-12, Math.max(1e-12, forward(network, point.x, point.y).probability));
    // Entropía cruzada binaria: castiga con fuerza las predicciones seguras y erróneas.
    loss += -(point.label * Math.log(p) + (1 - point.label) * Math.log(1 - p));
    if ((p >= 0.5 ? 1 : 0) === point.label) correct++;
  }
  return { loss: loss / data.length, accuracy: correct / data.length };
}
function trainEpoch(network, data, learningRate) {
  const gradW1 = Array.from({ length: network.hidden }, () => [0, 0]);
  const gradB1 = Array(network.hidden).fill(0);
  const gradW2 = Array(network.hidden).fill(0);
  let gradB2 = 0;

  for (const point of data) {
    const result = forward(network, point.x, point.y);
    const p = result.probability;
    // Con entropía cruzada + sigmoide, la derivada respecto al logit es p-y.
    const dLogit = p - point.label;
    gradB2 += dLogit;
    for (let j = 0; j < network.hidden; j++) {
      gradW2[j] += dLogit * result.hiddenA[j];
      const dHidden = dLogit * network.w2[j] * (1 - result.hiddenA[j] ** 2);
      gradW1[j][0] += dHidden * point.x;
      gradW1[j][1] += dHidden * point.y;
      gradB1[j] += dHidden;
    }
  }

  const n = data.length;
  const changes = [];
  const update = (name, oldValue, gradient) => {
    const meanGradient = gradient / n;
    const newValue = oldValue - learningRate * meanGradient;
    changes.push({ name, oldValue, newValue, gradient: meanGradient, delta: newValue - oldValue });
    return newValue;
  };
  for (let j = 0; j < network.hidden; j++) {
    network.w1[j][0] = update(`w₁ de la neurona oculta ${j + 1}`, network.w1[j][0], gradW1[j][0]);
    network.w1[j][1] = update(`w₂ de la neurona oculta ${j + 1}`, network.w1[j][1], gradW1[j][1]);
    network.b1[j] = update(`sesgo de la neurona oculta ${j + 1}`, network.b1[j], gradB1[j]);
    network.w2[j] = update(`peso de salida de la neurona oculta ${j + 1}`, network.w2[j], gradW2[j]);
  }
  network.b2 = update("sesgo de salida", network.b2, gradB2);
  changes.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
  return changes[0];
}
function softmax(logits, temperature = 1) {
  const scaled = logits.map((value) => value / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((value) => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map((value) => value / total);
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { sigmoid, activate, makeDataset, createNetwork, forward, evaluate, trainEpoch, softmax };
}

if (typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const fmt = (value, digits = 2) => Number(value).toLocaleString("es-ES", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  const signed = (value, digits = 2) => `${value < 0 ? "−" : ""}${fmt(Math.abs(value), digits)}`;

  /* 1. Una neurona */
  const neuronInputs = ["x1", "x2", "w1", "w2", "b"];
  function drawActivation(name, currentZ, currentA) {
    const canvas = $("activationCanvas");
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#fffdf8";
    ctx.fillRect(0, 0, width, height);
    const left = 48, right = width - 24, top = 22, bottom = height - 38;
    const xFor = (z) => left + ((z + 4) / 8) * (right - left);
    const yMin = name === "sigmoid" ? -0.12 : name === "tanh" ? -1.18 : -0.25;
    const yMax = name === "relu" ? 4.2 : 1.18;
    const yFor = (a) => bottom - ((a - yMin) / (yMax - yMin)) * (bottom - top);
    ctx.strokeStyle = "#ddd2bf";
    ctx.lineWidth = 1;
    for (let z = -4; z <= 4; z += 2) {
      ctx.beginPath(); ctx.moveTo(xFor(z), top); ctx.lineTo(xFor(z), bottom); ctx.stroke();
      ctx.fillStyle = "#5d687c"; ctx.font = "13px system-ui"; ctx.textAlign = "center";
      ctx.fillText(String(z), xFor(z), height - 14);
    }
    if (yMin < 0 && yMax > 0) {
      ctx.beginPath(); ctx.moveTo(left, yFor(0)); ctx.lineTo(right, yFor(0)); ctx.stroke();
    }
    ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 4; ctx.beginPath();
    for (let i = 0; i <= 240; i++) {
      const z = -4 + (i / 240) * 8;
      const x = xFor(z), y = yFor(activate(name, z));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    const cx = xFor(Math.max(-4, Math.min(4, currentZ)));
    const cy = yFor(Math.max(yMin, Math.min(yMax, currentA)));
    ctx.fillStyle = "#e86a2c";
    ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "white"; ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = "#17233b"; ctx.font = "700 14px system-ui"; ctx.textAlign = "left";
    ctx.fillText("z →", right - 38, height - 14);
    ctx.fillText("a", 16, top + 4);
  }
  function updateNeuron() {
    const values = Object.fromEntries(neuronInputs.map((id) => [id, Number($(id).value)]));
    for (const id of neuronInputs) $(`${id}Out`).textContent = fmt(values[id]);
    const z = values.x1 * values.w1 + values.x2 * values.w2 + values.b;
    const activation = $("activation").value;
    const a = activate(activation, z);
    $("nodeX1").textContent = signed(values.x1);
    $("nodeX2").textContent = signed(values.x2);
    $("wireW1").textContent = `× ${signed(values.w1)}`;
    $("wireW2").textContent = `× ${signed(values.w2)}`;
    $("neuronZ").textContent = `z = ${signed(z)}`;
    $("neuronA").textContent = signed(a);
    const names = { sigmoid: "sigmoide", tanh: "tanh", relu: "ReLU" };
    $("neuronEquation").textContent =
      `z = (${signed(values.x1)} × ${signed(values.w1)}) + (${signed(values.x2)} × ${signed(values.w2)}) + ${signed(values.b)} = ${signed(z)}   →   a = ${names[activation]}(z) = ${signed(a)}`;
    if (activation === "sigmoid") {
      $("activationDetail").textContent =
        `Sigmoide: a = 1 / (1 + e^(−z)) = 1 / (1 + e^(${signed(-z)})) = ${signed(a, 3)}`;
    } else if (activation === "tanh") {
      $("activationDetail").textContent =
        `Tanh: a = (e^z − e^(−z)) / (e^z + e^(−z)) = ${signed(a, 3)} · salida entre −1 y 1`;
    } else {
      $("activationDetail").textContent =
        `ReLU: a = máx(0, z) = máx(0, ${signed(z)}) = ${signed(a, 3)} · no aplasta los valores positivos`;
    }
    drawActivation(activation, z, a);
  }
  neuronInputs.forEach((id) => $(id).addEventListener("input", updateNeuron));
  $("activation").addEventListener("change", updateNeuron);
  document.querySelectorAll("[data-neuron-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      const preset = button.dataset.neuronPreset;
      if (preset === "off") { $("w1").value = 0; $("w2").value = 0; $("b").value = -1.5; }
      if (preset === "invert") { $("w1").value = -Number($("w1").value); $("w2").value = -Number($("w2").value); }
      if (preset === "saturate") { $("x1").value = 2; $("x2").value = 2; $("w1").value = 3; $("w2").value = 3; $("b").value = 1; }
      updateNeuron();
    });
  });
  updateNeuron();

  /* 2. Red pequeña entrenable */
  let datasetKind = "xor";
  let data = makeDataset(datasetKind);
  let hiddenCount = 4;
  let seed = 7;
  let network = createNetwork(hiddenCount, seed);
  let epoch = 0;
  let lossHistory = [];
  let testPoint = { x: 0.58, y: 0.58 };
  let training = false;
  let animationId = null;
  let inferenceOnly = false;

  function recordMetrics() {
    const metrics = evaluate(network, data);
    if (lossHistory.length === 0 || lossHistory[lossHistory.length - 1].epoch !== epoch) {
      lossHistory.push({ epoch, loss: metrics.loss });
    } else {
      lossHistory[lossHistory.length - 1].loss = metrics.loss;
    }
    return metrics;
  }
  function colorForProbability(p) {
    // Azul (0) -> papel (0,5) -> naranja (1)
    const mix = (a, b, t) => Math.round(a + (b - a) * t);
    if (p < 0.5) {
      const t = p * 2;
      return `rgb(${mix(37, 246, t)}, ${mix(99, 241, t)}, ${mix(235, 231, t)})`;
    }
    const t = (p - 0.5) * 2;
    return `rgb(${mix(246, 232, t)}, ${mix(241, 106, t)}, ${mix(231, 44, t)})`;
  }
  function drawBoundary() {
    const canvas = $("boundaryCanvas");
    const ctx = canvas.getContext("2d");
    const size = canvas.width;
    const cells = 72;
    const cell = size / cells;
    for (let row = 0; row < cells; row++) {
      const y = 1 - ((row + 0.5) / cells) * 2;
      for (let col = 0; col < cells; col++) {
        const x = -1 + ((col + 0.5) / cells) * 2;
        const p = forward(network, x, y).probability;
        ctx.fillStyle = colorForProbability(p);
        ctx.fillRect(col * cell, row * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
    ctx.strokeStyle = "rgba(23,35,59,.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(size / 2, 0); ctx.lineTo(size / 2, size);
    ctx.moveTo(0, size / 2); ctx.lineTo(size, size / 2);
    ctx.stroke();
    for (const point of data) {
      const px = ((point.x + 1) / 2) * size;
      const py = ((1 - point.y) / 2) * size;
      ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = point.label ? "#e86a2c" : "#2563eb";
      ctx.fill(); ctx.strokeStyle = "white"; ctx.lineWidth = 2; ctx.stroke();
    }
    const tx = ((testPoint.x + 1) / 2) * size;
    const ty = ((1 - testPoint.y) / 2) * size;
    ctx.strokeStyle = "#17233b"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(tx, ty, 13, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(tx - 19, ty); ctx.lineTo(tx + 19, ty);
    ctx.moveTo(tx, ty - 19); ctx.lineTo(tx, ty + 19);
    ctx.stroke();
  }
  function svgEl(name, attrs = {}, text = "") {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text) el.textContent = text;
    return el;
  }
  function drawNetworkDiagram(result) {
    const svg = $("networkSvg");
    svg.innerHTML = "";
    const inputPos = [{ x: 62, y: 105 }, { x: 62, y: 225 }];
    const hiddenPos = Array.from({ length: hiddenCount }, (_, j) => ({
      x: 260,
      y: hiddenCount === 1 ? 165 : 48 + (j * 234) / (hiddenCount - 1),
    }));
    const outputPos = { x: 458, y: 165 };
    const edge = (from, to, weight) => {
      svg.append(svgEl("line", {
        x1: from.x, y1: from.y, x2: to.x, y2: to.y,
        stroke: weight >= 0 ? "#e86a2c" : "#2563eb",
        "stroke-width": Math.min(8, 1 + Math.abs(weight) * 2.4),
        opacity: 0.28 + Math.min(0.62, Math.abs(weight) * 0.28),
        "stroke-linecap": "round",
      }));
    };
    hiddenPos.forEach((pos, j) => {
      edge(inputPos[0], pos, network.w1[j][0]);
      edge(inputPos[1], pos, network.w1[j][1]);
      edge(pos, outputPos, network.w2[j]);
    });
    const node = (pos, radius, fill, label, value, dark = false) => {
      svg.append(svgEl("circle", { cx: pos.x, cy: pos.y, r: radius, fill, stroke: "#17233b", "stroke-width": 2 }));
      svg.append(svgEl("text", {
        x: pos.x, y: pos.y - 3, "text-anchor": "middle",
        fill: dark ? "white" : "#17233b", "font-size": 12, "font-weight": 800,
      }, label));
      svg.append(svgEl("text", {
        x: pos.x, y: pos.y + 15, "text-anchor": "middle",
        fill: dark ? "white" : "#17233b", "font-size": 13, "font-weight": 750,
      }, value));
    };
    node(inputPos[0], 31, "#dbeafe", "x₁", signed(testPoint.x));
    node(inputPos[1], 31, "#dbeafe", "x₂", signed(testPoint.y));
    hiddenPos.forEach((pos, j) => {
      const a = result.hiddenA[j];
      node(pos, 29, a >= 0 ? "#fde4d3" : "#dbeafe", `h${j + 1}`, signed(a));
    });
    node(outputPos, 38, "#17233b", "p", fmt(result.probability), true);
    svg.append(svgEl("text", { x: 62, y: 22, "text-anchor": "middle", fill: "#5d687c", "font-weight": 800, "font-size": 13 }, "ENTRADA"));
    svg.append(svgEl("text", { x: 260, y: 22, "text-anchor": "middle", fill: "#5d687c", "font-weight": 800, "font-size": 13 }, "CAPA OCULTA · tanh"));
    svg.append(svgEl("text", { x: 458, y: 22, "text-anchor": "middle", fill: "#5d687c", "font-weight": 800, "font-size": 13 }, "CLASE 1"));
  }
  function drawLoss() {
    const canvas = $("lossCanvas");
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#fffdf8"; ctx.fillRect(0, 0, width, height);
    const left = 54, right = width - 22, top = 24, bottom = height - 42;
    ctx.strokeStyle = "#ddd2bf"; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = top + (i / 4) * (bottom - top);
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    }
    if (lossHistory.length < 2) {
      ctx.fillStyle = "#5d687c"; ctx.font = "16px system-ui"; ctx.textAlign = "center";
      ctx.fillText("Entrena unas épocas y aquí aparecerá la bajada del error.", width / 2, height / 2);
      return;
    }
    const maxEpoch = Math.max(10, lossHistory[lossHistory.length - 1].epoch);
    const maxLoss = Math.max(0.05, ...lossHistory.map((item) => item.loss)) * 1.12;
    const xFor = (value) => left + (value / maxEpoch) * (right - left);
    const yFor = (value) => bottom - (value / maxLoss) * (bottom - top);
    ctx.strokeStyle = "#e86a2c"; ctx.lineWidth = 4; ctx.beginPath();
    lossHistory.forEach((item, index) => {
      const x = xFor(item.epoch), y = yFor(item.loss);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    const last = lossHistory[lossHistory.length - 1];
    ctx.fillStyle = "#17233b";
    ctx.beginPath(); ctx.arc(xFor(last.epoch), yFor(last.loss), 6, 0, Math.PI * 2); ctx.fill();
    ctx.font = "13px system-ui"; ctx.fillStyle = "#5d687c";
    ctx.textAlign = "left"; ctx.fillText(fmt(maxLoss, 3), 6, top + 4);
    ctx.fillText("0", 30, bottom + 4);
    ctx.textAlign = "right"; ctx.fillText(`${maxEpoch} épocas`, right, height - 14);
    ctx.textAlign = "left"; ctx.fillText("error", left, height - 14);
  }
  function renderNetwork() {
    const metrics = recordMetrics();
    const result = forward(network, testPoint.x, testPoint.y);
    drawBoundary();
    drawNetworkDiagram(result);
    drawLoss();
    $("epochStat").textContent = epoch.toLocaleString("es-ES");
    $("lossStat").textContent = fmt(metrics.loss, 4);
    $("accuracyStat").textContent = `${fmt(metrics.accuracy * 100, 1)} %`;
    $("paramStat").textContent = String(4 * hiddenCount + 1);
    const hiddenText = result.hiddenA.map((a, j) => `h${j + 1}=${signed(a)}`).join(" · ");
    $("inspector").innerHTML = `
      <div class="inspector-row"><span>Punto inspeccionado</span><strong>x₁=${signed(testPoint.x)}, x₂=${signed(testPoint.y)}</strong></div>
      <div class="inspector-row"><span>Activaciones ocultas</span><strong>${hiddenText}</strong></div>
      <div class="inspector-row"><span>Logit de salida</span><strong>${signed(result.logit, 3)}</strong></div>
      <div class="inspector-row"><span>p = probabilidad estimada de clase 1</span><strong>${fmt(result.probability * 100, 1)} %</strong></div>
      <div class="inspector-row"><span>Predicción</span><strong>${result.probability >= 0.5 ? "Naranja · clase 1" : "Azul · clase 0"}</strong></div>`;
  }
  function showLastUpdate(change, learningRate) {
    $("lastUpdate").innerHTML =
      `El mayor movimiento fue en <code>${change.name}</code>: pasó de <strong>${signed(change.oldValue, 4)}</strong> a ` +
      `<strong>${signed(change.newValue, 4)}</strong>. Su gradiente medio era <strong>${signed(change.gradient, 4)}</strong>, así que ` +
      `${signed(change.oldValue, 4)} − ${fmt(learningRate)} × (${signed(change.gradient, 4)}) = ${signed(change.newValue, 4)}.`;
  }
  function runEpochs(count) {
    if (inferenceOnly) return;
    const learningRate = Number($("learningRate").value);
    let biggest = null;
    for (let i = 0; i < count; i++) {
      biggest = trainEpoch(network, data, learningRate);
      epoch++;
      if (epoch % 5 === 0 || i === count - 1) recordMetrics();
    }
    if (biggest) showLastUpdate(biggest, learningRate);
    renderNetwork();
  }
  function stopTraining() {
    training = false;
    if (animationId) cancelAnimationFrame(animationId);
    animationId = null;
    $("toggleTrain").textContent = "▶ Entrenar";
  }
  function trainingFrame() {
    if (!training) return;
    runEpochs(4);
    animationId = requestAnimationFrame(trainingFrame);
  }
  function resetNetwork(newSeed = false) {
    stopTraining();
    if (newSeed) seed += 101;
    network = createNetwork(hiddenCount, seed);
    epoch = 0;
    lossHistory = [];
    $("lastUpdate").textContent = "Pesos reiniciados. Pulsa «1 época» y aquí verás el peso que más se movió, con sus números.";
    renderNetwork();
  }
  function setMode(inference) {
    inferenceOnly = inference;
    if (inference) stopTraining();
    $("trainMode").classList.toggle("active", !inference);
    $("inferMode").classList.toggle("active", inference);
    $("modeName").textContent = inference ? "solo inferencia" : "entrenamiento";
    $("modeHelp").textContent = inference
      ? "Pesos congelados: la red solo transforma entradas en salidas, como un LLM en uso normal."
      : "Los pesos pueden cambiar después de cada época.";
    for (const id of ["stepOne", "stepTen", "stepHundred", "toggleTrain", "resetNetwork", "newSeed", "datasetSelect", "hiddenSelect", "learningRate"]) {
      $(id).disabled = inference;
    }
  }
  $("learningRate").addEventListener("input", () => { $("lrOut").textContent = fmt(Number($("learningRate").value)); });
  $("datasetSelect").addEventListener("change", (event) => {
    datasetKind = event.target.value;
    data = makeDataset(datasetKind);
    resetNetwork(false);
  });
  $("hiddenSelect").addEventListener("change", (event) => {
    hiddenCount = Number(event.target.value);
    resetNetwork(false);
  });
  $("stepOne").addEventListener("click", () => runEpochs(1));
  $("stepTen").addEventListener("click", () => runEpochs(10));
  $("stepHundred").addEventListener("click", () => runEpochs(100));
  $("toggleTrain").addEventListener("click", () => {
    if (training) { stopTraining(); return; }
    training = true;
    $("toggleTrain").textContent = "⏸ Pausar";
    trainingFrame();
  });
  $("resetNetwork").addEventListener("click", () => resetNetwork(false));
  $("newSeed").addEventListener("click", () => resetNetwork(true));
  $("trainMode").addEventListener("click", () => setMode(false));
  $("inferMode").addEventListener("click", () => setMode(true));
  $("boundaryCanvas").addEventListener("click", (event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    testPoint = {
      x: Math.max(-1, Math.min(1, ((event.clientX - rect.left) / rect.width) * 2 - 1)),
      y: Math.max(-1, Math.min(1, 1 - ((event.clientY - rect.top) / rect.height) * 2)),
    };
    renderNetwork();
  });
  renderNetwork();

  /* 3. Maqueta de siguiente token */
  const contexts = {
    gato: {
      text: "El gato duerme sobre el",
      candidates: [["tejado", 0.34], ["sofá", 0.28], ["suelo", 0.18], ["coche", 0.11], ["libro", 0.09]],
    },
    capital: {
      text: "La capital de Francia es",
      candidates: [["París", 0.93], ["Lyon", 0.03], ["Marsella", 0.02], ["Bruselas", 0.01], ["Madrid", 0.01]],
    },
    suma: {
      text: "2 + 2 =",
      candidates: [["4", 0.97], ["5", 0.015], ["22", 0.008], ["3", 0.004], ["cuatro", 0.003]],
    },
    triste: {
      text: "Estoy triste porque",
      candidates: [["perdí", 0.27], ["no", 0.24], ["me", 0.21], ["ha", 0.16], ["todo", 0.12]],
    },
  };
  function currentTokenDistribution() {
    const context = contexts[$("contextSelect").value];
    const logits = context.candidates.map(([, probability]) => Math.log(probability));
    const probabilities = softmax(logits, Number($("temperature").value));
    return context.candidates.map(([token], index) => ({ token, probability: probabilities[index] }));
  }
  function renderTokens() {
    $("tempOut").textContent = fmt(Number($("temperature").value));
    const distribution = currentTokenDistribution();
    $("tokenBars").innerHTML = distribution.map(({ token, probability }) => `
      <div class="token-row">
        <strong>${token}</strong>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.max(0.6, probability * 100)}%"></div></div>
        <output>${fmt(probability * 100, 1)} %</output>
      </div>`).join("");
  }
  function chooseToken(sample) {
    const context = contexts[$("contextSelect").value];
    const distribution = currentTokenDistribution();
    let chosen = distribution.reduce((best, item) => item.probability > best.probability ? item : best);
    if (sample) {
      let roll = Math.random();
      for (const item of distribution) {
        roll -= item.probability;
        if (roll <= 0) { chosen = item; break; }
      }
    }
    $("tokenResult").innerHTML =
      `<strong>${context.text} ${chosen.token}</strong><br>` +
      `<span class="small">${sample ? "Muestreado" : "Elegido por máxima probabilidad"} con ${fmt(chosen.probability * 100, 1)} % tras aplicar temperatura ${fmt(Number($("temperature").value))}. En un LLM real, ese token se añadiría al contexto y la red se ejecutaría otra vez.</span>`;
  }
  $("contextSelect").addEventListener("change", () => {
    renderTokens();
    $("tokenResult").textContent = "Contexto cambiado. Genera un token.";
  });
  $("temperature").addEventListener("input", renderTokens);
  $("greedyToken").addEventListener("click", () => chooseToken(false));
  $("sampleToken").addEventListener("click", () => chooseToken(true));
  renderTokens();

  /* 4. Comprobación rápida */
  document.querySelectorAll(".quiz-item").forEach((item) => {
    const feedback = item.querySelector(".feedback");
    item.querySelectorAll("button").forEach((button) => {
      button.addEventListener("click", () => {
        const correct = button.dataset.choice === item.dataset.answer;
        item.querySelectorAll("button").forEach((candidate) => {
          candidate.classList.toggle("correct", candidate.dataset.choice === item.dataset.answer);
          candidate.classList.toggle("wrong", candidate === button && !correct);
        });
        feedback.textContent = correct
          ? "Correcto. Esa es la distinción que importa."
          : "No. Fíjate en la opción marcada en verde y en qué parte hace realmente el trabajo.";
      });
    });
  });
}
