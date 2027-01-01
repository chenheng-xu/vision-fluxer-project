// Demo of the project page: ViF-T in the browser with ONNX Runtime Web. Images stay on the device.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const MODEL = 'demo/vif_tiny.onnx';
const SIZE = 224;
const $ = (id) => document.getElementById(id);
const say = (text) => ($('status').textContent = text);
let session, classes, last;

/* The model is downloaded once, at the first click. */
async function load() {
  if (session) return session;
  $('bar').hidden = false;
  say('Downloading the model…');
  const [ort, names, response] = await Promise.all([import(`${ORT}ort.wasm.min.mjs`), fetch('demo/classes.json').then((r) => r.json()), fetch(MODEL)]);
  if (!response.ok) throw new Error(`${MODEL}: ${response.status}`);
  const total = +response.headers.get('content-length') || 32.7e6, parts = [], reader = response.body.getReader();
  for (let got = 0; ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    $('bar').value = Math.min(1, got / total);
    say(`Downloading the model, ${(got / 1e6).toFixed(0)} MB`);
  }
  say('Preparing the model…');
  await new Promise((r) => setTimeout(r, 30));
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;
  const bytes = new Uint8Array(await new Blob(parts).arrayBuffer());
  // The graph optimizer of ONNX Runtime Web fails on the 8-bit weights; the plain graph runs.
  session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'disabled' });
  session.Tensor = ort.Tensor;
  classes = names;
  return session;
}

/* As in the evaluation: the short side to 256 pixels, then the central 224 x 224. */
function draw(source, w, h) {
  const canvas = $('image'), c = canvas.getContext('2d', { willReadFrequently: true }), s = 256 / Math.min(w, h);
  canvas.width = canvas.height = SIZE;
  c.imageSmoothingQuality = 'high';
  c.drawImage(source, (SIZE - w * s) / 2, (SIZE - h * s) / 2, w * s, h * s);
}

async function classify() {
  $('run').disabled = true;
  try {
    const model = await load();
    say('Running…');
    await new Promise((r) => setTimeout(r, 30));
    const { data } = $('image').getContext('2d').getImageData(0, 0, SIZE, SIZE), x = new Float32Array(3 * SIZE * SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) for (let c = 0; c < 3; c++) x[c * SIZE * SIZE + i] = data[4 * i + c] / 255;
    const t = performance.now();
    last = await model.run({ image: new model.Tensor('float32', x, [1, 3, SIZE, SIZE]) });
    say(`${((performance.now() - t) / 1000).toFixed(1)} s on this device`);
    results();
  } catch (e) {
    say(`The demo could not run here (${e.message}).`);
  }
  $('bar').hidden = true;
  $('run').disabled = false;
}

function results() {
  const p = last.probabilities.data, top = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, 5);
  $('top').innerHTML = top.map((k) => `<li><span>${classes[k]}</span><em>${(100 * p[k]).toFixed(1)}%</em><i style="width:${100 * p[k]}%"></i></li>`).join('');
  kernel();
}

/* Mean over the channels of |c|, at the chosen stage. */
function kernel() {
  if (!last) return;
  const { data, dims } = last[$('stage').value], [, D, h, w] = dims, v = new Float32Array(h * w);
  for (let d = 0, i = 0; d < D; d++) for (let j = 0; j < h * w; j++, i++) v[j] += Math.abs(data[i]) / D;
  const order = [...v].sort((a, b) => a - b), lo = order[Math.floor(0.02 * order.length)], hi = order[Math.floor(0.98 * order.length)];
  const small = new OffscreenCanvas(w, h), c = small.getContext('2d'), out = c.createImageData(w, h);
  const A = [250, 248, 253], B = [167, 139, 205], C = [63, 20, 117];
  v.forEach((u, j) => {
    const t = Math.min(1, Math.max(0, (u - lo) / (hi - lo || 1))) * 2, [a, b] = t < 1 ? [A, B] : [B, C], f = t < 1 ? t : t - 1;
    for (let k = 0; k < 3; k++) out.data[4 * j + k] = a[k] + (b[k] - a[k]) * f;
    out.data[4 * j + 3] = 255;
  });
  c.putImageData(out, 0, 0);
  const canvas = $('kernel'), g = canvas.getContext('2d');
  canvas.width = canvas.height = 2 * SIZE;
  g.imageSmoothingEnabled = false;
  g.drawImage(small, 0, 0, canvas.width, canvas.height);
}

async function use(blob, pressed) {
  let bitmap;
  try { bitmap = await createImageBitmap(blob); } catch { return say('This file is not an image the browser can read.'); }
  draw(bitmap, bitmap.width, bitmap.height);
  document.querySelectorAll('#samples button').forEach((b) => b.setAttribute('aria-pressed', b === pressed));
  $('top').innerHTML = '';
  last = null;
  $('kernel').getContext('2d').clearRect(0, 0, $('kernel').width, $('kernel').height);
  if (session) classify();
  else say('');
}

document.querySelectorAll('#samples button').forEach((b) => (b.onclick = async () => use(await (await fetch(b.dataset.src)).blob(), b)));
$('file').onchange = (e) => e.target.files[0] && use(e.target.files[0]);
$('run').onclick = classify;
$('stage').onchange = kernel;
const drop = $('drop');
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) use(e.dataTransfer.files[0]); };
document.querySelector('#samples button').click();
