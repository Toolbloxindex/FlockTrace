/* Radio measurements to a three-dimensional estimate. All computation is local. */
const Radio = (() => {
  "use strict";
  const W = 128, K = 384;
  function halfArray(encoded) {
    const bytes = atob(encoded);
    const out = new Float64Array(bytes.length / 2);
    for (let i = 0, q = 0; i < bytes.length; i += 2, q++) {
      const v = bytes.charCodeAt(i) + 256 * bytes.charCodeAt(i + 1);
      const e = (v >>> 10) & 31, f = v & 1023;
      if (e === 31) throw new Error("Nonfinite parameter");
      const a = e ? (1 + f / 1024) * Math.pow(2, e - 15) : f / 16777216;
      out[q] = v & 32768 ? -a : a;
    }
    return out;
  }
  function linear(x, w, name) {
    const a = w[name + ".weight"], b = w[name + ".bias"];
    if (a.length !== x.length * b.length) throw new Error("Invalid dense layer");
    const y = new Float64Array(b.length);
    for (let j = 0, p = 0; j < y.length; j++) {
      let v = b[j];
      for (let k = 0; k < x.length; k++) v += x[k] * a[p++];
      y[j] = v;
    }
    return y;
  }
  function norm(x, w, name) {
    const a = w[name + ".weight"], b = w[name + ".bias"];
    const y = new Float64Array(W);
    let sum = 0, sq = 0;
    for (let j = 0; j < W; j++) sum += x[j];
    for (let j = 0; j < W; j++) {
      y[j] = x[j] - sum / W;
      sq += y[j] * y[j];
    }
    const scale = 1 / Math.sqrt(sq / W + 1e-5);
    for (let j = 0; j < W; j++) y[j] = y[j] * scale * a[j] + b[j];
    return y;
  }
  function network(features, w) {
    const h = linear(features, w, "0");
    for (let i = 1; i <= 4; i++) {
      const z = linear(norm(h, w, i + ".norm"), w, i + ".stream.0");
      for (let j = 0; j < z.length; j++) z[j] /= 1 + Math.exp(-z[j]);
      const residual = linear(z, w, i + ".stream.3");
      for (let j = 0; j < h.length; j++) h[j] += residual[j];
    }
    const logits = linear(norm(h, w, "5"), w, "6");
    const max = Math.max(...logits);
    let total = 0;
    for (let j = 0; j < K; j++) total += (logits[j] = Math.exp(logits[j] - max));
    for (let j = 0; j < K; j++) logits[j] /= total;
    return logits;
  }
  function features(raw, tag) {
    if (raw.length !== 8 || tag < 0 || tag > 3) throw new Error("Invalid tag sample");
    const v = new Float64Array(20);
    let n = 0;
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const d = (raw[i] - raw[j]) * Math.PI / 180;
        v[n] = Math.cos(d);
        v[n + 6] = Math.sin(d);
        n++;
      }
      v[12 + i] = Math.max(-5, Math.min(5, (raw[i+4] + 56) / 6));
    }
    v[16 + tag] = 1;
    return v;
  }
  function d2(a, b) {
    const x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
    return x*x + y*y + z*z;
  }
  function prepare(model) {
    const { nodes, weights } = model;
    if (nodes.length !== K || weights.length !== 2) throw new Error("Invalid model");
    const kernel = new Float64Array(K * K);
    for (let i = 0; i < K; i++) {
      for (let j = 0; j <= i; j++) {
        kernel[i*K+j] = kernel[j*K+i] = Math.exp(-d2(nodes[i], nodes[j]) / 2048);
      }
    }
    const nets = weights.map(row =>
      Object.fromEntries(Object.entries(row).map(([k, v]) => [k, halfArray(v)]))
    );
    return {kernel, nodes, nets};
  }
  function locate(model, frame, tag) {
    const f = features(frame, tag);
    const {nodes, kernel, nets} = model;
    const prob = network(f, nets[0]);
    const second = network(f, nets[1]);
    for (let j = 0; j < K; j++) prob[j] = (prob[j] + second[j]) * 0.5;
    let winning = -1, index = 0;
    for (let i = 0, pos = 0; i < K; i++) {
      let sum = 0;
      for (let j = 0; j < K; j++) sum += kernel[pos++] * prob[j];
      if (sum > winning) { winning = sum; index = i; }
    }
    const xyz = [0, 0, 0];
    for (let j = 0; j < K; j++) {
      const w = kernel[index*K+j] * prob[j] / winning;
      xyz[0] += w * nodes[j][0];
      xyz[1] += w * nodes[j][1];
      xyz[2] += w * nodes[j][2];
    }
    let support = 0;
    for (let j = 0; j < K; j++) if (d2(nodes[j], xyz) <= 2500) support += prob[j];
    return { xyz, support, prob };
  }
  return {prepare, locate, features, d2, halfArray};
})();
