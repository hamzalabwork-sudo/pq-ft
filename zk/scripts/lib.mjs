// Shared helpers for log_roots.mjs and log_bench.mjs: independent recomputation of the Poseidon roots
// with circomlibjs (the same builders as bench.mjs), EdDSA-Poseidon checks, and wtns mutation tests.
import { buildPoseidon, buildEddsa, newMemEmptyTrie } from "circomlibjs";
import * as snarkjs from "snarkjs";
import { readFileSync, writeFileSync, unlinkSync } from "node:fs";

export const poseidon = await buildPoseidon();
export const F = poseidon.F;
export const H = (xs) => F.toObject(poseidon(xs.map((x) => BigInt(x))));

export function merkle(leaves, depth) {          // as in bench.mjs
  const zeros = [0n];
  for (let i = 0; i < depth; i++) zeros.push(H([zeros[i], zeros[i]]));
  const levels = [leaves.slice()];
  for (let i = 0; i < depth; i++) {
    const cur = levels[i], next = [];
    for (let j = 0; j < cur.length; j += 2) next.push(H([cur[j], j + 1 < cur.length ? cur[j + 1] : zeros[i]]));
    levels.push(next.length ? next : [zeros[i + 1]]);
  }
  return levels[depth][0];
}

// bundle (written by experiments/zk_log_compliance.py or the tests):
//   manifests: [[c, v, dHi, dLo], ...] in log order; revoked: [[c, v, dHi, dLo], ...];
//   devices: [[x, c] | [x, c, Ax, Ay], ...] in tree order; logDepth, devDepth; reports: [{A, R8, S, manifest, epoch}]
//   optional per-class policy: policy: [[classId, vMin], ...], policyDepth (leaves Poseidon(5, c, vMin),
//   sorted here by classId, independently of the order Python wrote them in)
export async function rootsFromBundle(b) {
  const mLeaves = b.manifests.map((m) => H([1n, ...m]));
  const logRoot = merkle(mLeaves, b.logDepth);
  const smt = await newMemEmptyTrie();
  for (const m of b.revoked) await smt.insert(F.e(H([1n, ...m])), F.e(1n));
  const revRoot = F.toObject(smt.root);
  const devRoot = merkle(b.devices.map((d) => H([2n, ...d])), b.devDepth);
  const out = { logRoot: logRoot.toString(), revRoot: revRoot.toString(), devRoot: devRoot.toString() };
  if (b.policy) {
    const sorted = b.policy.map((p) => p.map(BigInt)).sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : 0));
    out.policyRoot = merkle(sorted.map((p) => H([5n, ...p])), b.policyDepth).toString();
  }
  return out;
}

export async function checkReports(reports) {
  const eddsa = await buildEddsa();
  return reports.map((r) => {
    const msg = H([4n, H([1n, ...r.manifest]), BigInt(r.epoch)]);
    return eddsa.verifyPoseidon(F.e(msg), { R8: r.R8.map((x) => F.e(BigInt(x))), S: BigInt(r.S) },
      r.A.map((x) => F.e(BigInt(x))));
  });
}

// --- witness-mutation tests against the R1CS (as in bench.mjs) ---------------------------------------
export function wireMap(symFile) {
  const wire = new Map();
  for (const line of readFileSync(symFile, "utf8").split("\n")) {
    const [, w, , sig] = line.trim().split(",");
    if (sig) wire.set(sig, +w);
  }
  return wire;
}
function readLE(buf, off, n) { let v = 0n; for (let i = n - 1; i >= 0; i--) v = (v << 8n) | BigInt(buf[off + i]); return v; }
function writeLE(buf, off, n, v) { for (let i = 0; i < n; i++) { buf[off + i] = Number(v & 0xffn); v >>= 8n; } }
export function wtnsLayout(buf) {
  if (buf.toString("ascii", 0, 4) !== "wtns") throw new Error("not a wtns file");
  const nSec = buf.readUInt32LE(8);
  let pos = 12, n8, q, dataOff;
  for (let i = 0; i < nSec; i++) {
    const type = buf.readUInt32LE(pos), size = Number(buf.readBigUInt64LE(pos + 4)), d = pos + 12;
    if (type === 1) { n8 = buf.readUInt32LE(d); q = readLE(buf, d + 4, n8); }
    if (type === 2) dataOff = d;
    pos = d + size;
  }
  return { n8, q, dataOff };
}
export const quiet = (sink) => ({ info() {}, debug() {}, error: (m) => sink.push(m), warn: (m) => sink.push(m) });

export async function mutate({ baseBuf, list, wire, r1csFile, zkey, vkey, tmpFile }) {
  const lay = wtnsLayout(baseBuf);
  const res = [];
  for (const [sig, how, f] of list) {
    const w = wire.get(sig);
    if (w === undefined || w < 0) throw new Error(`signal ${sig} has no witness index`);
    const buf = Buffer.from(baseBuf), off = lay.dataOff + w * lay.n8;
    const before = readLE(buf, off, lay.n8), after = f(before, lay.q);
    writeLE(buf, off, lay.n8, after);
    writeFileSync(tmpFile, buf);
    const msgs = [];
    const ok = await snarkjs.wtns.check(r1csFile, tmpFile, quiet(msgs));
    const { proof: mp, publicSignals: mps } = await snarkjs.groth16.prove(zkey, tmpFile);
    const proofVerifies = await snarkjs.groth16.verify(vkey, mps, mp);
    unlinkSync(tmpFile);
    res.push({ signal: sig, wire: w, mutation: how, rejected: !ok && !proofVerifies, r1csCheck: ok ? "pass" : "fail",
      proofVerifies, failedAt: (msgs.find((m) => /constraint/.test(m)) || "").replace(/^.*constraint /, "constraint ") });
  }
  return res;
}
export const flipBit = (v) => 1n - v, xor1 = (v) => v ^ 1n, plus1 = (v, q) => (v + 1n) % q;
export const minus1 = (v, q) => (v + q - 1n) % q;
