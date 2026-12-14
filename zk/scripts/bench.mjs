// Build a patch-compliance witness for PQ-FT, prove it with Groth16, verify it, and run negative tests.
//
//   node scripts/bench.mjs <build_dir> <name> <logDepth> <devDepth> <smtLevels> <reps> <out.json>
//
// Trees: M manifests (10 device classes, sequence numbers 1..100) in a Poseidon log tree of the given
// depth, D enrolled devices, R revoked manifests in a circomlib sparse Merkle tree. Empty leaves are 0.
// Times are wall-clock medians on this host (snarkjs uses worker threads).
//
// Soundness checks written to the output:
//   negatives          six tests that must be rejected: four false statements (kind "statement": witness
//                      generation or verification fails) and two "public-input binding" checks (the honest
//                      proof must not verify against a changed log root or epoch).
//   witnessMutations   the honest witness is written to a .wtns file and must satisfy the R1CS
//                      (snarkjs wtns check); copies with one private signal altered must not. This tests the
//                      constraints directly, independently of the witness generator's own asserts.
//   isOld0One          the same for an SMT exclusion proof that ends at an empty slot (revIsOld0 = 1):
//                      the honest witness must pass and give a verifying proof, two mutations must fail.
import { buildPoseidon, newMemEmptyTrie } from "circomlibjs";
import * as snarkjs from "snarkjs";
import { readFileSync, writeFileSync, statSync, unlinkSync } from "node:fs";
import { createHash } from "node:crypto";
import { performance } from "node:perf_hooks";

const [buildDir, name, logDepthS, devDepthS, smtLevelsS, repsS, outPath] = process.argv.slice(2);
const logDepth = +logDepthS, devDepth = +devDepthS, smtLevels = +smtLevelsS, reps = +repsS;
const M = 1000, D = 1000, R = 1000, CLASSES = 10;

const poseidon = await buildPoseidon();
const F = poseidon.F;
const H = (xs) => F.toObject(poseidon(xs));

// deterministic pseudo-random 128-bit values
const rnd128 = (tag) => BigInt("0x" + createHash("sha256").update(tag).digest("hex").slice(0, 32));

function merkle(leaves, depth) {
  const zeros = [0n];
  for (let i = 0; i < depth; i++) zeros.push(H([zeros[i], zeros[i]]));
  const levels = [leaves.slice()];
  for (let i = 0; i < depth; i++) {
    const cur = levels[i], next = [];
    for (let j = 0; j < cur.length; j += 2) next.push(H([cur[j], j + 1 < cur.length ? cur[j + 1] : zeros[i]]));
    levels.push(next.length ? next : [zeros[i + 1]]);
  }
  const root = levels[depth][0];
  const path = (idx) => {
    const siblings = [], bits = [];
    for (let i = 0; i < depth; i++) {
      const s = idx ^ 1;
      siblings.push(s < levels[i].length ? levels[i][s] : zeros[i]);
      bits.push(idx & 1);
      idx >>= 1;
    }
    return { siblings, bits };
  };
  return { root, path };
}

// manifests
const manifests = [];
for (let i = 0; i < M; i++) {
  const cls = BigInt(i % CLASSES), seq = BigInt(1 + Math.floor(i / CLASSES));
  const d = [rnd128(`img-hi-${i}`), rnd128(`img-lo-${i}`)];
  manifests.push({ cls, seq, d, leaf: H([1n, cls, seq, d[0], d[1]]) });
}
const logTree = merkle(manifests.map((m) => m.leaf), logDepth);

// devices
const devices = [];
for (let i = 0; i < D; i++) {
  const secret = rnd128(`dev-secret-${i}`), cls = BigInt(i % CLASSES);
  devices.push({ secret, cls, leaf: H([2n, secret, cls]) });
}
const devTree = merkle(devices.map((d) => d.leaf), devDepth);

// revocation tree: R revoked keys; the last-but-one release of class 3 is among them
const TARGET_DEV = 3;               // class 3
const GOOD = 990 + 3;               // newest release of class 3 (seq 100)
const REVOKED = 980 + 3;            // seq 99 of class 3, revoked
async function revocationTree(extraRevoked) {
  const smt = await newMemEmptyTrie();
  for (let i = 0; i < R - 1; i++) await smt.insert(H([rnd128(`revoked-${i}`), 0n]), 1n);
  for (const k of extraRevoked) await smt.insert(k, 1n);
  return smt;
}
const smt = await revocationTree([manifests[REVOKED].leaf]);
const revRoot = F.toObject(smt.root);

async function exclusion(key) {
  const res = await smt.find(key);
  const sib = res.siblings.map((s) => F.toObject(s));
  if (sib.length > smtLevels) throw new Error("SMT deeper than smtLevels");
  while (sib.length < smtLevels) sib.push(0n);
  return {
    found: res.found,
    revSiblings: sib,
    revOldKey: res.isOld0 ? 0n : F.toObject(res.notFoundKey ?? res.foundKey ?? F.zero),
    revOldValue: res.isOld0 ? 0n : F.toObject(res.notFoundValue ?? res.foundValue ?? F.zero),
    revIsOld0: res.isOld0 ? 1n : 0n,
  };
}

async function inputFor(devIdx, manIdx, vMin, epoch = 7n) {
  const dev = devices[devIdx], man = manifests[manIdx];
  const lp = logTree.path(manIdx), dp = devTree.path(devIdx);
  const ex = await exclusion(man.leaf);
  delete ex.found;
  return {
    logRoot: logTree.root, devRoot: devTree.root, revRoot, vMin, epoch,
    devSecret: dev.secret, devClass: man.cls, devSiblings: dp.siblings, devPathBits: dp.bits,
    seq: man.seq, digest: man.d, logSiblings: lp.siblings, logPathBits: lp.bits, ...ex,
  };
}
const str = (o) => JSON.parse(JSON.stringify(o, (_, v) => (typeof v === "bigint" ? v.toString() : v)));

const wasm = `${buildDir}/${name}_js/${name}.wasm`;
const zkey = `${buildDir}/${name}.zkey`;
const vkey = JSON.parse(readFileSync(`${buildDir}/${name}_vkey.json`, "utf8"));
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };

// honest proof: device 3 (class 3) runs the newest class-3 release, vMin = 50
const good = str(await inputFor(TARGET_DEV, GOOD, 50n));
writeFileSync(`${buildDir}/${name}_input.json`, JSON.stringify(good));

const witnessMs = [], proveMs = [], verifyMs = [];
let proof, publicSignals;
for (let r = 0; r < reps + 1; r++) {            // first run is a warm-up and is discarded
  const wtns = { type: "mem" };
  let t0 = performance.now();
  await snarkjs.wtns.calculate(good, wasm, wtns);
  let t1 = performance.now();
  ({ proof, publicSignals } = await snarkjs.groth16.prove(zkey, wtns));
  let t2 = performance.now();
  const ok = await snarkjs.groth16.verify(vkey, publicSignals, proof);
  let t3 = performance.now();
  if (!ok) throw new Error("honest proof did not verify");
  if (r > 0) { witnessMs.push(t1 - t0); proveMs.push(t2 - t1); verifyMs.push(t3 - t2); }
}
// the public nullifier is the tagged hash of (secret, epoch) and never a device leaf
{
  const dev = devices[TARGET_DEV];
  if (BigInt(publicSignals[0]) !== H([3n, dev.secret, 7n])) throw new Error("unexpected nullifier");
  if (devices.some((d) => d.leaf === BigInt(publicSignals[0]))) throw new Error("nullifier equals a device leaf");
}
// verification is independent of circuit size; time it separately with more repetitions
verifyMs.length = 0;
for (let r = 0; r < 5 * reps + 1; r++) {
  const t0 = performance.now();
  await snarkjs.groth16.verify(vkey, publicSignals, proof);
  if (r > 0) verifyMs.push(performance.now() - t0);
}
writeFileSync(`${buildDir}/${name}_proof.json`, JSON.stringify(proof));
writeFileSync(`${buildDir}/${name}_public.json`, JSON.stringify(publicSignals));
const calldata = await snarkjs.groth16.exportSolidityCallData(proof, publicSignals);
writeFileSync(`${buildDir}/${name}_calldata.txt`, calldata);

// negative tests: each must fail at witness generation or verification
async function mustFail(label, fn) {
  try { await fn(); return { test: label, rejected: false }; }
  catch (e) { return { test: label, rejected: true, reason: String(e.message || e).split("\n")[0].slice(0, 120) }; }
}
async function proveInput(inp) {
  const w = { type: "mem" };
  await snarkjs.wtns.calculate(str(inp), wasm, w);
  const { proof: p, publicSignals: ps } = await snarkjs.groth16.prove(zkey, w);
  if (!(await snarkjs.groth16.verify(vkey, ps, p))) throw new Error("verification failed");
}
const negatives = [];
negatives.push(await mustFail("revoked manifest", async () => proveInput(await inputFor(TARGET_DEV, REVOKED, 50n))));
negatives.push(await mustFail("version below vMin", async () => proveInput(await inputFor(TARGET_DEV, GOOD, 101n))));
negatives.push(await mustFail("manifest of another class", async () => proveInput(await inputFor(TARGET_DEV + 1, GOOD, 50n))));
negatives.push(await mustFail("manifest not in log", async () => {
  const inp = await inputFor(TARGET_DEV, GOOD, 50n); inp.digest = [inp.digest[0] ^ 1n, inp.digest[1]]; return proveInput(inp);
}));
for (const t of negatives) t.kind = "statement";
const binding = [];
binding.push(await mustFail("wrong log root (public input)", async () => {
  const ps = [...publicSignals]; ps[1] = (BigInt(ps[1]) ^ 1n).toString();
  if (!(await snarkjs.groth16.verify(vkey, ps, proof))) throw new Error("verification failed");
}));
binding.push(await mustFail("replayed proof for another epoch", async () => {
  const ps = [...publicSignals]; ps[5] = (BigInt(ps[5]) + 1n).toString();
  if (!(await snarkjs.groth16.verify(vkey, ps, proof))) throw new Error("verification failed");
}));
for (const t of binding) { t.kind = "public-input binding"; negatives.push(t); }

// witness-mutation tests against the R1CS
const r1csFile = `${buildDir}/${name}.r1cs`;
const wire = new Map();          // signal name -> witness (wire) index, from the .sym file
for (const line of readFileSync(`${buildDir}/${name}.sym`, "utf8").split("\n")) {
  const [, w, , sig] = line.trim().split(",");
  if (sig) wire.set(sig, +w);
}
function wtnsLayout(buf) {        // wtns: "wtns", version, nSections, then (type u32, size u64, data)
  if (buf.toString("ascii", 0, 4) !== "wtns") throw new Error("not a wtns file");
  const nSec = buf.readUInt32LE(8);
  let pos = 12, n8, q, nW, dataOff;
  for (let i = 0; i < nSec; i++) {
    const type = buf.readUInt32LE(pos), size = Number(buf.readBigUInt64LE(pos + 4)), d = pos + 12;
    if (type === 1) { n8 = buf.readUInt32LE(d); q = readLE(buf, d + 4, n8); nW = buf.readUInt32LE(d + 4 + n8); }
    if (type === 2) dataOff = d;
    pos = d + size;
  }
  return { n8, q, nW, dataOff };
}
function readLE(buf, off, n) { let v = 0n; for (let i = n - 1; i >= 0; i--) v = (v << 8n) | BigInt(buf[off + i]); return v; }
function writeLE(buf, off, n, v) { for (let i = 0; i < n; i++) { buf[off + i] = Number(v & 0xffn); v >>= 8n; } }
const quiet = (sink) => ({ info() {}, debug() {}, error: (m) => sink.push(m), warn: (m) => sink.push(m) });

const honestWtns = `${buildDir}/${name}_honest.wtns`;
await snarkjs.wtns.calculate(good, wasm, honestWtns);
const honestWitnessCheck = await snarkjs.wtns.check(r1csFile, honestWtns, quiet([]));
const honestBuf = readFileSync(honestWtns);
const lay = wtnsLayout(honestBuf);
const flipBit = (v) => 1n - v, xor1 = (v) => v ^ 1n, plus1 = (v) => (v + 1n) % lay.q;
const MUTATIONS = [
  ["main.logPathBits[0]", "1 - v", flipBit],
  ["main.logSiblings[0]", "v XOR 1", xor1],
  ["main.devPathBits[0]", "1 - v", flipBit],
  ["main.revIsOld0", "1 - v", flipBit],
  ["main.revOldKey", "v XOR 1", xor1],
  ["main.seq", "v + 1", plus1],
];
async function mutate(baseBuf, list) {
  const res = [];
  for (const [sig, how, f] of list) {
    const w = wire.get(sig);
    if (w === undefined || w < 0) throw new Error(`signal ${sig} has no witness index`);
    const buf = Buffer.from(baseBuf), off = lay.dataOff + w * lay.n8;
    const before = readLE(buf, off, lay.n8), after = f(before);
    writeLE(buf, off, lay.n8, after);
    const file = `${buildDir}/${name}_mut.wtns`;
    writeFileSync(file, buf);
    const msgs = [];
    const ok = await snarkjs.wtns.check(r1csFile, file, quiet(msgs));
    // the same mutated witness fed to the prover must not give a verifying proof either
    const { proof: mp, publicSignals: mps } = await snarkjs.groth16.prove(zkey, file);
    const proofVerifies = await snarkjs.groth16.verify(vkey, mps, mp);
    unlinkSync(file);
    res.push({ signal: sig, wire: w, mutation: how, before: before.toString(), after: after.toString(),
      rejected: !ok && !proofVerifies, r1csCheck: ok ? "pass" : "fail", proofVerifies,
      failedAt: (msgs.find((m) => /constraint/.test(m)) || "").replace(/^.*constraint /, "constraint ") });
  }
  return res;
}
const witnessMutations = await mutate(honestBuf, MUTATIONS);

// The honest witness above has revIsOld0 = 0 (the SMT exclusion proof ends at a leaf holding another key).
// Repeat the check for an exclusion proof that ends at an empty slot (revIsOld0 = 1): a non-revoked
// class-3 manifest with seq >= vMin whose SMT lookup has isOld0 = 1. Its honest witness must satisfy the
// R1CS and give a verifying proof; flipping revIsOld0 or altering a non-zero SMT sibling must not.
// With revIsOld0 = 1, circomlib's SMTVerifier multiplies the old-leaf hash H(oldKey, oldValue) by
// st_iold = 0, so revOldKey and revOldValue are free in that case. This is checked with a witness
// regenerated (not mutated) with other revOldKey and revOldValue: it is expected to satisfy the R1CS and
// to prove the same public signals, i.e. these two signals are free but do not affect the statement.
// (A single-wire mutation of revOldKey fails only because derived wires, such as the inverse in
// SMTVerifier's IsEqual(oldKey, key), are then stale.)
let isOld0One = null;
for (let i = GOOD; i >= 0 && !isOld0One; i -= CLASSES) {
  if (i === REVOKED || manifests[i].seq < 50n) continue;
  const ex = await exclusion(manifests[i].leaf);
  if (ex.found || ex.revIsOld0 !== 1n) continue;
  const inp = str(await inputFor(TARGET_DEV, i, 50n));
  const file = `${buildDir}/${name}_isold0.wtns`;
  await snarkjs.wtns.calculate(inp, wasm, file);
  const check = await snarkjs.wtns.check(r1csFile, file, quiet([]));
  const { proof: p1, publicSignals: ps1 } = await snarkjs.groth16.prove(zkey, file);
  const verifies = await snarkjs.groth16.verify(vkey, ps1, p1);
  const buf = readFileSync(file);
  unlinkSync(file);
  const sibIdx = inp.revSiblings.findIndex((v) => v !== "0");
  isOld0One = {
    manifest: i, seq: manifests[i].seq.toString(), vMin: "50", revIsOld0: inp.revIsOld0,
    smtDepthUsed: (await smt.find(manifests[i].leaf)).siblings.length,
    honestWitnessCheck: check, honestProofVerifies: verifies,
    mutations: await mutate(buf, [
      ["main.revIsOld0", "1 - v", flipBit],
      [`main.revSiblings[${sibIdx}]`, "v XOR 1", xor1],
    ]),
  };
  const free = { ...inp, revOldKey: "12345", revOldValue: "67890" };
  const ffile = `${buildDir}/${name}_isold0_free.wtns`;
  await snarkjs.wtns.calculate(free, wasm, ffile);
  const fcheck = await snarkjs.wtns.check(r1csFile, ffile, quiet([]));
  const { proof: p2, publicSignals: ps2 } = await snarkjs.groth16.prove(zkey, ffile);
  unlinkSync(ffile);
  isOld0One.freeOldKeyValue = { revOldKey: free.revOldKey, revOldValue: free.revOldValue,
    r1csCheck: fcheck ? "pass" : "fail", proofVerifies: await snarkjs.groth16.verify(vkey, ps2, p2),
    samePublicSignals: JSON.stringify(ps2) === JSON.stringify(ps1) };
}
if (!isOld0One) throw new Error("no non-revoked class-3 manifest with an isOld0 = 1 exclusion proof");

const out = {
  name, logDepth, devDepth, smtLevels, manifests: M, devices: D, revoked: R,
  smtDepthUsed: (await smt.find(manifests[GOOD].leaf)).siblings.length,
  zkeyBytes: statSync(zkey).size, wasmBytes: statSync(wasm).size,
  vkeyBytes: Buffer.byteLength(JSON.stringify(vkey)),
  publicSignals: publicSignals.length,
  reps, witnessMs: median(witnessMs), proveMs: median(proveMs), verifyMs: median(verifyMs),
  proveMsMin: Math.min(...proveMs), proveMsMax: Math.max(...proveMs),
  verifyMsMin: Math.min(...verifyMs), verifyMsMax: Math.max(...verifyMs),
  negatives, honestWitnessCheck, witnessMutations, isOld0One,
};
writeFileSync(outPath, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
process.exit(0);
