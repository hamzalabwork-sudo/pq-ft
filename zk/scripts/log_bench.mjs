// Patch-compliance proofs against Poseidon roots recomputed from a running PQ-FT log.
//
//   node scripts/log_bench.mjs <build_dir> <name> <bundle.json> <reps> <out.json>
//
// The bundle is written by experiments/zk_log_compliance.py: the log's manifests (log order), the
// revoked manifests and the enrolled devices, the roots that the Python auditor recomputed and the
// witnesses cosigned, the device reports (EdDSA-Poseidon signatures made in Python), and the
// gateway's circuit inputs (honest, negative and isOld0 = 1). This script
//   1. recomputes the three roots independently with circomlibjs and checks them against Python's,
//   2. checks the device reports with circomlibjs' verifyPoseidon,
//   3. proves the honest input REPS times (first run discarded; medians as in bench.mjs),
//   4. runs the negative inputs (each must fail at witness generation or verification) and two
//      public-input binding checks (changed log root, changed epoch),
//   5. runs witness-mutation tests on the honest witness and on an isOld0 = 1 witness.
import * as snarkjs from "snarkjs";
import { readFileSync, writeFileSync, statSync, unlinkSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { rootsFromBundle, checkReports, wireMap, mutate, quiet, flipBit, xor1, plus1, minus1 } from "./lib.mjs";

const [buildDir, name, bundlePath, repsS, outPath] = process.argv.slice(2);
const reps = +repsS;
const b = JSON.parse(readFileSync(bundlePath, "utf8"));

const js = await rootsFromBundle(b);
const rootsAgree = js.logRoot === b.roots.logRoot && js.revRoot === b.roots.revRoot && js.devRoot === b.roots.devRoot
  && js.policyRoot === b.roots.policyRoot;   // both undefined without a per-class policy
if (!rootsAgree) throw new Error(`roots differ: js ${JSON.stringify(js)} python ${JSON.stringify(b.roots)}`);
const reportsValid = await checkReports(b.reports);

const wasm = `${buildDir}/${name}_js/${name}.wasm`;
const zkey = `${buildDir}/${name}.zkey`;
const vkey = JSON.parse(readFileSync(`${buildDir}/${name}_vkey.json`, "utf8"));
const median = (xs) => { const s = [...xs].sort((a, c) => a - c); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };

const good = b.honest;
writeFileSync(`${buildDir}/${name}_input.json`, JSON.stringify(good));
const witnessMs = [], proveMs = [], verifyMs = [];
let proof, publicSignals;
for (let r = 0; r < reps + 1; r++) {
  const wtns = { type: "mem" };
  const t0 = performance.now();
  await snarkjs.wtns.calculate(good, wasm, wtns);
  const t1 = performance.now();
  ({ proof, publicSignals } = await snarkjs.groth16.prove(zkey, wtns));
  const t2 = performance.now();
  const ok = await snarkjs.groth16.verify(vkey, publicSignals, proof);
  const t3 = performance.now();
  if (!ok) throw new Error("honest proof did not verify");
  if (r > 0) { witnessMs.push(t1 - t0); proveMs.push(t2 - t1); verifyMs.push(t3 - t2); }
}
if (publicSignals[1] !== b.roots.logRoot || publicSignals[2] !== b.roots.devRoot || publicSignals[3] !== b.roots.revRoot
    || (b.policy && publicSignals[4] !== b.roots.policyRoot))
  throw new Error("public roots are not the cosigned roots");
verifyMs.length = 0;
for (let r = 0; r < 5 * reps + 1; r++) {
  const t0 = performance.now();
  await snarkjs.groth16.verify(vkey, publicSignals, proof);
  if (r > 0) verifyMs.push(performance.now() - t0);
}
writeFileSync(`${buildDir}/${name}_proof.json`, JSON.stringify(proof));
writeFileSync(`${buildDir}/${name}_public.json`, JSON.stringify(publicSignals));

async function mustFail(label, fn) {
  try { await fn(); return { test: label, rejected: false }; }
  catch (e) { return { test: label, rejected: true, reason: String(e.message || e).split("\n")[0].slice(0, 120) }; }
}
async function proveInput(inp) {
  const w = { type: "mem" };
  await snarkjs.wtns.calculate(inp, wasm, w);
  const { proof: p, publicSignals: ps } = await snarkjs.groth16.prove(zkey, w);
  if (!(await snarkjs.groth16.verify(vkey, ps, p))) throw new Error("verification failed");
}
const negatives = [];
for (const n of b.negatives) {
  const t = await mustFail(n.test, () => proveInput(n.input));
  t.kind = "statement";
  negatives.push(t);
}
const binding = [["wrong log root (public input)", 1, (v) => v ^ 1n],
                 ["replayed proof for another epoch", 5, (v) => v + 1n]];
if (b.policy) binding.splice(1, 0, ["other policy root (public input)", 4, (v) => v ^ 1n]);
for (const [label, idx, f] of binding) {
  const t = await mustFail(label, async () => {
    const ps = [...publicSignals]; ps[idx] = f(BigInt(ps[idx])).toString();
    if (!(await snarkjs.groth16.verify(vkey, ps, proof))) throw new Error("verification failed");
  });
  t.kind = "public-input binding";
  negatives.push(t);
}

const r1csFile = `${buildDir}/${name}.r1cs`;
const wire = wireMap(`${buildDir}/${name}.sym`);
const MUT = {
  "main.logPathBits[0]": ["1 - v", flipBit], "main.logSiblings[0]": ["v XOR 1", xor1],
  "main.devPathBits[0]": ["1 - v", flipBit], "main.revIsOld0": ["1 - v", flipBit],
  "main.revOldKey": ["v XOR 1", xor1], "main.seq": ["v + 1", plus1],
  "main.sigS": ["v XOR 1", xor1], "main.sigR8x": ["v XOR 1", xor1], "main.sigR8y": ["v XOR 1", xor1],
  "main.devPubAx": ["v XOR 1", xor1], "main.devPubAy": ["v XOR 1", xor1],
  "main.vMinC": ["v - 1", minus1], "main.policyPathBits[0]": ["1 - v", flipBit],
  "main.policySiblings[0]": ["v XOR 1", xor1],
};
const asList = (names) => names.map((s) => {
  const m = s.match(/^main\.revSiblings\[\d+\]$/) ? ["v XOR 1", xor1] : MUT[s];
  return [s, m[0], m[1]];
});
const honestWtns = `${buildDir}/${name}_honest.wtns`;
await snarkjs.wtns.calculate(good, wasm, honestWtns);
const honestWitnessCheck = await snarkjs.wtns.check(r1csFile, honestWtns, quiet([]));
const tmpFile = `${buildDir}/${name}_mut.wtns`;
const witnessMutations = await mutate({ baseBuf: readFileSync(honestWtns), list: asList(b.mutations), wire, r1csFile,
  zkey, vkey, tmpFile });

let isOld0One = null;
if (b.isOld0) {
  const file = `${buildDir}/${name}_isold0.wtns`;
  await snarkjs.wtns.calculate(b.isOld0.input, wasm, file);
  const check = await snarkjs.wtns.check(r1csFile, file, quiet([]));
  const { proof: p1, publicSignals: ps1 } = await snarkjs.groth16.prove(zkey, file);
  const verifies = await snarkjs.groth16.verify(vkey, ps1, p1);
  const buf = readFileSync(file);
  unlinkSync(file);
  isOld0One = { ...b.isOld0.meta, honestWitnessCheck: check, honestProofVerifies: verifies,
    mutations: await mutate({ baseBuf: buf, list: asList(b.isOld0.mutations), wire, r1csFile, zkey, vkey, tmpFile }) };
}

const out = {
  name, rootsAgree, jsRoots: js, reportsValid, reps,
  zkeyBytes: statSync(zkey).size, wasmBytes: statSync(wasm).size, vkeyBytes: Buffer.byteLength(JSON.stringify(vkey)),
  publicSignals: publicSignals.length,
  witnessMs: median(witnessMs), proveMs: median(proveMs), verifyMs: median(verifyMs),
  witnessMsMin: Math.min(...witnessMs), witnessMsMax: Math.max(...witnessMs),
  proveMsMin: Math.min(...proveMs), proveMsMax: Math.max(...proveMs),
  verifyMsMin: Math.min(...verifyMs), verifyMsMax: Math.max(...verifyMs),
  negatives, honestWitnessCheck, witnessMutations, isOld0One,
};
writeFileSync(outPath, JSON.stringify(out, null, 2));
console.log(JSON.stringify({ name, rootsAgree, proveMs: out.proveMs, negatives: negatives.map((t) => t.rejected) }));
process.exit(0);
