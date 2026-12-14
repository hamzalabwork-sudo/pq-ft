// Time Groth16 verification alone: node scripts/verify_bench.mjs <build_dir> <name> <reps>
import * as snarkjs from "snarkjs";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
const [dir, name, repsS] = process.argv.slice(2);
const vkey = JSON.parse(readFileSync(`${dir}/${name}_vkey.json`, "utf8"));
const proof = JSON.parse(readFileSync(`${dir}/${name}_proof.json`, "utf8"));
const pub = JSON.parse(readFileSync(`${dir}/${name}_public.json`, "utf8"));
const xs = [];
for (let i = 0; i < +repsS + 5; i++) {
  const t0 = performance.now();
  if (!(await snarkjs.groth16.verify(vkey, pub, proof))) throw new Error("verify failed");
  if (i >= 5) xs.push(performance.now() - t0);
}
xs.sort((a, b) => a - b);
const q = (p) => xs[Math.min(xs.length - 1, Math.floor(p * xs.length))];
console.log(JSON.stringify({ n: xs.length, min: q(0), p25: q(0.25), median: q(0.5), p75: q(0.75), max: q(1) }));
process.exit(0);
