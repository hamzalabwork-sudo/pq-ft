// Export the circomlibjs Poseidon (BN254) round constants and MDS matrices for 1..5 inputs
// (state width t = 2..6) to src/lbi/zk/poseidon_constants.json, for the Python implementation
// (lbi.zk.poseidon). The Python tests check it against circomlibjs when zk/node_modules exists.
//
//   node scripts/export_poseidon_constants.mjs <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
const src = fileURLToPath(new URL("../node_modules/circomlibjs/src/poseidon_constants.json", import.meta.url));
const { C, M } = JSON.parse(readFileSync(src, "utf8"));
const N_ROUNDS_P = [56, 57, 56, 60, 60, 63, 64, 63, 60, 66, 60, 65, 70, 60, 64, 68];
const out = { source: "circomlibjs 0.1.7 src/poseidon_constants.json (Grain LFSR, BN254 scalar field)",
  nRoundsF: 8, nRoundsP: {}, C: {}, M: {} };
for (let t = 2; t <= 6; t++) {
  out.nRoundsP[t] = N_ROUNDS_P[t - 2];
  out.C[t] = C[t - 2];
  out.M[t] = M[t - 2];
}
writeFileSync(process.argv[2], JSON.stringify(out));
