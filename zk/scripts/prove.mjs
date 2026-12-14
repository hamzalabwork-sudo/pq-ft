// Groth16 proof of one input: node scripts/prove.mjs <wasm> <zkey> <input.json> <out.json>
// Writes {"proof": ..., "public": [...]}; exits non-zero if witness generation fails.
import * as snarkjs from "snarkjs";
import { readFileSync, writeFileSync } from "node:fs";
const [wasm, zkey, inPath, outPath] = process.argv.slice(2);
const { proof, publicSignals } = await snarkjs.groth16.fullProve(JSON.parse(readFileSync(inPath, "utf8")), wasm, zkey);
writeFileSync(outPath, JSON.stringify({ proof, public: publicSignals }));
process.exit(0);
