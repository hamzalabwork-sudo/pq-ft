// Groth16 verification for lbi.zk.compliance.groth16_verify:
//   echo '{"public": [...], "proof": {...}}' | node scripts/verify_proof.mjs <vkey.json>   -> true | false
import * as snarkjs from "snarkjs";
import { readFileSync } from "node:fs";
const vkey = JSON.parse(readFileSync(process.argv[2], "utf8"));
const { public: pub, proof } = JSON.parse(readFileSync(0, "utf8"));
console.log(String(await snarkjs.groth16.verify(vkey, pub, proof)));
process.exit(0);
