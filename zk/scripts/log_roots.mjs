// Recompute the Poseidon roots of a bundle with circomlibjs and check its device reports:
//   node scripts/log_roots.mjs <bundle.json>   -> {"logRoot", "revRoot", "devRoot", "reports": [true|false]}
import { readFileSync } from "node:fs";
import { rootsFromBundle, checkReports } from "./lib.mjs";
const b = JSON.parse(readFileSync(process.argv[2], "utf8"));
const r = await rootsFromBundle(b);
r.reports = await checkReports(b.reports || []);
console.log(JSON.stringify(r));
process.exit(0);
