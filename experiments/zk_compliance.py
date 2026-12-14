"""Patch-compliance proofs (Groth16 over BN254): constraints, key sizes, proving/verification time, gas.

    python -m experiments.zk_compliance [--reps 10] [--no-eth]

For each configuration (log depth, SMT levels) it compiles zk/circuits/compliance.circom with circom,
runs a Groth16 setup on the public Hermez powers-of-tau file (2^16, hash-checked) plus one local
phase-2 contribution (research only, not a production ceremony), and runs zk/scripts/bench.mjs:
REPS proofs with median witness, proving and verification time, and negative tests that must all be
rejected: four false statements, two public-input binding checks, and witness-mutation tests (an honest
witness passes the R1CS check; copies with one private signal altered must fail it), repeated for a
non-revocation proof that ends at an empty SMT slot (revIsOld0 = 1). All circuits are
compiled with circom --O2 (column circom_opt). It also counts the constraints of one Poseidon(2) node hash and one RFC 9162 SHA-256 node
hash (65-byte input) to show the cost of proving over the SHA-256 log directly. With anvil available
it deploys the generated verifier and ComplianceAttestor.sol and reads the gas of an attestation.

Writes results/zk_compliance.csv, results/zk_hash_constraints.csv, results/zk_gas.csv.
Requires node, npm packages in zk/ (npm install), circom 2.x (CIRCOM env var or ~/.circom/bin).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZK = ROOT / "zk"
BUILD = ZK / "build"
PTAU = ZK / "ptau" / "powersOfTau28_hez_final_16.ptau"
PTAU_URL = "https://circom.info/powersOfTau28_hez_final_16.ptau"
# blake2b-512 of the file, as listed in the snarkjs README
PTAU_B2 = ("6a6277a2f74e1073601b4f9fed6e1e55226917efb0f0db8a07d98ab01df1ccf4"
           "3eb0e8c3159432acd4960e2f29fe84a4198501fa54c8dad9e43297453efec125")
CIRCOM = os.environ.get("CIRCOM", str(Path.home() / ".circom" / "bin" / ("circom.exe" if os.name == "nt" else "circom")))
NPX = shutil.which("npx") or "npx"
DEV_DEPTH = 20
SEQ_BITS = 32
CONFIGS = [(16, 32), (20, 32), (24, 32), (32, 32), (20, 64)]   # (log depth, SMT levels)
DEFAULT = (20, 32)
# circom optimisation level for every circuit compiled here (compliance circuits and the hash
# micro-circuits), so that all constraint counts are on the same basis. circom's default is --O1
# (signal-to-signal and signal-to-constant simplification only); --O2 also eliminates linear constraints.
CIRCOM_OPT = "--O2"


def sh(*args: str, cwd: Path = ZK, timeout: int = 1800) -> str:
    r = subprocess.run(list(args), cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{' '.join(args[:3])} failed:\n{r.stderr[-2000:] or r.stdout[-2000:]}")
    return r.stdout


def ensure_ptau() -> None:
    if not PTAU.exists():
        PTAU.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", PTAU_URL)
        urllib.request.urlretrieve(PTAU_URL, PTAU)
    h = hashlib.blake2b()
    with open(PTAU, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != PTAU_B2:
        raise RuntimeError("powers-of-tau file hash mismatch")


def constraints(r1cs: Path) -> int:
    out = sh(NPX, "snarkjs", "r1cs", "info", str(r1cs))
    return int(re.search(r"# of Constraints: (\d+)", out).group(1))


def compile_main(name: str, body: str, wasm: bool = True) -> Path:
    main = BUILD / "main" / f"{name}.circom"
    main.parent.mkdir(parents=True, exist_ok=True)
    main.write_text('pragma circom 2.1.0;\n' + body + "\n")
    args = [CIRCOM, str(main), "--r1cs", CIRCOM_OPT, "-o", str(BUILD)]
    if wasm:
        args += ["--wasm", "--sym"]
    sh(*args)
    return BUILD / f"{name}.r1cs"


def setup(name: str) -> float:
    t0 = time.perf_counter()
    r1cs, z0, z = BUILD / f"{name}.r1cs", BUILD / f"{name}_0.zkey", BUILD / f"{name}.zkey"
    sh(NPX, "snarkjs", "groth16", "setup", str(r1cs), str(PTAU), str(z0))
    sh(NPX, "snarkjs", "zkey", "contribute", str(z0), str(z), "--name=pqft local phase-2",
       "-e=pqft research prototype, not a production ceremony")
    sh(NPX, "snarkjs", "zkey", "export", "verificationkey", str(z), str(BUILD / f"{name}_vkey.json"))
    z0.unlink()
    return time.perf_counter() - t0


def hash_constraints() -> list[dict]:
    inc = '../../node_modules/circomlib/circuits'
    pos = compile_main("h_poseidon2", f'include "{inc}/poseidon.circom";\ncomponent main = Poseidon(2);', wasm=False)
    # RFC 9162 interior node: SHA-256(0x01 || left || right), 65 bytes = 520 bits
    sha = compile_main("h_sha256_node", f'include "{inc}/sha256/sha256.circom";\ncomponent main = Sha256(520);',
                       wasm=False)
    return [{"hash": "Poseidon(2)", "input_bytes": 64, "constraints": constraints(pos), "circom_opt": CIRCOM_OPT},
            {"hash": "SHA-256 RFC 9162 node", "input_bytes": 65, "constraints": constraints(sha),
             "circom_opt": CIRCOM_OPT}]


def eth_gas(name: str) -> list[dict]:
    from experiments import eth_gas as eg
    gen = eg.ETH / "src" / "generated"
    gen.mkdir(exist_ok=True)
    sol = gen / "ComplianceVerifier.sol"
    sh(NPX, "snarkjs", "zkey", "export", "solidityverifier", str(BUILD / f"{name}.zkey"), str(sol))
    sh(eg.tool("forge"), "build", cwd=eg.ETH)
    anvil = subprocess.Popen([eg.tool("anvil"), "--port", str(eg.PORT), "--silent"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        eg.wait_port(eg.PORT)
        ver_addr, g_ver = _deploy(eg, "src/generated/ComplianceVerifier.sol:Groth16Verifier")
        att_addr, g_att = _deploy(eg, "src/ComplianceAttestor.sol:ComplianceAttestor", ver_addr)
        rows += [{"operation": "deploy Groth16 verifier", "gas": g_ver},
                 {"operation": "deploy ComplianceAttestor", "gas": g_att}]
        a, b, c, pub = json.loads("[" + (BUILD / f"{name}_calldata.txt").read_text() + "]")
        fmt = lambda v: "[" + ",".join(fmt(x) if isinstance(x, list) else x for x in v) + "]"
        rows.append({"operation": "publish epoch roots",
                     "gas": eg.send(att_addr, "publishRoots(uint256,uint256,uint256,uint256)",
                                    str(int(pub[5], 16)), str(int(pub[1], 16)), str(int(pub[2], 16)),
                                    str(int(pub[3], 16)))})
        sig = "(uint256[2],uint256[2][2],uint256[2],uint256[6])"
        est = eg.run(eg.tool("cast"), "estimate", "--rpc-url", eg.RPC, ver_addr, "verifyProof" + sig,
                     fmt(a), fmt(b), fmt(c), fmt(pub))
        rows.append({"operation": "verifyProof (estimate, incl. 21000 base)", "gas": int(est.strip())})
        rows.append({"operation": "attest (verify + nullifier + count)",
                     "gas": eg.send(att_addr, "attest" + sig, fmt(a), fmt(b), fmt(c), fmt(pub))})
        try:   # replay must revert
            eg.send(att_addr, "attest" + sig, fmt(a), fmt(b), fmt(c), fmt(pub))
            rows.append({"operation": "replay rejected", "gas": 0})
        except RuntimeError:
            rows.append({"operation": "replay rejected", "gas": 1})
    finally:
        anvil.terminate()
        anvil.wait(timeout=10)
    return rows


def _deploy(eg, target: str, *ctor: str) -> tuple[str, int]:
    args = [eg.tool("forge"), "create", "--broadcast", "--rpc-url", eg.RPC, "--private-key", eg.KEY, target, "--json"]
    if ctor:
        args += ["--constructor-args", *ctor]
    out = json.loads(eg.run(*args))
    receipt = json.loads(eg.run(eg.tool("cast"), "receipt", "--rpc-url", eg.RPC, "--json", out["transactionHash"]))
    return out["deployedTo"], int(receipt["gasUsed"], 16)


def verify_timing(name: str, runs: int = 3, reps: int = 200) -> list[dict]:
    """Groth16 verification alone, in fresh node processes (its time is independent of circuit size)."""
    rows = []
    for i in range(runs):
        r = json.loads(sh("node", "scripts/verify_bench.mjs", str(BUILD), name, str(reps)).strip())
        rows.append({"config": name, "run": i, **{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}})
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-eth", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="re-time verification of an existing build")
    a = ap.parse_args()
    if a.verify_only:
        vt = verify_timing(f"compliance_l{DEFAULT[0]}_s{DEFAULT[1]}")
        for r in vt:
            print(r)
        write(ROOT / "results" / "zk_verify.csv", vt)
        return
    ensure_ptau()
    BUILD.mkdir(exist_ok=True)
    cpu = subprocess.run(["node", "-p", "require('os').cpus()[0].model + ' x' + require('os').cpus().length"],
                         capture_output=True, text=True).stdout.strip()
    node_v = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    rows = []
    for log_depth, smt_levels in CONFIGS:
        name = f"compliance_l{log_depth}_s{smt_levels}"
        r1cs = compile_main(name, f'include "../../circuits/compliance.circom";\n'
                                  f'component main {{public [logRoot, devRoot, revRoot, vMin, epoch]}} = '
                                  f'Compliance({log_depth}, {DEV_DEPTH}, {smt_levels}, {SEQ_BITS});')
        n = constraints(r1cs)
        setup_s = setup(name)
        out = BUILD / f"{name}_bench.json"
        print(sh("node", "scripts/bench.mjs", str(BUILD), name, str(log_depth), str(DEV_DEPTH), str(smt_levels),
                 str(a.reps), str(out)).splitlines()[0])
        b = json.loads(out.read_text())
        neg = b["negatives"]
        bind = [t for t in neg if t["kind"] == "public-input binding"]
        assert all(t["rejected"] for t in neg), neg
        assert b["honestWitnessCheck"], "honest witness failed the R1CS check"
        assert all(t["rejected"] for t in b["witnessMutations"]), b["witnessMutations"]
        o = b["isOld0One"]       # SMT exclusion ending at an empty slot (revIsOld0 = 1)
        assert o["honestWitnessCheck"] and o["honestProofVerifies"], o
        assert all(t["rejected"] for t in o["mutations"]), o["mutations"]
        rows.append({"log_depth": log_depth, "dev_depth": DEV_DEPTH, "smt_levels": smt_levels,
                     "circom_opt": CIRCOM_OPT, "constraints": n,
                     "setup_s": round(setup_s, 1), "zkey_bytes": b["zkeyBytes"], "wasm_bytes": b["wasmBytes"],
                     "vkey_json_bytes": b["vkeyBytes"],
                     # Groth16 proof: A, C in G1 and B in G2 over BN254; uncompressed affine = 8 x 32 B
                     "proof_bytes": 256, "proof_bytes_compressed": 128, "public_signals": b["publicSignals"],
                     "witness_ms": round(b["witnessMs"], 1), "prove_ms": round(b["proveMs"], 1),
                     "prove_ms_min": round(b["proveMsMin"], 1), "prove_ms_max": round(b["proveMsMax"], 1),
                     "verify_ms": round(b["verifyMs"], 2), "verify_ms_min": round(b["verifyMsMin"], 2),
                     "verify_ms_max": round(b["verifyMsMax"], 2), "reps": b["reps"],
                     # 4 false statements + 2 public-input binding checks; the latter also reported alone
                     "negatives_rejected": f"{sum(t['rejected'] for t in neg)}/{len(neg)}",
                     "binding_rejected": f"{sum(t['rejected'] for t in bind)}/{len(bind)}",
                     "honest_wtns_check": "pass" if b["honestWitnessCheck"] else "FAIL",
                     "mutations_rejected": f"{sum(t['rejected'] for t in b['witnessMutations'])}/"
                                           f"{len(b['witnessMutations'])}",
                     "mutated_signals": ";".join(t["signal"] for t in b["witnessMutations"]),
                     "isold0_honest": "pass" if o["honestWitnessCheck"] and o["honestProofVerifies"] else "FAIL",
                     "isold0_mutations_rejected": f"{sum(t['rejected'] for t in o['mutations'])}/{len(o['mutations'])}",
                     "smt_depth_used": b["smtDepthUsed"], "host": cpu, "node": node_v, "snarkjs": "0.8.0"})
        print({k: rows[-1][k] for k in ("log_depth", "smt_levels", "constraints", "prove_ms", "verify_ms")})
    write(ROOT / "results" / "zk_compliance.csv", rows)
    vt = verify_timing(f"compliance_l{DEFAULT[0]}_s{DEFAULT[1]}")
    for r in vt:
        print(r)
    write(ROOT / "results" / "zk_verify.csv", vt)
    hc = hash_constraints()
    for r in hc:
        print(r)
    write(ROOT / "results" / "zk_hash_constraints.csv", hc)
    if not a.no_eth:
        gas = eth_gas(f"compliance_l{DEFAULT[0]}_s{DEFAULT[1]}")
        for r in gas:
            print(r)
        write(ROOT / "results" / "zk_gas.csv", gas)


if __name__ == "__main__":
    main()
