"""B3 cost: gas per firmware release on Ethereum (local Anvil devnet) vs anchoring log roots.

    python -m experiments.eth_gas

Starts anvil, deploys eth/src/{FirmwareRegistry,RootAnchor}.sol with forge, sends real
transactions with cast and reads gasUsed from the receipts. Writes results/eth_gas.csv.
Gas only: we do not convert to currency (prices vary by orders of magnitude over time).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import socket
import statistics
import subprocess
import time
from pathlib import Path

from lbi.pq.schemes import get_scheme

ROOT = Path(__file__).resolve().parents[1]
ETH = ROOT / "eth"
BIN = Path(os.environ.get("FOUNDRY_BIN", Path.home() / ".foundry" / "bin"))
PORT = 8547
RPC = f"http://127.0.0.1:{PORT}"
# Anvil's first well-known development account (public test key; local devnet only)
KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
SIG_SCHEMES = ["ed25519", "falcon-512", "lms-m24_h10-w8", "ml-dsa-44", "ml-dsa-65", "ml-dsa-87",
               "slh-dsa-sha2-128s"]
REPS = 10


def tool(name: str) -> str:
    exe = BIN / (name + (".exe" if os.name == "nt" else ""))
    return str(exe) if exe.exists() else name


def run(*args: str, cwd: Path = ETH) -> str:
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise RuntimeError(f"{args[0]} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def wait_port(port: int, timeout: float = 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise TimeoutError("anvil did not start")


def deploy(contract: str) -> tuple[str, int]:
    out = json.loads(run(tool("forge"), "create", "--broadcast", "--rpc-url", RPC, "--private-key", KEY,
                         f"src/{contract}.sol:{contract}", "--json"))
    receipt = json.loads(run(tool("cast"), "receipt", "--rpc-url", RPC, "--json", out["transactionHash"]))
    return out["deployedTo"], int(receipt["gasUsed"], 16)


def send(addr: str, sig: str, *args: str) -> int:
    out = json.loads(run(tool("cast"), "send", "--rpc-url", RPC, "--private-key", KEY, "--json", addr, sig, *args))
    if int(out["status"], 16) != 1:
        raise RuntimeError(f"transaction reverted: {sig} {args}")
    return int(out["gasUsed"], 16)


def b32(i: int, tag: str) -> str:
    import hashlib
    return "0x" + hashlib.sha256(f"{tag}-{i}".encode()).hexdigest()


def main() -> None:
    subprocess.run([tool("forge"), "build"], cwd=ETH, capture_output=True, check=True)
    anvil = subprocess.Popen([tool("anvil"), "--port", str(PORT), "--silent"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows: list[dict] = []
    try:
        wait_port(PORT)
        node = json.loads(run(tool("cast"), "rpc", "--rpc-url", RPC, "anvil_nodeInfo"))
        fork = node.get("hardFork", node.get("hard_fork", "unknown"))
        ver = run(tool("anvil"), "--version").splitlines()[0]
        reg, g = deploy("FirmwareRegistry")
        rows.append({"operation": "deploy FirmwareRegistry", "sig_scheme": "", "sig_bytes": 0, "gas": g})
        anc, g = deploy("RootAnchor")
        rows.append({"operation": "deploy RootAnchor", "sig_scheme": "", "sig_bytes": 0, "gas": g})
        cls = b32(0, "class")
        first = send(reg, "register(bytes32,uint64,bytes32)", cls, "1", b32(1, "m"))
        rows.append({"operation": "register (first release of a class)", "sig_scheme": "", "sig_bytes": 0,
                     "gas": first})
        seq = 1
        gs = []
        for i in range(REPS):
            seq += 1
            gs.append(send(reg, "register(bytes32,uint64,bytes32)", cls, str(seq), b32(seq, "m")))
        rows.append({"operation": "register (hash only)", "sig_scheme": "", "sig_bytes": 0,
                     "gas": statistics.median(gs)})
        for name in SIG_SCHEMES:
            n = get_scheme(name).sig_size
            gs = []
            for i in range(3):
                seq += 1
                # gas depends on length and zero bytes; seeded pseudo-random bytes stand in for real
                # signatures (reproducible across runs)
                sig = "0x" + hashlib.shake_256(b"lbi-eth-gas-sig/%d/%d" % (seq, n)).hexdigest(n)
                gs.append(send(reg, "registerWithSignature(bytes32,uint64,bytes32,bytes)", cls, str(seq),
                               b32(seq, "m"), sig))
            rows.append({"operation": "register + publish vendor signature", "sig_scheme": name, "sig_bytes": n,
                         "gas": statistics.median(gs)})
        rows.append({"operation": "revoke", "sig_scheme": "", "sig_bytes": 0,
                     "gas": send(reg, "revoke(bytes32)", b32(2, "m"))})
        rows.append({"operation": "anchor (first checkpoint)", "sig_scheme": "", "sig_bytes": 0,
                     "gas": send(anc, "anchor(uint64,uint64,bytes32)", "1", "64", b32(0, "root"))})
        gs = [send(anc, "anchor(uint64,uint64,bytes32)", str(e), str(64 * e), b32(e, "root"))
              for e in range(2, 2 + REPS)]
        rows.append({"operation": "anchor (subsequent checkpoint)", "sig_scheme": "", "sig_bytes": 0,
                     "gas": statistics.median(gs)})
    finally:
        anvil.terminate()
        anvil.wait(timeout=10)
    for r in rows:
        r["anvil"] = ver
        r["hardfork"] = fork
        print(f"{r['operation']:40s} {r['sig_scheme']:20s} {r['sig_bytes']:>6} B  {r['gas']:>9,.0f} gas")
    path = ROOT / "results" / "eth_gas.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote results/eth_gas.csv", f"({ver}, hardfork {fork})")


if __name__ == "__main__":
    main()
