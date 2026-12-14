# PQ-FT: Post-Quantum Firmware Transparency for IoT Fleets Without a Blockchain

Research prototype, experiments and paper sources for the paper of the same title (H. Ibrahim, J.-M. Lee, D.-S. Kim).

PQ-FT gives an IoT fleet integrity, an append-only history and non-equivocation for firmware updates without a ledger. It composes three parts:
- an RFC 9162 Merkle transparency log;
- post-quantum k-of-n witness cosigning;
- witness-checked sparse-Merkle revocation.

The operator signs each checkpoint with the stateful hash-based (LMS) one-time key that the checkpoint's epoch selects. The fleet migrates to post-quantum trust anchors through one PQ-cosigned checkpoint.

**This is research code.** The pure-Python LMS and elliptic-curve code is not constant-time and has not been audited. Falcon-512 and SLH-DSA are size-accurate stand-ins that provide no security. Device costs are modelled from published Cortex-M4 benchmarks, not measured on hardware.

## Layout

| Path | Content |
|---|---|
| `src/lbi/` | Library: hashing and signature schemes, RFC 8554 LMS, Merkle and sparse Merkle trees, the transparency log, witnesses and device verifier (`log/`), firmware and migration logic (`app/`), the radio and fleet models (`iot/`), the consensus simulator (`consensus/`), baselines and the ZK compliance code (`zk/`) |
| `tests/` | pytest and Hypothesis tests, including the attack scenarios |
| `experiments/` | One script per experiment; each writes CSVs to `results/` |
| `results/` | The raw results (CSV/JSON) that the paper's tables and numbers are generated from |
| `paper/` | LaTeX sources of the paper and supplement; `results_macros.py` and `supplement_tables.py` generate every result number and supplement table from `results/` |
| `formal/` | Tamarin model of the core security argument, with prover output (see `formal/README.md`) |
| `zk/` | circom circuits and snarkjs scripts (Groth16); `zk/stark/` holds the Plonky2 port (Docker) |
| `eth/` | Solidity contracts for the on-chain baseline and root anchoring (Foundry) |

## Setup

You need Python 3.11 or later (we used 3.14.6).

```sh
python -m venv .venv
.venv/bin/pip install -e ".[dev,experiments,eth]"     # Windows: .venv\Scripts\pip
```

Optional tools:
- **ZK experiments:** Node.js (v26.1.0), circom 2.2.3, and `npm install` in `zk/`, which installs snarkjs 0.8.0 and circomlib.
- **On-chain measurements:** Foundry (Anvil 1.10.1).
- **Docker-based steps:** the Plonky2 prover, liboqs timings, the Tamarin model and circomspect run in Docker.

## Tests

```sh
python -m pytest -q
```

The suite has 287 tests. 286 pass by default. Six of these need circom, Node or Foundry, and they are skipped when those tools are missing. One test, a six-minute regrind of the A8 forgery, is skipped by default and runs only on demand.

## Reproducing the results

Each experiment is a module under `experiments/`, for example:

```sh
python -m experiments.attacks            # attack matrix (Table VI); --regrind for the A8 forgery
python -m experiments.fleet_migration    # LoRaWAN delivery, commitment-first migration, lead time
python -m experiments.freshness_budget   # steady-state freshness budget (Table IX, Tables S20-S21)
python -m experiments.device_energy      # update-check cost (Table X)
python -m experiments.gateway_agreement  # agreement among gateways (RQ4)
```

Run these from the repository root. On a plain checkout without `pip install -e .`, first set `PYTHONPATH=src` (on Windows, `PYTHONPATH="src;."`).

Table S33 in the supplement maps every result in the paper to the script that produces it. All randomised experiments use fixed seeds.

To regenerate the paper's numbers and build the PDFs:

```sh
cd paper
python results_macros.py && python supplement_tables.py
pdflatex main && pdflatex supplement && bibtex main && bibtex supplement
pdflatex main && pdflatex supplement && pdflatex main && pdflatex supplement
```
