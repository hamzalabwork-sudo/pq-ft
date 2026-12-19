<p align="center">
  <img src="docs/project-icon.svg" alt="PQ-FT · Post-Quantum Firmware Transparency for IoT Fleets" width="120">
</p>

<p align="center">
  <a href="docs/RESEARCH.md"><img src="https://img.shields.io/badge/Research-Guide-2463C5.svg" alt="Research Guide"></a>
  <a href="src/lbi/"><img src="https://img.shields.io/badge/Source-Code-0B806F.svg" alt="Source Code"></a>
  <a href="paper/"><img src="https://img.shields.io/badge/Paper-Sources-7247B5.svg" alt="Paper Sources"></a>
  <a href="results/"><img src="https://img.shields.io/badge/Study-Results-AC521E.svg" alt="Study Results"></a>
</p>

# PQ-FT · Post-Quantum Firmware Transparency for IoT Fleets

> H. Ibrahim · J.-M. Lee · D.-S. Kim
>
> **PQ-FT** lets an IoT device check the history and revocation status of a firmware update without following a blockchain. The operator publishes checkpoints, and independent witnesses check and cosign them.
>
> - 📜 **History** uses an append-only RFC 9162 Merkle log.
> - ✍️ **Agreement** requires signatures from a threshold of witnesses.
> - 🔄 **Migration** moves fleets to post-quantum trust anchors through a cosigned checkpoint.

> [!WARNING]
> **Research prototype only.** The Python LMS and elliptic-curve implementations are unaudited and lack constant-time execution. The Falcon-512 and SLH-DSA stand-ins model sizes only and provide no security.

## 📦 What's included

- [x] [Transparency log and device verification library](src/lbi/) and [tests](tests/)
- [x] [Formal model and prover output](formal/) and [proof circuits](zk/)
- [x] [Experiment code](experiments/), [raw results](results/) and [paper sources](paper/)

[Full research guide](docs/RESEARCH.md)

## 🚀 Quick start

<details>
<summary>Clone the repository</summary>

```bash
git clone https://github.com/hamzalabwork-sudo/pq-ft.git
cd pq-ft
```

</details>

Open the [paper and supplement](paper/) and use **Table S33** to trace each result to its experiment. The [CSV and JSON files](results/) are available directly in the repository.

To regenerate the paper's numbers from those files, start at the repository root with Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,experiments,eth]"
cd paper
python results_macros.py
python supplement_tables.py
```

## 📊 Reading the experiments

| Question | Where to look |
|---|---|
| How often can devices refresh their view of the log? | Table IX and supplementary Tables S20–S21 |
| What does an update check cost a device? | Table X |
| How does a fleet migrate over LoRaWAN? | `experiments.fleet_migration` |
| When do gateways agree? | `experiments.gateway_agreement` |

The device-cost estimates use published Cortex-M4 benchmarks. The study did not measure these costs on physical devices. The [Solidity contracts](eth/) provide a comparison with on-chain anchoring.

## 📝 Research paper

H. Ibrahim, J.-M. Lee and D.-S. Kim. *Post-Quantum Firmware Transparency for IoT Fleets Without a Blockchain* (PQ-FT).

## 📬 Contact

For questions about the study or its implementation, [open an issue](https://github.com/hamzalabwork-sudo/pq-ft/issues).
