# Tamarin model of the core security argument

This folder holds a symbolic (Dolev-Yao) model, in the Tamarin prover, of the
core argument of Section III of the paper: checkpoints and the witness rules
(III-C, Algorithm 1), log-indexed LMS signing (III-D), device adoption
(III-F, Algorithm 3), and Theorem 1, Lemma 1 and Lemma 2 of III-J, whose
pen-and-paper proofs are in supplement S1.

| File | Content |
|---|---|
| `pqft.spthy` | the model and all lemmas (preprocessor flags `F3`, `APPEND`) |
| `Dockerfile` | pinned Tamarin + Maude image |
| `run.sh` | downloads and checks the binaries, builds the image, runs the three configurations |
| `output/` | prover logs (`*.log`), proof files (`*.proofs.spthy`), `summary.txt` |

## Versions

| Component | Version | Pin |
|---|---|---|
| Tamarin prover | 1.12.0 (official release binary `tamarin-prover-1.12.0-linux64-ubuntu.tar.gz`, git 82780bb) | SHA-256 `201be06f469e47cff554df6ca93db8366fc2c69d70c61fcbd1370a1074b469c6` |
| Maude | 3.5.1 (official release binary `Maude-3.5.1-linux-x86_64.zip`) | SHA-256 `72ed1ca87e3b3d0dfc6ee1436baf154bf04c45ff97d521bec040c5e8dfc8f92c` |
| Base image | `ubuntu:24.04` | `sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391` |
| Docker | Docker Desktop, engine 29.9.2, WSL2 kernel 6.6.114.1 | |
| Host | Intel Core i5-12400F, 12 logical CPUs and 16 GB visible to Docker, Windows 11 | |

No official Tamarin image is published on Docker Hub, so the image is built
from the official GitHub release binaries. Both archive digests are the ones
GitHub publishes for the release assets, and are checked twice (by `run.sh`
and in the `Dockerfile`). Tamarin 1.12 supports Maude up to 3.5.1; the Ubuntu
24.04 package (Maude 3.2) is rejected by Tamarin as unsupported, so it is not
used.

## Running

```
./formal/run.sh                 # from Git Bash, Linux or macOS
TIMEOUT=7200 ./formal/run.sh    # per-configuration timeout in seconds (default 3600)
```

Each configuration runs `tamarin-prover --prove ...` inside the container
under `timeout --signal=KILL $TIMEOUT`.

## What is modelled

* **Setup.** Five witnesses `~w1..~w5` with signing keys, one operator LMS key,
  and devices provisioned with all five witness public keys.
* **Operator.** `Op_Sign` signs a checkpoint `C = <'log', s, r, e>` (origin,
  size, root, epoch) as `lms(<'checkpoint', C>, q, x)` with the one-time-key
  index `q = e` (the paper's `q = e - e0` with `e0 = 0`). The rule keeps no
  signer state, so the operator can sign any number of different checkpoints
  at the same index, which models lost signer state (backup restore, cloning,
  crash). `Op_Reuse` fires once an index `q` has signed two different
  messages and gives the adversary a forging oracle for index `q` only
  (`Op_Forge_At_Reused_Index`, any message at that index). `Op_Corrupt`
  reveals the whole operator key (fully malicious operator).
* **Witnesses** (Algorithm 1). Persistent state: `WSt(w, e_w)` holds the last
  cosigned epoch and `!WSeen(w, e, C)` the set of epochs seen with the
  checkpoint cosigned for each. `Witness_Cosign` checks W1 (the operator
  signature verifies), W2 (its index equals the epoch) and W3/W4 (a new
  cosignature only for `e > e_w`; restriction `less`). A repeated request for
  the same checkpoint at `e = e_w` is answered with the cached cosignature,
  which the adversary already holds. `Witness_Evidence` refuses a second,
  different, operator-signed checkpoint for a seen epoch and records it as
  evidence (W4). Cosignatures are `sign(<'cosignature', C>, k)`.
  `Corrupt_Witness` reveals a witness key at any time (static or dynamic
  corruption; this also covers a rolled-back witness). At most `f = 2`
  distinct witnesses are corrupted (restriction `at_most_two_corrupted`).
* **Devices** (Algorithm 3). A device accepts `C` if the operator signature
  verifies with index equal to the epoch and 4 cosignatures from 4 distinct
  trusted witnesses verify. "At least k = 4 of the 5" is written as one rule
  per 4-subset (`Device_Accept_Q1..Q5`); since the device stops after the
  k-th valid cosignature, this is equivalent.
* **W5 (only with `-D=APPEND`).** The root position of a checkpoint carries
  an abstract history, built from `'h0'` by `app(h, batch)`. A witness
  cosigns a new checkpoint only if its history is `app(h_w, x)` for its last
  cosigned history `h_w`, i.e. a consistency proof is sound (assumption A1)
  and verifies exactly for extensions. Without the flag, W5 is omitted and
  only the same-epoch part of Theorem 1 is claimed.
* **Instance.** `n = 5`, `k = 4`, `f = 2`, the paper's default, satisfying
  `f < 2k - n = 3`. With `-D=F3` the bound is `f = 3`, which violates the
  hypothesis of Theorem 1 (negative sanity check).
* **Epochs** are Tamarin natural numbers (`builtins: natural-numbers`), with
  no bound on their number, on the number of checkpoints, signatures,
  acceptances or devices. Witness monotonicity is proved by induction over
  traces (`witness_epochs_increase`, `witness_history_grows`). Tamarin's
  naturals start at 1 and `%1` is the witnesses' initial "nothing cosigned"
  epoch, so cosigned epochs start at 2; this renaming is immaterial.

## What is abstracted or not modelled

* **Signatures are perfect.** Symbolic signatures: unforgeable without the
  key, no EUF-CMA reduction, no quantum adversary. An LMS one-time key is
  modelled as safe until it signs two different messages, and as fully
  forgeable at that index (only) afterwards; LM-OTS internals and the
  authentication path are not modelled (the confinement argument of S1 that
  a reuse at `q` gives no signature at `q' != q` is an assumption of the
  model, not a result).
* **Hashes and Merkle trees are abstract.** Roots, sizes and histories are
  uninterpreted terms; inclusion, consistency and sparse-Merkle proofs are
  not modelled. In the `APPEND` variant consistency is the abstract
  extension relation above, so soundness of consistency proofs (A1) is
  assumed; the size check `s > s_w` of W5 is not modelled.
* **No time or freshness.** Cosignature times `t`, the view time `tau_d`,
  `Delta_max` and Lemma 3 (freshness, P6) are not modelled.
* **Not modelled:** the revocation root and W6 (P5), manifests and
  installation (P1, P4), device state (the trusted checkpoint, the rollback
  check and the consistency proof from it), operator key rotation (`e0` is
  fixed to 0), several origins, stateful witness keys, the C3 migration and
  Theorem 2, policy changes, replication.
* **Fixed `n`, `k`, `f`.** The result is for `n = 5, k = 4, f = 2` only; the
  general bound `f < 2k - n` is not mechanised.
* **Lemma 1 is near-syntactic in the model**, as on paper: acceptance pattern-
  matches the index against the epoch field, so two accepted signatures with
  one index are on checkpoints with one epoch. The more informative part is
  `reuse_attributable` / `evidence_attributable`: such a pair implies that
  the operator key signed two different messages at that index (or was fully
  compromised).
* **Pattern-matching verification.** Signature checks are written as pattern
  matches against the public keys (the standard Tamarin idiom). Tamarin's
  optional message-derivation check therefore warns that the secret-key
  variables in `Witness_Cosign`, `Witness_Evidence` and `Device_Accept_*`
  are "not derivable from the premises"; this is expected for the idiom and
  does not affect soundness (only signatures under the matching key are
  accepted, which is what `verify(sig, m, pk(x)) = true` expresses).
* **Proof guidance.** Two tactics (`witness_state`, `opsig`) only reorder
  proof goals; they cannot make a false lemma verify. Two exists-trace lemmas
  (`exec_two_epochs`, `equivocation_attack_epoch2`) fix concrete epochs (2
  and 3) so that the backward trace search terminates; they are
  executability and attack-finding checks, and the security lemmas keep
  symbolic epochs.

## Lemmas and results

Results of `./run.sh` on the final model (`pqft.spthy`, SHA-256
`f74af31d8f68e8f52b5bc8b29e3cf21b16944fbbc4ca461d681b0e6ca439acbd`),
2026-12-10, copied from `output/summary.txt`. Tamarin proves the lemmas of
one invocation in parallel, so times are wall-clock times per configuration;
none came near the 3600 s timeout, and **no lemma timed out**. "verified"
and "falsified" are Tamarin's own verdicts; a lemma not listed for a
configuration was not run in it ("analysis incomplete" in the logs means
"not attempted").

### Configuration 1: main model, n = 5, k = 4, f = 2 (278 s)

| Lemma | Paper | Kind | Verdict | Steps |
|---|---|---|---|---|
| `exec_honest_accept` | sanity | exists-trace | verified (trace found) | 15 |
| `exec_two_epochs` | sanity (epochs 2, 3) | exists-trace | verified (trace found) | 32 |
| `exec_forgery_accepted_after_reuse` | sanity for Lemma 2 | exists-trace | verified (trace found) | 15 |
| `exec_evidence` | sanity for W4 | exists-trace | verified (trace found) | 8 |
| `witness_epochs_increase` | Claim 1 (epochs), W3+W4 | all-traces, induction | verified | 124 |
| `witness_unique_per_epoch` | W4 | all-traces | verified | 4 |
| `non_equivocation` | Theorem 1, same epoch | all-traces | **verified** | 3637 |
| `equivocation_attack` | Theorem 1 as attack query | exists-trace | **falsified, no trace found** (expected) | 3637 |
| `reuse_implies_equivocation` | Lemma 1 | all-traces | verified | 144 |
| `reuse_attributable` | text after Lemma 1 | all-traces | verified | 673 |
| `evidence_attributable` | W4 evidence, Lemma 1 | all-traces | verified | 39 |
| `confinement_index` | Lemma 2 | all-traces | verified | 66 |
| `confinement_device_epoch` | Lemma 2 (devices) | all-traces | verified | 32 |
| `confinement_witness_closed_epoch` | Lemma 2, second part | all-traces | verified | 2 |

### Configuration 2: `-D=APPEND` (W5), n = 5, k = 4, f = 2 (359 s)

| Lemma | Paper | Verdict | Steps |
|---|---|---|---|
| `exec_honest_accept` | sanity | verified (trace found) | 16 |
| `exec_two_epochs` | sanity | verified (trace found) | 33 |
| `witness_epochs_increase` | Claim 1 | verified | 124 |
| `witness_unique_per_epoch` | W4 | verified | 4 |
| `witness_history_grows` | Claim 1 (prefix chain), W5 | verified (induction) | 489 |
| `non_equivocation` | Theorem 1, same epoch | **verified** | 3637 |
| `append_only_no_fork` | Theorem 1, different epochs (P2/P3) | **verified** | 10263 |

### Configuration 3: `-D=F3`, f = 3 (negative check, 346 s)

| Lemma | Verdict | Steps |
|---|---|---|
| `witness_epochs_increase` | verified | 124 |
| `witness_unique_per_epoch` | verified | 4 |
| `equivocation_attack_epoch2` | **verified: attack trace found** (expected) | 26 |
| `non_equivocation` | **falsified: counterexample found** (expected) | 27 |

The counterexample: a device accepts checkpoint `C1` cosigned honestly by
`w2..w5`; then `w3, w4, w5` are corrupted (dynamically, after cosigning) and
their keys are used to cosign a different `C2` of the same epoch, which
`w1` cosigns honestly; a second device accepts `C2` with `w1, w3, w4, w5`.
Both operator signatures come from the reuse oracle, so the attack does not
even need the operator's full key. With f = 2 the same query has no trace.

### Not mechanised / attempted without result

* The symbolic-epoch query `equivocation_attack` under `-D=F3` did not
  terminate within 900 s in a separate trial (Tamarin's backward search
  unrolls witness-state chains), so the F3 run uses the fixed-epoch query
  and the falsification of `non_equivocation`, which does terminate.
* Device-side append-only history (P2 for one device), freshness (Lemma 3),
  revocation (Proposition 1, W6) and Theorem 2 are not modelled.

### Mapping of the lemmas

* **Theorem 1** (same-epoch non-equivocation) = `non_equivocation`; the
  operator may be fully corrupted (`Op_Corrupt`) and may reuse keys
  arbitrarily, and up to two witnesses may be corrupted at any time. The
  different-epoch part (no forks) = `append_only_no_fork`, under the
  abstract W5 of `-D=APPEND`.
* **Lemma 1** = `reuse_implies_equivocation` (two accepted signatures at one
  index on different checkpoints are on checkpoints of one epoch), plus
  `reuse_attributable` and `evidence_attributable` (such a pair, and any W4
  evidence, implies the operator key signed two different messages at that
  index, unless it was fully compromised).
* **Lemma 2** = `confinement_index` and `confinement_device_epoch` (if the
  operator key is not compromised, every accepted operator signature on a
  checkpoint the operator never signed is at a previously reused index `q`,
  on a checkpoint of epoch `q`), and `confinement_witness_closed_epoch` (an
  honest witness that has cosigned epoch `e` or later never cosigns a forged
  checkpoint of epoch `e`). The lemma is more general than the paper's
  statement: any number of indices may be reused.
* **Supplement Claim 1** = `witness_epochs_increase` (and
  `witness_history_grows` for W5), proved by induction.
