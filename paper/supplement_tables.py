"""Generate the data tables of the supplementary document from results/*.csv.

    python paper/supplement_tables.py   ->  paper/supplement_tables.tex

Every number in the supplement's tables comes from a CSV written by the experiment
scripts; nothing is typed in by hand.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).with_name("supplement_tables.tex")

NAMES = {"ed25519": "Ed25519", "ml-dsa-44": "ML-DSA-44", "ml-dsa-65": "ML-DSA-65", "ml-dsa-87": "ML-DSA-87",
         "falcon-512": r"Falcon-512$^\dagger$", "slh-dsa-sha2-128s": r"SLH-DSA-128s$^\dagger$",
         "lms-m24_h10-w8": r"LMS $w{=}8$", "hybrid-ed25519-ml-dsa-44": "Hybrid Ed25519+ML-DSA-44",
         "n/a (unsigned)": "unsigned"}
DESIGNS = {"pqft": r"\sysname{}", "pqft-cl": r"\sysname{}-cl", "b1": "B1", "b2": "B2", "b2-pq": "B2-PQ", "b3": "B3", "b4": "B4"}
PROTOS = {"raft": "Raft", "pbft": "PBFT", "pbft-mac": "MAC-PBFT", "pbft-mac-collector": "MAC-PBFT (coll.)",
          "hotstuff": "HotStuff", "cosign": "Cosign"}


def rows(name: str) -> list[dict]:
    with open(RES / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tex(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in s)


def num(x: float | str, d: int = 0) -> str:
    if x in ("", None):
        return "--"
    v = float(x)
    if v == float("inf"):
        return r"$\infty$"
    return f"{v:,.{d}f}".replace(",", "{,}")


def sci(x: float | str) -> str:
    m, e = f"{float(x):.1e}".split("e+")
    return f"${m}\\times10^{{{int(e)}}}$"


def table(caption: str, label: str, spec: str, head: list[str], body: list[list[str]], note: str = "",
          long: bool = False, size: str = r"\footnotesize", sep: str = "3pt", tsep: str = "4pt") -> str:
    h = " & ".join(head) + r" \\"
    b = "\n".join(" & ".join(r) + r" \\" for r in body)
    if long:
        return (f"{{{size}\n\\setlength{{\\tabcolsep}}{{{sep}}}\n\\begin{{longtable}}{{{spec}}}\n"
                f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{h}\n\\midrule\n\\endfirsthead\n"
                f"\\toprule\n{h}\n\\midrule\n\\endhead\n{b}\n\\bottomrule\n\\end{{longtable}}}}\n"
                + (f"{{\\scriptsize {note}}}\n" if note else ""))
    return (f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\n"
            f"\\setlength{{\\tabcolsep}}{{{tsep}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{h}\n\\midrule\n{b}\n"
            f"\\bottomrule\n\\end{{tabular}}\n" + (f"\\par\\smallskip{{\\scriptsize {note}}}\n" if note else "")
            + "\\end{table}\n")


def attack_notes() -> str:
    body = []
    for r in rows("attacks.csv"):
        body.append([r["attack"], DESIGNS[r["design"]], tex(r["outcome"]).replace("X", r"\texttimes"),
                     tex(r["basis"] or "--"), tex(r["note"])])
    return table("Per-cell notes for Table~\\ref{M-tab:attacks}, as recorded by the attack harness "
                 "(\\texttt{experiments/attacks.py}, \\texttt{results/attacks.csv}).",
                 "tab:s-attacks", r"@{}llll>{\raggedright\arraybackslash}p{0.62\textwidth}@{}",
                 ["", "Design", "Outcome", "Basis", "Observation"], body, long=True)


def lorawan() -> str:
    body = []
    for r in rows("lorawan_migration.csv"):
        body.append([NAMES[r["witness_scheme"]], num(r["bundle_bytes"]), r["dr"], num(r["devices"]),
                     num(r["frames"]), num(r["unicast_median_days"], 1), num(r["unicast_last_days"], 1),
                     num(float(r["redundancy"]) * 100) + r"\%", r["setup_frames"], num(r["multicast_hours"], 1),
                     num(r["e_class_a_piggyback_j"], 2), num(r["e_class_a_dedicated_j"], 2),
                     num(r["class_a_dedicated_min_hours"], 1), num(r["e_class_c_j"], 1)])
    return table("LoRaWAN delivery of the trust-anchor update and device receive energy, all simulated cells "
                 "(\\texttt{experiments/fleet\\_migration.py}). Unicast: Class~A, days until the median and the last "
                 "device hold the update. Multicast: Class~C, hours until all devices do. Energy: per device, SX1262 "
                 "(RX 4.6~mA, TX 45~mA at +14~dBm, 3.3~V).",
                 "tab:s-lorawan", r"@{}lrrrrrrrrrrrrr@{}",
                 ["Witness scheme", "Bytes", "DR", "Devices", "Frames", "Uni.\\ med.", "Uni.\\ last", "Red.",
                  "Setup", "Mc.\\ (h)", "A-pig.\\ (J)", "A-ded.\\ (J)", "min (h)", "C (J)"],
                 body, long=True, size=r"\scriptsize", sep="2pt",
                 note=r"$^\dagger$size-accurate stand-in. Red.: redundant multicast frames. Setup: unicast setup "
                      r"frames per device. min: lower bound on the transfer time imposed by the 1\% uplink "
                      r"duty cycle.")


def catchup() -> str:
    body = [[num(r["offline_hours"]), num(r["blocks_missed"]), num(r["log_ed25519"]), num(r["log_ml-dsa-44"]),
             num(r["poa_ed25519"]), num(r["poa_ml-dsa-44"]), num(r["bft_skip_ed25519"]), num(r["bft_skip_ml-dsa-44"]),
             num(r["bft_skip_f2_ed25519"]), num(r["bft_skip_f2_ml-dsa-44"])]
            for r in rows("catchup.csv")]
    return table("Bytes a device downloads to catch up after being offline (one block or checkpoint per minute; "
                 "$s{=}2^{20}$, worst-case consistency proof; 5 witnesses/validators, $k{=}4$, unless stated). "
                 "BFT skip: Tendermint-style light client with a static validator set, with $N{=}5$ validators "
                 "($f{=}1$) or, as B4, $N{=}7$ and commits signed by $q{=}5$ ($f{=}2$, \\sysname{}'s fault tolerance).",
                 "tab:s-catchup", r"@{}rrrrrrrrrr@{}",
                 ["Offline (h)", "Blocks", r"\sysname{} Ed", r"\sysname{} ML-DSA", "PoA Ed", "PoA ML-DSA",
                  "Skip Ed, 5", "Skip ML-DSA, 5", "Skip Ed, 7", "Skip ML-DSA, 7"], body, size=r"\scriptsize")


def lms_height() -> str:
    body = []
    for r in rows("sweep_lms_height.csv"):
        body.append([r["h"], r["w"], num(r["epochs"]), num(r["years_at_1_per_hour"], 2), num(r["sig_bytes"]),
                     f"{num(r['verify_blocks_expected'], 0)} $\\pm$ {num(r['verify_blocks_sd'], 0)}",
                     num(r["verify_ms_expected"], 1)
                     + f" ({num(r['verify_ms_expected_lo'], 1)}--{num(r['verify_ms_expected_hi'], 1)})",
                     num(r["verify_ms_max"], 1), num(r["verify_ms_bound"], 1),
                     num(r["verify_blocks"]) + ("" if r["measured"] == "True" else "$^\\ast$"),
                     sci(r["keygen_hash_calls"])])
    return table("LMS (SHA-256/192) tree height: lifetime, signature size, device verification and operator key "
                 "generation (\\texttt{experiments/sweep.py}). Verification of a 158-B checkpoint message on a "
                 "168~MHz Cortex-M4 at 4{,}870 cycles per SHA-256 block. Expected: exact expectation over random "
                 "messages ($\\pm$ one standard deviation), with, in parentheses, the band spanned by the two "
                 "calibration points (4{,}718 and 5{,}029 cycles per block). Max: largest attainable count; bound: "
                 "every chain at full length (not attainable, because of the checksum). Metered: blocks counted "
                 "on one of our signatures.",
                 "tab:s-lms", r"@{}rrrrrrrrrrr@{}",
                 ["$h$", "$w$", "Epochs", "Years at 1/h", "$|\\sigma|$ (B)", "Exp.\\ blocks", "Exp.\\ (ms)",
                  "Max (ms)", "Bound (ms)", "Metered", "Keygen hashes"], body, size=r"\scriptsize",
                 note=r"$^\ast$extrapolated: measured at $h{=}5$, plus 2 SHA-256 blocks per extra level, checked "
                      r"against the measurement at $h{=}10$. Key generation: $2^h(p\,2^w{+}2)+2^h-1$ hash calls ($p$ seed derivations, $p(2^w{-}1)$ chain steps, the one-time public key and the leaf per leaf, and $2^h-1$ interior nodes).")


def gateway_safety() -> str:
    agg = defaultdict(list)
    for r in rows("gateway_safety.csv"):
        agg[(r["protocol"], int(r["n"]), int(r["f_design"]))].append(
            (int(r["byzantine_others"]) + (1 if r["byzantine_leader"] == "True" else 0),
             int(r["unsafe_runs"]), int(r["runs_with_decision"]), int(r["runs"])))
    body = []
    for (p, n, f), cells in sorted(agg.items(), key=lambda kv: (list(PROTOS).index(kv[0][0]), kv[0][1])):
        cells = sorted(cells)
        body.append([PROTOS[p], str(n), str(f), ", ".join(f"{b}: {u}/{d}/{t}" for b, u, d, t in cells)])
    return table("Safety runs among gateways (\\texttt{experiments/gateway\\_agreement.py}), honest nodes split "
                 "evenly: Byzantine nodes (including an equivocating leader, or the equivocating log for cosigning) "
                 "versus unsafe runs, runs in which some honest node decided, and runs (10 seeds). A run in which no "
                 "honest node decided is safe vacuously. $f$: the tolerance the protocol is configured for. With $n=4$ "
                 "and three Byzantine nodes, one honest Raft follower remains, so no split between honest nodes is "
                 "possible.",
                 "tab:s-safety", r"@{}lrrl@{}", ["Protocol", "$n$", "$f$", "Byzantine: unsafe/decided/runs"], body)


def gateway_splits() -> str:
    agg = defaultdict(list)
    for r in rows("gateway_safety_splits.csv"):
        b = int(r["byzantine_others"]) + (1 if r["byzantine_leader"] == "True" else 0)
        agg[(r["protocol"], int(r["n"]), int(r["f_design"]))].append(
            (b, int(r["unsafe_splits"]), int(r["splits"]), int(r["runs_with_decision"]), int(r["runs"])))
    body = []
    for (p, n, f), cells in sorted(agg.items(), key=lambda kv: (list(PROTOS).index(kv[0][0]), kv[0][1])):
        body.append([PROTOS[p], str(n), str(f),
                     ", ".join(f"{b}: {u}/{sp} ({d}/{t})" for b, u, sp, d, t in sorted(cells) if sp)])
    return table("Uneven splits (\\texttt{gateway\\_agreement.py --splits}): the honest nodes are split into two "
                 "groups of every size $a$ that the equivocating leader (or log) addresses, 3 seeds per split. Cells: "
                 "Byzantine nodes: unsafe splits/splits (runs in which some honest node decided/runs). Every protocol "
                 "was safe for every split with at most $f$ Byzantine nodes, and every such configuration had runs "
                 "that decided; with $f{+}1$ some splits were unsafe.",
                 "tab:s-splits", r"@{}lrr>{\raggedright\arraybackslash}p{0.62\textwidth}@{}",
                 ["Protocol", "$n$", "$f$", "Byzantine: unsafe/splits (decided/runs)"], body, long=True)


def frozen() -> str:
    body = []
    lab = {"stream": "Class~A unicast", "classc": "Class~C multicast", "classb": "Class~B multicast",
           "classc1": "Class~C, one session"}
    for r in rows("lorawan_frozen.csv"):
        body.append([f"DR{r['dr']}", lab[r["strategy"]], r["commitment_frames"], num(r["commitment_last_h"], 1),
                     r["anchor_frames"], num(r["frozen_median_h"]), num(r["frozen_max_h"]),
                     num(r["frozen_median_days"], 1), num(r["frozen_max_days"], 1)])
    return table("Commitment-first migration: frozen interval of each device, from accepting the commitment to "
                 "holding the committed ML-DSA-44 anchors (1{,}000 devices behind one gateway, EU868 RX2, hourly "
                 "uplinks; \\texttt{fleet\\_migration.py --part frozen}). The device freezes classical adoption "
                 "when it accepts the commitment. The commitment (767~B: the 119-B logged entry, its index and an "
                 "inclusion proof in a $2^{20}$-entry log) goes by unicast in the first three rows of each DR; in "
                 "the fourth, one Class~C session broadcasts the commitment and then the anchors, so each device "
                 "is frozen only during the anchor broadcast (Commit.\\ last is then the end of the commitment "
                 "broadcast).", "tab:s-frozen", r"@{}llrrrrrrr@{}",
                 ["DR", "Anchors by", "Commit.\\ fr.", "Commit.\\ last (h)", "Anchor fr.", "Frozen med.\\ (h)",
                  "Frozen max (h)", "Med.\\ (d)", "Max (d)"], body)


def _cls(r: dict) -> str:
    return r["rx_class"].split(" ")[0] if r["radio"].startswith("LoRa") else "--"


def fresh_budget() -> str:
    body = []
    for r in rows("freshness_budget.csv"):
        if r["scheme"] != "ml-dsa-44" or r["kind"] not in ("refresh", "clockless-batched"):
            continue
        if r["kind"] == "clockless-batched" and r["devices"] != "1000":
            continue
        rnd = "--" if not r["cell_round_h"] else num(r["cell_round_h"], 1)
        occ = r["rx2_occupancy_pct_at_recommended"]
        body.append([r["kind"], r["radio"].replace("LoRaWAN ", ""), _cls(r), r["devices"] or "--", num(r["frames"]),
                     num(r["e_refresh_j"], 3), num(r["standing_j_per_day"], 2), rnd,
                     num(r["decade_battery_pct_delta7d"], 1), num(r["decade_battery_pct_delta30d"], 1),
                     num(r["decade_battery_pct_delta90d"], 1), _fmt_delta(r["recommended_delta_d"]),
                     "--" if occ == "" else num(occ, 1), _fmt_delta(r["recommended_no_occupancy_delta_d"])])
    return table("Steady-state freshness with ML-DSA-44 witnesses ($k{=}4$; \\texttt{freshness\\_budget.py}; "
                 "device energy is an analytic model on the radio constants of Tables~\\ref{M-tab:lorawan} and "
                 "\\ref{M-tab:energy}). Refresh: the $k$ re-cosignatures of an idle log's checkpoint, every "
                 "$\\Delta_{\\max}/2$. Clockless batched: the shared signatures over a batch of 1{,}000 nonces by "
                 "multicast plus each device's proof by piggybacked unicast. Cl.: A, Class~A piggybacked unicast; B, a "
                 "standing Class~B group (periodicity 7); B-od, an on-demand Class~B session per refresh (3 setup "
                 "frames per device, a worst-case beacon search, ping-slot periodicity matched to the duty-cycle gap); "
                 "C, a Class~C session per refresh. $D$: devices per gateway. Round: simulated time until the last "
                 "device holds the refresh (Class~A and C; the analytic Class~A bound is up to "
                 "\\res{\\RfbSimOverBound}$\\times$ shorter), analytic for Class~B. Battery: share of a "
                 "1{,}000~mAh, 3.3~V battery per decade at $\\Delta_{\\max}$ = 7, 30, 90 days, including Class~B's "
                 "standing beacon tracking. Rec.: smallest $\\Delta_{\\max}$ in \\{1~h, 6~h, 1~d, 7~d, 30~d, 90~d\\} "
                 "whose round and one device's delivery fit in $\\Delta_{\\max}/2$, whose refresh traffic takes at most "
                 "20\\% of the gateway's RX2 duty-cycle budget (Occ.), and that costs at most 10\\% of the battery per "
                 "decade; w/o occ.: the same without the occupancy budget.",
                 "tab:s-freshbudget", r"@{}lllrrrrrrrrrrr@{}",
                 ["Kind", "Radio", "Cl.", "$D$", "Fr.", "J/refr.", "J/day", "Round (h)", "7~d (\\%)",
                  "30~d (\\%)", "90~d (\\%)", "Rec.", "Occ.\\ (\\%)", "w/o occ."], body, size=r"\scriptsize",
                 long=True, sep="2pt")


def fresh_devices() -> str:
    names = {"ed25519": "Ed25519", "ml-dsa-44": "ML-DSA-44", "falcon-512": "Falcon-512$^\\dagger$",
             "lms-m24_h10-w8": "LMS $w{=}8$"}
    fb = [r for r in rows("freshness_budget.csv") if r["kind"] == "refresh" and r["radio"].startswith("LoRa")]
    body = []
    for dr in ("0", "3", "5"):
        for cls in ("A", "B-od", "C"):
            cells = [f"DR{dr}, {cls}"]
            for sch in names:
                for dev in ("100", "300", "1000"):
                    r = [x for x in fb if x["scheme"] == sch and x["radio"] == f"LoRaWAN DR{dr}" and x["devices"] == dev
                         and _cls(x) == cls]
                    assert len(r) == 1
                    cells.append(_fmt_delta(r[0]["recommended_delta_d"]).replace("~", ""))
            body.append(cells)
    top = " & ".join(f"\\multicolumn{{3}}{{c}}{{{names[s]}}}" for s in names)
    head = [f"& {top} \\\\ Radio, class"] + [d for s in names for d in ("100", "300", "1k")]
    return table("Recommended $\\Delta_{\\max}$ by devices per gateway (100, 300, 1{,}000) and witness scheme "
                 "(\\texttt{freshness\\_budget.csv}, refresh of an idle log, $k{=}4$; criteria of "
                 "Table~\\ref{tab:s-freshbudget}, including the 20\\% RX2 occupancy budget). LMS witnesses are priced "
                 "with the adoption bundle, since each refresh of an idle log is a heartbeat epoch. --: no "
                 "$\\Delta_{\\max}\\le90$~d qualifies. $^\\dagger$Size-accurate stand-in for FN-DSA.",
                 "tab:s-freshdev", r"@{}l" + "r" * 12 + "@{}", head, body, size=r"\scriptsize", sep="2pt")


def _fmt_delta(d: str) -> str:
    if not d:
        return "--"
    x = float(d)
    return f"{round(x * 24)}~h" if x < 1 else f"{round(x)}~d"


def gateway_costs() -> str:
    body = []
    for r in rows("gateway_agreement.csv"):
        if r["n"] != "13" or r["bandwidth_mbps"] != "10.0":
            continue
        cert = "--" if not r["cert_ms"] else num(r["cert_ms"], 1)
        body.append([PROTOS[r["protocol"]], NAMES[r["scheme"]], num(r["messages"]), num(float(r["bytes"]) / 1e3, 1),
                     r["signs"], r["verifies"], num(float(r["cert_bytes"]) / 1e3, 1), num(r["latency_ms"], 1), cert])
    return table("Cost of one agreement decision among $n{=}13$ gateways at 10~Mbit/s (mean of 10 seeds; 95\\% CI "
                 "below 8~ms). Latency: until the decision; Cert.: until a transferable certificate exists.",
                 "tab:s-gateway", r"@{}llrrrrrrr@{}",
                 ["Protocol", "Scheme", "Msgs", "kB", "Signs", "Verifies", "Cert.\\ kB", "Latency (ms)",
                  "Cert.\\ (ms)"], body, long=True,
                 note=r"$^\dagger$size-accurate stand-in for the signatures; CPU times measured on the host "
                      r"(Falcon-512: liboqs~0.17.0, AVX2 code; SLH-DSA: \texttt{openssl speed}). "
                      r"Values for 1 and 100~Mbit/s and $n\in\{4,7,10\}$ are in "
                      r"\texttt{results/gateway\_agreement.csv}.")


def deadline() -> str:
    body = [[r["dist"], r["sigma"] or "--", num(float(r["dormant"]) * 100, 1) + r"\%", r["mean_days"],
             num(r["lead_99_days"], 1), num(r["lead_999_days"], 1)]
            for r in rows("fleet_deadline_q.csv")]
    return table("Lead time before Q-day needed to migrate 99\\% and 99.9\\% of a 400{,}000-device fleet "
                 "(14-day staged rollout; \\texttt{experiments/fleet\\_migration.py}). $\\sigma$: log-normal shape; "
                 "dormant: fraction of devices that never make contact ($\\infty$: the target is never reached).",
                 "tab:s-deadline", r"@{}lrrrrr@{}",
                 ["Contact gaps", "$\\sigma$", "Dormant", "Mean gap (d)", "99\\% (d)", "99.9\\% (d)"], body, long=True)


def deadline_seeds() -> str:
    body = [[r["dist"], r["sigma"] or "--", r["mean_days"],
             f"{num(r['lead_99_mean'], 1)} $\\pm$ {num(r['lead_99_ci95'], 1)}",
             f"{num(r['lead_999_mean'], 1)} $\\pm$ {num(r['lead_999_ci95'], 1)}"]
            for r in rows("fleet_deadline_seeds.csv")]
    return table("Lead times over 10 seeds (mean $\\pm$ 95\\% CI), 400{,}000 devices, no dormant devices.",
                 "tab:s-deadline-seeds", r"@{}lrrrr@{}",
                 ["Contact gaps", "$\\sigma$", "Mean gap (d)", "99\\% (d)", "99.9\\% (d)"], body)


def composed() -> str:
    body = [[r["dist"], r["mean_days"], NAMES.get(r["bundle"], r["bundle"]), r["dr"],
             f"{num(r['lead_99_contact_days'], 1)} / {num(r['lead_999_contact_days'], 1)}",
             f"{num(r['lead_99_unicast_days'], 1)} / {num(r['lead_999_unicast_days'], 1)}",
             f"{num(r['lead_99_multicast_days'], 1)} / {num(r['lead_999_multicast_days'], 1)}",
             f"{num(r['lead_99_mc_sched0d_days'], 1)} / {num(r['lead_999_mc_sched0d_days'], 1)}",
             f"{num(r['lead_99_mc_sched7d_days'], 1)} / {num(r['lead_999_mc_sched7d_days'], 1)}"]
            for r in rows("fleet_composed.csv")]
    return table("Lead time composed with LoRaWAN delivery (99\\% / 99.9\\%, days): a device's contact time plus "
                 "an independent draw from the per-device unicast completion times of a simulated 1{,}000-device "
                 "cell (pessimistic: all devices of the cell start together), or plus the cell's multicast "
                 "completion time as if one session started when the last device became reachable (+ multicast). "
                 "Scheduled: sessions start at fixed times; a device reachable at $T$ joins the next session that "
                 "starts after $T$, so late arrivals wait for the next group and early arrivals stay reachable; "
                 "sessions run back to back (b2b, every session length) or weekly (every $\\max$(7~d, session "
                 "length)). Log-normal rows use $\\sigma{=}1.5$.",
                 "tab:s-composed", r"@{}lrlrrrrrr@{}",
                 ["Gaps", "Mean (d)", "Bundle", "DR", "Contact only", "+ unicast", "+ multicast", "Sched.\\ b2b",
                  "Sched.\\ weekly"], body,
                 long=True, size=r"\scriptsize")


def commitment() -> str:
    body = [[r["dr"], num(r["devices"]), num(r["frames"]), num(r["unicast_median_hours"], 1),
             num(r["unicast_last_hours"], 1), r["setup_frames"], num(r["multicast_hours"], 1),
             num(r["e_class_a_piggyback_j"], 2), num(r["e_class_c_j"], 2)]
            for r in rows("lorawan_commitment.csv")]
    return table("Delivering the commitment to the PQ trust anchors through one LoRaWAN gateway: the 119-B logged "
                 "entry signed by the current vendor key, its 8-B index and its inclusion proof in a "
                 "$2^{20}$-entry log, 767~B in all (\\texttt{lorawan\\_commitment.csv}). Times in hours; energy per device in joules.",
                 "tab:s-commitment", r"@{}rrrrrrrrr@{}",
                 ["DR", "Devices", "Frames", "Uni.\\ med.", "Uni.\\ last", "Setup", "Mc.", "A-pig.\\ (J)",
                  "C (J)"], body,
                 note="Setup: unicast multicast-setup frames per device; one setup frame is a lower-bound "
                      "sensitivity whose message sizes we did not check against TS005.")


def commitment_per() -> str:
    body = [[r["dr"], num(float(r["per"]) * 100) + r"\%", num(r["frames"]), num(r["p_intact_unprotected"], 3),
             num(r["frames_for_99pct"]), num(r["frames_for_999pct"]), num(r["mc_hours_for_999pct"], 1),
             num(r["unicast_median_h"], 1), num(r["unicast_last_h"], 1)]
            for r in rows("lorawan_commitment_per.csv")]
    return table("The 767-B commitment under independent frame loss (\\texttt{lorawan\\_commitment\\_per.csv}; "
                 "1{,}000 devices, one gateway). Intact: probability that one device receives every frame of an "
                 "unprotected broadcast. 99\\%, 99.9\\%: frames to broadcast with erasure coding (any $m$ of the "
                 "sent frames reconstruct the $m$ data frames) so that 99\\% or 99.9\\% of devices reconstruct it, "
                 "given that the setup reached them. Mc.: simulated multicast completion with the 99.9\\% redundancy, "
                 "including setup retries (3 setup frames per device, resent on loss); all devices reconstructed it "
                 "in every run. Unicast: Class~A piggybacked unicast with lost frames resent (median and last device).",
                 "tab:s-commitper", r"@{}rrrrrrrrr@{}",
                 ["DR", "PER", "Frames", "Intact", "99\\%", "99.9\\%", "Mc.\\ (h)", "Uni.\\ med.\\ (h)",
                  "Uni.\\ last (h)"], body)


def fresh_sensitivity() -> str:
    body = []
    for r in rows("freshness_sensitivity.csv"):
        if r["scheme"] != "ml-dsa-44" or r["devices"] != "1000" or not r["radio"].startswith("LoRa"):
            continue
        cls = _cls(r)
        if cls not in ("A", "B-od", "C"):
            continue
        body.append([r["radio"].replace("LoRaWAN ", ""), cls, r["variant"].replace("mA", "~mA"),
                     num(r["e_refresh_j"], 2), num(r["battery_pct_delta90d"], 1),
                     _fmt_delta(r["recommended_delta_d"]),
                     "--" if not r["battery_pct_at_recommended"] else num(r["battery_pct_at_recommended"], 1),
                     "--" if not r["rx_current_ma_at_10pct"] else num(r["rx_current_ma_at_10pct"], 2)])
    return table("Sensitivity of the freshness budget to the receive current and to host activity "
                 "(\\texttt{freshness\\_sensitivity.csv}; ML-DSA-44, 1{,}000 devices per gateway, idle log). The "
                 "receive energy scales linearly with the current: 4.6~mA (SX1262, DC-DC, the default), 5.3~mA (DC-DC, "
                 "boosted LNA) and 10.1~mA (LDO, boosted LNA; SX1261/2 datasheet, Table 3-5); + host: an nRF52840 kept awake at 3.3~mA and 3.0~V while "
                 "the radio receives. 90~d: battery share per decade at $\\Delta_{\\max}=90$~d. Rec.: as in "
                 "Table~\\ref{tab:s-freshbudget} (--: no $\\Delta_{\\max}\\le 90$~d qualifies). 10\\% at: the "
                 "receive current at which the recommended setting reaches 10\\% of the battery per decade "
                 "(default variant only).",
                 "tab:s-freshsens", r"@{}lllrrrrr@{}",
                 ["Radio", "Cl.", "Receive", "J/refr.", "90~d (\\%)", "Rec.", "At rec.\\ (\\%)", "10\\% at (mA)"],
                 body, long=True, size=r"\scriptsize", sep="3pt")


def _small(x: str) -> str:
    v = float(x)
    if v == 0:
        return "0"
    m, e = f"{v:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def fresh_changing() -> str:
    body = []
    for r in rows("freshness_changing.csv"):
        if r["scheme"] != "ml-dsa-44" or not r["radio"].startswith("LoRa"):
            continue
        occ = r["rx2_occupancy_pct_at_recommended"]
        body.append([r["radio"].replace("LoRaWAN ", ""), _cls(r), num(float(r["per"]) * 100) + r"\%",
                     num(r["frames"]), num(r["frames_sent"]), num(r["round_delivery"], 4),
                     _small(r["stale_fraction_per_round"]),
                     num(r["e_refresh_j"], 2), _fmt_delta(r["recommended_delta_d"]),
                     "--" if not r["battery_pct_at_recommended"] else num(r["battery_pct_at_recommended"], 1),
                     "--" if occ == "" else num(occ, 1)])
    return table("Freshness on a log that changes (\\texttt{freshness\\_changing.csv}; ML-DSA-44, 1{,}000 devices, "
                 "1{,}000 devices per gateway): a release or revocation in every refresh round, so each refresh is a "
                 "full adoption (checkpoint, operator signature, consistency proof and $k$ cosignatures) rather than "
                 "re-cosignatures. Frames are sent with the erasure-code redundancy with which 99\\% of devices reconstruct it at "
                 "the given independent frame loss. Delivered: fraction of devices that reconstruct the round's "
                 "checkpoint from the multicast (Class~A retransmits lost frames). A device that misses one round is "
                 "still fresh, since it refreshes every $\\Delta_{\\max}/2$; Stale is the fraction per round that "
                 "misses two rounds in a row and lets its view expire. Rec., At rec.\\ and Occ.: as in "
                 "Table~\\ref{tab:s-freshbudget}.",
                 "tab:s-freshchg", r"@{}llrrrrrrrrr@{}",
                 ["Radio", "Cl.", "PER", "Fr.", "Sent", "Delivered", "Stale", "J/round", "Rec.", "At rec.\\ (\\%)",
                  "Occ.\\ (\\%)"], body, long=True, size=r"\scriptsize", sep="2.5pt")


def lorawan_loss() -> str:
    body = [[r["dr"], num(float(r["per"]) * 100, 0) + r"\%", num(r["unicast_median_days"], 1),
             num(r["unicast_last_days"], 1), num(r["mc_complete_sim_red0"], 3), num(r["mc_complete_sim_red25"], 4),
             num(float(r["mc_redundancy_for_99pct"]) * 100, 1) + r"\%", num(r["mc_hours_for_99pct"], 1),
             num(r["e_class_c_j_for_99pct"], 1)]
            for r in rows("lorawan_per.csv")]
    seeds = [[NAMES[r["witness_scheme"]], r["dr"],
              f"{num(r['unicast_median_days_mean'], 2)} $\\pm$ {num(r['unicast_median_days_ci95'], 2)}",
              f"{num(r['unicast_last_days_mean'], 2)} $\\pm$ {num(r['unicast_last_days_ci95'], 2)}",
              f"{num(r['multicast_hours_mean'], 2)} $\\pm$ {num(r['multicast_hours_ci95'], 2)}"]
             for r in rows("lorawan_seeds.csv")]
    return (table("ML-DSA-44 trust-anchor update (19{,}236~B, 1{,}000 devices) under frame loss "
                  "(\\texttt{lorawan\\_per.csv}). Unicast: a lost frame uses airtime and is resent at the next "
                  "uplink. Multicast: ideal erasure code; fraction of devices complete with no and with 25\\% "
                  "redundant frames, and the redundancy (with its time and Class~C energy) that completes 99\\%.",
                  "tab:s-per", r"@{}rrrrrrrrr@{}",
                  ["DR", "PER", "Uni.\\ med.\\ (d)", "Uni.\\ last (d)", "Mc.\\ 0\\%", "Mc.\\ 25\\%",
                   "Red.\\ 99\\%", "Mc.\\ (h)", "C (J)"], body)
            + table("Seed sensitivity of LoRaWAN delivery: mean $\\pm$ 95\\% CI over 10 seeds, 1{,}000 devices.",
                    "tab:s-lorawan-seeds", r"@{}lrrrr@{}",
                    ["Witness scheme", "DR", "Uni.\\ median (d)", "Uni.\\ last (d)", "Multicast (h)"], seeds))


def fragmentation() -> str:
    body = [[NAMES.get(r["bundle"], r["bundle"]), r["dr"], num(r["devices"]), r["frag_header_bytes"],
             num(r["frames"]), num(r["unicast_median_days"], 2), num(r["unicast_last_days"], 2),
             num(r["multicast_hours"], 1)]
            for r in rows("lorawan_fragmentation.csv") if r["redundancy"] in ("0.0", "0") and r["setup_frames"] == "3"]
    return table("Effect of the 3-byte TS004 fragmentation header (\\texttt{lorawan\\_fragmentation.csv}).",
                 "tab:s-frag", r"@{}lrrrrrrr@{}",
                 ["Bundle", "DR", "Devices", "Header (B)", "Frames", "Uni.\\ med.\\ (d)", "Uni.\\ last (d)",
                  "Mc.\\ (h)"], body, long=True, size=r"\scriptsize")


def breakeven() -> str:
    body = [[r["operator_blocks_basis"], num(r["cycles_per_block"]), tex(r["platform"]), num(r["delta_cpu_ms"], 1),
             num(r["delta_cpu_mj"], 2), num(r["breakeven_uj_per_byte"], 2),
             "/".join(r[f"{x}|preferred_w"] for x in ("SF12", "SF7", "NB-IoT", "802.15.4", "BLE"))]
            for r in rows("winternitz_breakeven.csv")]
    return table("Operator Winternitz parameter: extra CPU of $w{=}8$ over $w{=}4$ per check (600~B saved) and the "
                 "receive energy per byte above which $w{=}8$ pays off, for metered and expected block counts and "
                 "for 1{,}000 to 5{,}029 cycles per SHA-256 block (\\texttt{winternitz\\_breakeven.csv}).",
                 "tab:s-breakeven", r"@{}lrlrrrl@{}",
                 ["Blocks", "Cyc./block", "Platform", "$\\Delta$ms", "$\\Delta$mJ", "Break-even ($\\mu$J/B)",
                  "Preferred $w$"], body, long=True, size=r"\scriptsize",
                 note=r"Preferred $w$ for SF12 / SF7 / NB-IoT / 802.15.4 / BLE, whose receive energies are "
                      r"836, 25.3, 62.1, 1.03 and 0.21~$\mu$J/B.")


def revocation() -> str:
    body = [[num(r["revoked"]), r["depth"], num(r["proof_bytes_mean"], 1), num(r["sha256_blocks"], 1),
             num(r["verify_ms_m4"], 1), r["classical_collision_bits"], r["quantum_collision_bits"]]
            for r in rows("sweep_revocation.csv")]
    return table("Non-revocation proofs with the skipping verifier (means over sampled keys; "
                 "\\texttt{experiments/sweep.py}).", "tab:s-revocation", r"@{}rrrrrrr@{}",
                 ["$R$", "$D$", "Proof (B)", "SHA-256 blocks", "Verify (ms)", "Coll.\\ bits", "Q.\\ coll.\\ bits"],
                 body)


def quorum() -> str:
    body = [[r["n"], r["k"], r["byzantine_tolerated"], r["offline_tolerated"], r["byzantine_with_liveness"],
             NAMES[r["witness_scheme"]],
             num(r["adopt_bytes"]), num(r["witness_verify_ms"], 1), num(r["device_key_bytes"])]
            for r in rows("sweep_quorum.csv")]
    return table("Quorum design space: adoption bytes (worst-case consistency proof, $s{=}2^{20}$), Cortex-M4 "
                 "time to verify $k$ cosignatures, and witness-key storage on the device.",
                 "tab:s-quorum", r"@{}rrrrrlrrr@{}",
                 ["$n$", "$k$", "Byz.", "Offline", "Byz.+live", "Witness scheme", "Adopt (B)", "Verify (ms)", "Keys (B)"],
                 body, long=True)


def zk() -> str:
    body = [[r["log_depth"], r["smt_levels"], num(r["constraints"]), num(float(r["zkey_bytes"]) / 1e6, 1),
             num(r["witness_ms"]), num(r["prove_ms"]), f"{num(r['prove_ms_min'])}--{num(r['prove_ms_max'])}",
             r["negatives_rejected"], r["mutations_rejected"]] for r in rows("zk_compliance.csv")]
    v = rows("zk_verify.csv")
    vtxt = "; ".join(f"run {r['run']}: median {r['median']}~ms (min {r['min']}, max {r['max']})" for r in v)
    gas = rows("zk_gas.csv")
    gtxt = "; ".join(f"{tex(r['operation'])}: {num(r['gas'])}" for r in gas if r["operation"] != "replay rejected")
    host = rows("zk_compliance.csv")[0]
    return table("Patch-compliance circuit (Groth16, BN254; device tree depth 20; trees of 1{,}000 manifests, "
                 f"devices and revocations). Host: {tex(host['host'])}, Node {host['node']}, snarkjs {host['snarkjs']}, "
                 f"circom 2.2.3 with {host['circom_opt']}. Times in ms; proving: median, and range, of 10 runs. "
                 "Negatives: rejected negative cases; mutations: rejected single-signal witness mutations.",
                 "tab:s-zk", r"@{}rrrrrrrrr@{}",
                 ["Log depth", "SMT levels", "Constraints", "zkey (MB)", "Witness", "Prove", "Prove range",
                  "Negatives", "Mutations"], body,
                 note="Verification (snarkjs, compliance circuit, 200 runs each): " + vtxt + ". Gas on Anvil: "
                      + gtxt + "; a replayed proof reverted.")


def gas() -> str:
    body = [[tex(r["operation"]), NAMES.get(r["sig_scheme"], r["sig_scheme"] or "--"), num(r["sig_bytes"]),
             num(r["gas"])] for r in rows("eth_gas.csv")]
    return table("Gas of the B3 contracts on Anvil~1.10.1 (\\texttt{experiments/eth\\_gas.py}).", "tab:s-gas",
                 r"@{}llrr@{}", ["Operation", "Vendor signature", "Sig.\\ (B)", "Gas"], body)


def uplink_sweep() -> str:
    body = [[NAMES.get(r["bundle"], r["bundle"]), r["dr"], num(r["uplink_period_h"], 2), num(r["frames"]),
             num(r["unicast_median_days"], 2), num(r["unicast_last_days"], 2), num(r["multicast_setup_hours"], 1),
             num(r["multicast_hours"], 1)]
            for r in rows("lorawan_uplink_sweep.csv")]
    return table("Uplink-period sweep (simulation; \\texttt{lorawan\\_uplink\\_sweep.csv}): the ML-DSA-44 "
                 "trust-anchor update (19{,}236~B) and the 767-B commitment delivery through one gateway, 1{,}000 Class~A "
                 "devices uplinking every $P$ ($\\pm$10\\% jitter), EU868 RX2 at 10\\% duty cycle, seed 1 as in "
                 "Table~\\ref{M-tab:lorawan}; the $P{=}1$~h rows reproduce it. Unicast: days until the median and "
                 "the last device hold the bundle. Multicast: hours until all devices do (Class~C, 3 unicast setup "
                 "frames per device, which ride on uplinks and so depend on $P$).",
                 "tab:s-uplink", r"@{}lrrrrrrr@{}",
                 ["Bundle", "DR", "$P$ (h)", "Frames", "Uni.\\ med.\\ (d)", "Uni.\\ last (d)", "Setup (h)",
                  "Mc.\\ (h)"], body, long=True, size=r"\scriptsize")


CLASSB_MODES = {"class_a_piggyback": "A, piggyback", "class_a_dedicated": "A, dedicated", "class_c": "C",
                "class_b": "B"}


def classb() -> str:
    body = []
    for r in rows("lorawan_classb.csv"):
        if r["dr"] not in ("0", "3") or (r["mode"] == "class_b" and r["periodicity"] not in ("0", "3", "5", "7")):
            continue
        b = r["mode"] == "class_b"
        if r["mode"] == "class_a_dedicated":
            deliver = r"$\geq$" + num(r["per_device_min_hours"], 1) + r"$^\ast$"
        else:
            deliver = num(r["delivery_last_hours"], 1)
        body.append([r["dr"], CLASSB_MODES[r["mode"]] + (f" ($k{{=}}{r['periodicity']}$)" if b else ""),
                     num(r["ping_period_s"], 2) if b else "--",
                     num(r["broadcast_hours"], 2) if r["broadcast_hours"] else "--", deliver,
                     num(r["e_idle_slots_j"], 2) if b else "--", num(r["e_beacons_j"], 2) if b else "--",
                     num(r["energy_j_no_search"], 2) if b else "--", num(r["energy_j"], 2),
                     num(r["class_c_over_this"], 1) if b else "--"])
    return table("Class~B multicast against Class~A and Class~C for the ML-DSA-44 update (19{,}236~B; 1{,}000 "
                 "devices uplinking every hour; \\texttt{lorawan\\_classb.csv}). Analytic slot-level model, not a "
                 "measurement. Ping slots on 869.525~MHz (the EU868 default, the RX2 sub-band with a 10\\% duty "
                 "cycle) at the update's DR; the gateway sends one frame per ping slot of the multicast group when "
                 "its duty cycle allows. Broadcast: from session start to the last frame. All devices: including "
                 "the 3 unicast setup frames per device (Class~B sessions start at the next beacon). Energy per "
                 "device (SX1262, RX 4.6~mA, 3.3~V): idle ping slots (6-symbol preamble-detection window), "
                 "beacons (152.6~ms each), the total without and with a worst-case beacon search (one 128-s "
                 "period, 1.94~J), and Class~C energy divided by the Class~B total.",
                 "tab:s-classb", r"@{}rlrrrrrrrr@{}",
                 ["DR", "Class", "Ping (s)", "Broadcast (h)", "All devices (h)", "Idle slots (J)", "Beacons (J)",
                  "w/o search (J)", "Total (J)", "C/B"], body, size=r"\scriptsize",
                 note=r"$^\ast$per device, set by the 1\% uplink duty cycle; delivery to the whole cell is bounded "
                      r"by the gateway as for piggybacked unicast. $k$: ping-slot periodicity, one slot every "
                      r"$0.96\cdot2^k$~s within the 122.88-s beacon window. Periodicities 1, 2, 4, 6 and DR5 are "
                      r"in the CSV.")


MIXES = {"all DR0": "all DR0", "all DR3": "all DR3", "all DR5": "all DR5", "vda-1gw": "VdA, 1 GW",
         "vda-4gw": "VdA, 4 GW", "kocak-2026": r"Ko\c{c}ak", "ADR (disc)": "ADR"}
WINDOWS = {"rx2": "RX2", "rx1+rx2": "RX1+2"}


def two(a: str, b: str) -> str:
    """A two-line column heading."""
    return f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{a}\\\\{b}\\end{{tabular}}"


def _ext_cols(r: dict) -> list[str]:
    win = WINDOWS[r["windows"]] + (f", {r['channels']} ch." if r["channels"] != "3" else "")
    rx2 = "dev." if r["rx2_dr"] == "device" else "DR" + r["rx2_dr"]
    return [rx2, win, num(float(r["update_rx1_share"]) * 100, 0),
            num(r["update_unicast_median_days"], 1), num(r["update_unicast_last_days"], 1),
            num(r["update_e_piggy_median_j"], 2), num(r["commit_unicast_last_hours"], 1),
            num(r["mc_setup_hours"], 1), f"{num(r['mc_lowest_hours'], 1)} (DR{r['mc_lowest_dr']})",
            num(r["mc_perdr_last_hours"], 1), num(r["mc_perdr_e_c_median_j"], 1)]


EXT_HEAD = [two("RX2", "DR"), "Windows", two("RX1", "(\\%)"), two("Upd.\\ med.", "(d)"), two("Upd.\\ last", "(d)"),
            two("A-pig.", "(J)"), two("Com.\\ last", "(h)"), two("Setup", "(h)"), two("Mc.\\ lowest", "(h)"),
            two("Mc.\\ per", "DR (h)"), two("C", "(J)")]
EXT_NOTE = (r"RX2 DR: dev.\ = the device's uplink DR (set per device with RXParamSetupReq; for a single-DR cell "
            r"this is the published model), DR0 = the RP002 default. Windows: RX2 only, or RX1+2: RX1 first, RX2 if "
            r"the RX1 sub-band's duty cycle does not allow it (ChirpStack's default); RX1 at the uplink DR (RX1DROffset 0) on the uplink channel; "
            r"3 ch.: the default channels 868.1--868.5~MHz (h1.5, 1\%); 8 ch.: plus 867.1--867.9~MHz (h1.4, 1\%). "
            r"RX1: share of the update's frames sent in RX1. A-pig.: median per-device receive energy of the update by "
            r"piggybacked unicast. Com.: the 767-B commitment delivery by unicast. Setup: last of 3 unicast setup frames per "
            r"device (simulated). Mc.: Class~C, one session at the lowest DR in the cell (its DR in parentheses) or "
            r"one session per DR, fastest first (last device); broadcast analytic. C: median Class~C energy, one "
            r"session per DR. SX1262 RX 4.6~mA at 3.3~V.")


def lorawan_adr() -> str:
    body = []
    for r in rows("lorawan_adr.csv"):
        body.append([MIXES[r["mix"]]] + _ext_cols(r))
    return table("Data-rate mix and RX1 on one gateway (simulation, \\texttt{lorawan\\_adr.csv}): ML-DSA-44 update "
                 "(19{,}236~B) and commitment to 1{,}000 Class~A devices uplinking every hour ($\\pm$10\\%), seed 1. "
                 "Each device keeps one uplink DR. Mixes are scenarios, not measurements of a typical cell: VdA, 1 "
                 "and 4~GW: the SF shares of the ns-3 study of Van den Abeele et~al.~\\cite{vandenabeele2017} ("
                 "Table~IV; SF7--SF12 11/6/8/12/20/43\\% and 40/16/23/17/4/0\\%); Ko\\c{c}ak: data uplinks seen "
                 "by one passive gateway in Ankara~\\cite{kocak2026} (Table~3, data uplinks: 75.4\\% SF12, 24.6\\% "
                 "SF8--SF11, split evenly by us). The rows with one DR, RX2 at that DR and RX2 only are the "
                 "published cells of Table~\\ref{M-tab:lorawan}.",
                 "tab:s-adr", r"@{}lllrrrrrrrrr@{}", ["Mix"] + EXT_HEAD, body, size=r"\scriptsize",
                 note=EXT_NOTE, tsep="2.5pt")


def lorawan_gateways() -> str:
    body = []
    for r in rows("lorawan_gateways.csv"):
        body.append([r["gateways"], MIXES[r["mix"]],
                     f"{num(r['mean_gateways_hearing'], 2)} / {num(float(r['heard_by_2plus']) * 100, 0)}"]
                    + _ext_cols(r))
    return table("Several gateways (simulation, \\texttt{lorawan\\_gateways.csv}); cell, bundles and columns as in "
                 "Table~\\ref{tab:s-adr}. Geometry of Van den Abeele et~al.~\\cite{vandenabeele2017}: 1{,}000 devices uniform in a disc of "
                 "radius $R$; 1 gateway at the centre, 2 at $(\\pm R/2, 0)$, 4 at the corners of a centred square "
                 "of diagonal $R$. SF ranges from their one-gateway shares: $R\\sqrt{\\text{cumulative share}}$ "
                 "for SF7--SF11 (0.33--0.75$R$), extended by their mean ratio per SF for SF12 (0.93$R$). All DR0: every "
                 "device at SF12. ADR: lowest SF whose range covers the closest gateway (SF shares with 2 and 4 "
                 "gateways within 5 points of their Table~IV). A gateway hears a device iff the device is within the "
                 "range of its SF (else the closest gateway only); downlink reach equals uplink reach. The network "
                 "server tries the gateways that heard the uplink, closest first; each has its own sub-band duty "
                 "cycles. Multicast: every gateway sends each session, staggered within the off-time, so the "
                 "broadcast takes as long as with one gateway (analytic). $G{=}1$, all DR0, RX2 only is the "
                 "published cell.",
                 "tab:s-gateways", r"@{}rllllrrrrrrrrr@{}", ["$G$", "DRs", two("Heard", "mean/$\\geq$2")] + EXT_HEAD,
                 body, size=r"\scriptsize", note=EXT_NOTE + r" Heard: mean number of gateways that hear a device / "
                 r"percentage of devices heard by two or more.", tsep="2pt")


def zk_log() -> str:
    names = {"plain": "Plain", "bound": "Device-bound", "plain+policy": "Plain + policy$^\\ast$",
             "bound+policy": "Device-bound + policy$^\\ast$"}
    body = [[names[r["circuit"]], num(r["constraints"]), num(float(r["zkey_bytes"]) / 1e6, 1),
             num(r["witness_ms"]), num(r["prove_ms"]), f"{num(r['prove_ms_min'])}--{num(r['prove_ms_max'])}",
             num(r["verify_ms_3proc_median_of_medians"], 1), r["negatives_rejected"], r["mutations_rejected"]]
            for r in rows("zk_log_compliance.csv") + rows("zk_policy_compliance.csv")]
    host = rows("zk_log_compliance.csv")[0]
    pol = rows("zk_policy_compliance.csv")[0]
    wgas = "; ".join(f"{tex(r['operation'])}: {num(r['gas'])}" for r in rows("zk_gas_witnessed.csv"))
    checks = rows("zk_gas_witnessed_checks.csv")
    ok = sum(r["as_expected"] == "True" for r in checks)
    return table("Patch-compliance proofs on roots recomputed from a running log and cosigned by $k{=}4$ of 5 "
                 "witnesses (\\texttt{zk\\_log\\_compliance.py}): 1{,}000 manifests over two epochs, 100 "
                 "revocations, one enrolment entry for 1{,}000 devices; log and device trees of depth 20, 32 SMT "
                 "levels. Plain: the circuit of Table~\\ref{tab:s-zk}; device-bound: the enrolment leaf commits to "
                 "the device's Baby Jubjub key and the circuit verifies the device's EdDSA-Poseidon signature over "
                 f"(manifest leaf, epoch). Host: {tex(host['host'])}, Node {host['node']}, snarkjs {host['snarkjs']}, "
                 "circom 2.2.3 with \\texttt{--O2}. Times in ms; proving: median and range of 10 runs; "
                 "verification: median of the medians of 3 processes with 200 calls each. Both give 256-B proofs "
                 "with six public signals.",
                 "tab:s-zk-log", r"@{}lrrrrrrrr@{}",
                 ["Circuit", "Constraints", "zkey (MB)", "Witness", "Prove", "Prove range", "Verify",
                  "Negatives", "Mutations"], body,
                 note=f"$^\\ast$$v_{{\\min}}$ replaced by a cosigned per-class policy root (policy tree depth "
                      f"{pol['policy_depth']}; minimums for {pol['policy_classes']} of 10 classes), measured in a "
                      "separate run on the same log plus the policy entry (\\texttt{zk\\_policy\\_compliance.py}). "
                      "Gas of the witnessed attestation contract on Anvil: " + wgas
                      + f"; {ok} of {len(checks)} contract checks behaved as expected.")


def zk_stark() -> str:
    lines = (RES / "zk_stark.csv").read_text(encoding="utf-8").splitlines()
    host = lines[0].lstrip("# ").removeprefix("host: ").replace("; nproc=12", ", 12 threads")
    data = list(csv.DictReader([l for l in lines if not l.startswith("#")]))
    negs = [l.split(",", 4) for l in lines if l.startswith("#NEG")]
    g = rows("zk_log_compliance.csv")[0]
    label = {"conj": "Standard$^a$", "prov": "Provable$^b$"}
    body = [["Groth16, BN254 (Table~\\ref{tab:s-zk-log})", "--", "--", "--", num(float(g["prove_ms"]) / 1e3, 2),
             f"{num(float(g['prove_ms_min']) / 1e3, 2)}--{num(float(g['prove_ms_max']) / 1e3, 2)}", "--",
             num(g["verify_ms_3proc_median_of_medians"], 1), num(float(g["proof_bytes"]) / 1e3, 3), "--"]]
    for cfg in ("conj", "prov"):
        r = next(x for x in data if x["config"] == cfg and x["zk"] == "true" and x["threads"] == "12")
        r1 = next(x for x in data if x["config"] == cfg and x["zk"] == "true" and x["threads"] == "1")
        body.append([label[cfg], r["queries"], f"{num(r['conj_bits'])} / {num(r['unique_decoding_bits'])}",
                     f"$2^{{{r['degree_bits']}}}$", num(r["prove_med_s"], 2),
                     f"{num(r['prove_min_s'], 2)}--{num(r['prove_max_s'], 2)}", num(r1["prove_med_s"], 1),
                     num(r["verify_med_ms"], 1), num(float(r["proof_bytes"]) / 1e3), num(float(r["peak_rss_mb"]) / 1e3, 1)])
    nz = {x["config"]: x for x in data if x["zk"] == "false"}
    rows_stmt = data[0]["rows_statement"]
    rej = {}
    for _, cfg, zk, case, res in negs:
        rej.setdefault(cfg, []).append(res.startswith("rejected") or "accepted (expected)" in res)
    nneg = {c: f"{sum(v)}/{len(v)}" for c, v in rej.items()}
    return table("Patch-compliance statement in Plonky2~1.1.0, a transparent, hash-based proof system (PLONK "
                 "arithmetisation, FRI over the Goldilocks field, Poseidon; zero-knowledge mode), with the trees "
                 "of Table~\\ref{tab:s-zk} rebuilt with Goldilocks Poseidon (\\texttt{zk/stark}). "
                 f"Host: {tex(host)}; Docker. Rate 1/8, 16 grinding bits, FRI arity 16, challenges in the "
                 "quadratic extension ($\\approx2^{128}$). Proving: median and range of 20 proofs on 12 threads, "
                 "and median of 10 on one thread; verification: median of 200 calls; RAM: peak of the whole "
                 "benchmark process. Bits: query-phase security under the up-to-capacity conjecture / in the "
                 "provable unique-decoding regime.",
                 "tab:s-zk-stark", r"@{}lrrrrrrrrr@{}",
                 ["Parameters", "Queries", "Bits", "Rows", "Prove (s)", "Range", "1 thread", "Verify (ms)",
                  "Proof (kB)", "RAM (GB)"], body, size=r"\scriptsize",
                 note="$^a$Plonky2's \\texttt{standard\\_recursion\\_config}. $^b$102 queries and 3 "
                      "permutation challenges; our estimate from the standard FRI bounds, not a formal proof. "
                      f"The statement has {rows_stmt} rows; zero-knowledge blinding pads it to the rows shown. "
                      f"Without blinding it proves in {num(float(nz['conj']['prove_med_s']) * 1e3)} and "
                      f"{num(float(nz['prov']['prove_med_s']) * 1e3)}~ms (proofs of {num(float(nz['conj']['proof_bytes']) / 1e3)} "
                      f"and {num(float(nz['prov']['proof_bytes']) / 1e3)}~kB). Negative cases, both parameter sets: "
                      f"{nneg['conj']} and {nneg['prov']} behaved as expected (six rejected at proving, three by the "
                      "verifier, $v=v_{\\min}$ accepted).")


def _fmt(x: str) -> str:
    v = float(x)
    return num(v, 2) if abs(v) < 10 else num(v, 1) if abs(v) < 100 else num(v)


def _g(x: str) -> str:
    v = float(x)
    return num(v) if v == int(v) else f"{v:g}"


def tornado() -> str:
    body, last = [], None
    for r in rows("sensitivity_tornado.csv"):
        short = {"check_energy_j": "Check: energy", "check_cpu_ms": "Check: CPU time", "unicast_median_days":
                 "Unicast, median", "multicast_hours": "Class~C multicast"}.get(r["output"], tex(r["output_label"]))
        out = f"{short} ({_fmt(r['out_default'])}~{tex(r['output_unit'])})" if r["output"] != last else ""
        last = r["output"]
        body.append([out, tex(r["constant_label"]), f"{_g(r['low'])}--{_g(r['high'])}~{tex(r['constant_unit'])}",
                     f"{_fmt(r['out_low'])} / {_fmt(r['out_high'])}", num(r["swing_pct"])])
    return table("One-at-a-time sensitivity of four headline outputs (\\texttt{sensitivity\\_tornado.py}; ML-DSA-44 "
                 "witnesses, $k{=}4$ of 5, LMS $w{=}8$ operator, EU868 DR0, 1{,}000 devices, hourly uplinks, seed 1). "
                 "Each constant is set to its low and its high value with all others at their defaults, which "
                 "reproduce Tables~\\ref{M-tab:lorawan} and~\\ref{M-tab:energy}. Swing: $|$high$-$low$|$ / default. "
                 "Check: one update check on the device (DR0, Class~A; CPU time on the STM32F407); unicast and multicast: "
                 "delivery of the 19{,}236-B trust-anchor update. The source of each range is in the script and the CSV.",
                 "tab:s-tornado", r"@{}llrrr@{}",
                 ["Output (default)", "Constant", "Range", "Output low / high", "Swing (\\%)"], body, size=r"\scriptsize")


def radio_sweep() -> str:
    body = []
    for r in rows("sensitivity_radio.csv"):
        if r["dr"] != "0":
            continue
        d = lambda c, k=1: num(r[c], k) if r[c] else "--"
        cn = {"baseline": "Defaults", "rx_current": "RX current", "tx_current": "TX current", "voltage": "Voltage",
              "payload": "Payload", "duty": "Duty cycle"}
        body.append([cn.get(r["constant"], tex(r["constant"])), "--" if r["constant"] == "baseline" else tex(r["setting"]), r["data_bytes_per_frame"], r["frames"],
                     d("e_class_a_piggyback_j"), d("e_class_a_dedicated_j"), d("e_class_c_j"),
                     d("unicast_median_days"), d("multicast_hours")])
    return table("Radio constants for the 19{,}236-B ML-DSA-44 trust-anchor update at DR0 (1{,}000 devices; "
                 "\\texttt{results/sensitivity\\_radio.csv}, which also has DR3 and DR5). Energies in J per device: "
                 "Class~A with frames on uplinks the device sends anyway (piggyback) or on dedicated uplinks, and "
                 "Class~C. Delivery: median unicast days and Class~C multicast hours; -- where the constant does not "
                 "affect delivery. Currents: SX1261/2 datasheet Table 3-5 (RX) and 3-6 (TX); energy is current $\\times$ "
                 "voltage $\\times$ time with the current held constant, which overstates the effect of voltage behind a "
                 "DC-DC converter.",
                 "tab:s-radio", r"@{}llrrrrrrr@{}",
                 ["Constant", "Setting", "B/frame", "Frames", "A pig.", "A ded.", "C", "Unicast (d)", "Multic. (h)"],
                 body, size=r"\scriptsize")


def freshness() -> str:
    names = {"per_device": "Per device", "per_device_lms_witnesses": "Per device, LMS witnesses$^\\ast$"}
    body = []
    for r in rows("freshness_nonce.csv"):
        if r["variant"] == "batched" and r["batch_size"] == "1":
            continue
        label = names.get(r["variant"], f"Batch of {num(r['batch_size'])}")
        body.append([label, num(r["shared_bytes"]), num(r["unicast_bytes"]),
                     f"{num(r['dr0_unicast_frames'])} / {num(r['dr0_total_frames'])}", num(r["device_sha256_blocks"]),
                     num(r["device_ms_168mhz"], 2), num(float(r["witness_signatures_per_1000_checks"]), 1),
                     num(float(r["gateway_dr0_airtime_s_per_1000_checks"]) / 3600, 1)])
    return table("Challenge-response freshness for devices without a clock (\\texttt{freshness\\_nonce.py}; "
                 "$k{=}4$ of 5 ML-DSA-44 witnesses, $s{=}2^{20}$). The device sends a 16-B nonce on an uplink; "
                 "witnesses sign (latest cosigned checkpoint, nonce), or, batched, (checkpoint, Merkle root of the "
                 "batch's nonces) once per batch. Shared: the $k$ signatures, which a gateway can multicast to a "
                 "batch; unicast: per-device bytes (signatures, or index, batch size and inclusion proof). Frames: "
                 "EU868 DR0, 51-B payload (unicast / total). Device time: $k$ ML-DSA-44 verifications (pqm4) plus "
                 "the SHA-256 blocks, at 168~MHz. Gateway airtime: DR0, per 1{,}000 checks, unicast parts plus one "
                 "multicast of the shared part per batch.",
                 "tab:s-fresh", r"@{}lrrrrrrr@{}",
                 ["Variant", "Shared (B)", "Unicast (B)", "Frames", "Blocks", "Device (ms)", "Sigs/1k", "Airtime (h)"],
                 body, size=r"\scriptsize",
                 note="$^\\ast$Witnesses with LMS cosigning keys answer with a second, stateless ML-DSA-44 key, "
                      "so devices store $n\\times1{,}312$~B more.")


def main() -> None:
    parts = {"attacks": attack_notes(), "lorawan": lorawan(), "catchup": catchup(), "lms": lms_height(),
             "safety": gateway_safety(), "splits": gateway_splits(), "frozen": frozen(),
             "freshbudget": fresh_budget(), "freshdev": fresh_devices(), "gateway": gateway_costs(), "deadline": deadline(),
             "revocation": revocation(), "quorum": quorum(), "zk": zk(), "gas": gas(),
             "deadlineseeds": deadline_seeds(), "composed": composed(), "commitment": commitment(), "commitper": commitment_per(),
             "freshsens": fresh_sensitivity(), "freshchg": fresh_changing(),
             "loss": lorawan_loss(), "frag": fragmentation(), "breakeven": breakeven(),
             "uplink": uplink_sweep(), "classb": classb(), "adr": lorawan_adr(), "gateways": lorawan_gateways(), "zklog": zk_log(), "zkstark": zk_stark(), "fresh": freshness(), "tornado": tornado(), "radio": radio_sweep()}
    out = []
    for k, v in parts.items():
        out.append(f"% ---- {k} ----\n\\newcommand{{\\Stab{k}}}{{%\n{v}}}\n")
    OUT.write_text("% Generated by paper/supplement_tables.py from results/*.csv. Do not edit.\n" + "\n".join(out),
                   encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
