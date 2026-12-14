"""Generate the result numbers of the main paper from results/*.csv.

    python paper/results_macros.py   ->  paper/results_macros.tex

main.tex inputs the output and prints every prototype result through a macro (\\Rname, or a
whole table body \\Mtabname), so the text cannot drift from the CSVs written by the experiment
scripts. Each definition is preceded by a comment naming its CSV, column(s) and row selection,
and the arithmetic, if any, that turns them into the printed value. Numbers that do not come
from a CSV (standard sizes, literature values, scenario parameters, hand arithmetic on
constants) stay literal in main.tex.
"""
from __future__ import annotations

import math
import re
import statistics

import csv

from supplement_tables import OUT as _SUPP_OUT, RES, num, rows

OUT = _SUPP_OUT.with_name("results_macros.tex")

# Model constants (not results): the Cortex-M4 cost model of lbi.pq.costs and lbi.iot.radio.
CPB = 4_870          # cycles per SHA-256 block on the Cortex-M4 (lbi.pq.costs.SHA256_BLOCK_CYCLES_M4)
F_M4 = 168e6         # STM32F407 clock (lbi.iot.radio.STM32F407)
DAYS_PER_YEAR = 365.25

_lines: list[str] = []
_names: set[str] = set()


def section(title: str) -> None:
    _lines.append(f"\n% ==== {title} ====")


def m(name: str, value: str, src: str) -> None:
    """Define \\name as value; src documents CSV, column, row selection and arithmetic."""
    assert name.isalpha() and name not in _names, name
    _names.add(name)
    _lines.append(f"% {src}")
    _lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def one(rs: list[dict], **cond: str) -> dict:
    """The single row whose columns equal cond (keys with '|' or spaces passed via **{...})."""
    hit = [r for r in rs if all(r[k] == v for k, v in cond.items())]
    assert len(hit) == 1, (cond, len(hit))
    return hit[0]


def sci(x: float, op: str = r"\times", braces: bool = True) -> str:
    mant, exp = f"{float(x):.1e}".split("e")
    e = int(exp)
    return f"{mant}{op}10^{{{e}}}" if braces else f"{mant}{op}10^{e}"


def f(x: str | float) -> float:
    return float(x)


# ---------------------------------------------------------------------------------------------
# Signature schemes (Table I) and scheme-level numbers
# ---------------------------------------------------------------------------------------------
SCHEMES = {"ed25519": "Ed", "ml-dsa-44": "MldsaA", "ml-dsa-65": "MldsaB", "ml-dsa-87": "MldsaC",
           "falcon-512": "Falcon", "slh-dsa-sha2-128s": "Slh", "lms-m24_h10-w8": "LmsEight",
           "hybrid-ed25519-ml-dsa-44": "Hybrid"}


def schemes() -> None:
    section("Table I: signature schemes (eth_gas.csv, bundle_sizes.csv, sweep_lms_height.csv)")
    gas = rows("eth_gas.csv")
    bs = rows("bundle_sizes.csv")
    lh = rows("sweep_lms_height.csv")
    for s, key in SCHEMES.items():
        if s == "hybrid-ed25519-ml-dsa-44":
            b = one(bs, witness_scheme=s)
            m(f"RschSig{key}", num(f(b["cosig_bytes_total"]) / int(b["k"]) - 12),
              f"bundle_sizes.csv: cosig_bytes_total/k - 12 (Eq. 1: 12 B per cosignature besides the signature) [witness_scheme={s}]")
        else:
            g = one(gas, operation="register + publish vendor signature", sig_scheme=s)
            m(f"RschSig{key}", num(g["sig_bytes"]), f"eth_gas.csv: sig_bytes [operation=register + publish vendor signature, sig_scheme={s}]")
    r = one(lh, h="10", w="4")
    m("RschSigLmsFour", num(r["sig_bytes"]), "sweep_lms_height.csv: sig_bytes [h=10, w=4]")
    for s, key in SCHEMES.items():
        b = one(bs, witness_scheme=s)
        cyc = f(b["witness_verify_cycles_m4"]) / int(b["k"])
        m(f"RschCyc{key}", num(cyc), f"bundle_sizes.csv: witness_verify_cycles_m4/k [witness_scheme={s}]")
        if s != "lms-m24_h10-w8":
            m(f"RschMs{key}", num(cyc / F_M4 * 1e3, 1),
              f"bundle_sizes.csv: witness_verify_cycles_m4/k / 168 MHz, in ms [witness_scheme={s}]")
    for w, key in (("4", "LmsFour"), ("8", "LmsEight")):
        r = one(lh, h="10", w=w)
        m(f"RschMs{key}", num(r["verify_ms_expected"], 1), f"sweep_lms_height.csv: verify_ms_expected [h=10, w={w}]")
        m(f"RschMaxMs{key}", num(r["verify_ms_max"], 1), f"sweep_lms_height.csv: verify_ms_max [h=10, w={w}]")
    r = one(lh, h="10", w="8")
    m("RlmsMaxOverExp", num(f(r["verify_ms_max"]) / f(r["verify_ms_expected"]), 1),
      "sweep_lms_height.csv: verify_ms_max / verify_ms_expected [h=10, w=8]")


# ---------------------------------------------------------------------------------------------
# LMS key lifecycle (Sec. III-C)
# ---------------------------------------------------------------------------------------------
def lms_lifecycle() -> None:
    section("LMS tree height, key generation and rotation (sweep_lms_height.csv, lms_keygen.csv, rotation_catchup.csv)")
    lh = rows("sweep_lms_height.csv")
    h5, h10, h20 = (one(lh, h=h, w="8") for h in ("5", "10", "20"))
    m("RlmsSigBytesPerLevel", num((f(h10["sig_bytes"]) - f(h5["sig_bytes"])) / 5),
      "sweep_lms_height.csv: (sig_bytes[h=10] - sig_bytes[h=5]) / 5 [w=8]")
    m("RlmsBlocksPerLevel", num((f(h10["verify_blocks"]) - f(h5["verify_blocks"])) / 5),
      "sweep_lms_height.csv: (verify_blocks[h=10] - verify_blocks[h=5]) / 5, both measured [w=8]")
    m("RlmsSigExtraHtwenty", num(f(h20["sig_bytes"]) - f(h10["sig_bytes"])),
      "sweep_lms_height.csv: sig_bytes[h=20] - sig_bytes[h=10] [w=8]")
    m("RlmsBlocksExtraHtwenty", num(f(h20["verify_blocks"]) - f(h10["verify_blocks"])),
      "sweep_lms_height.csv: verify_blocks[h=20] - verify_blocks[h=10] [w=8]")
    m("RlmsMsExtraHtwenty", num(f(h20["verify_ms_m4"]) - f(h10["verify_ms_m4"]), 1),
      "sweep_lms_height.csv: verify_ms_m4[h=20] - verify_ms_m4[h=10] [w=8]")
    m("RlmsKeygenHashesHtwenty", sci(one(lh, h="20", w="4")["keygen_hash_calls"], r"\cdot", braces=False),
      "sweep_lms_height.csv: keygen_hash_calls [h=20, w=4]")
    kg = rows("lms_keygen.csv")
    oss = "liboqs-openssl 0.17.0"

    def measured(w: str) -> float:
        return statistics.median(f(r["wall_s"]) for r in kg if r["kind"] == "measured" and r["implementation"] == oss
                                 and r["n"] == "32" and r["w"] == w and r["h"] == "20")

    def scaled(w: str, h: str) -> float:
        hit = [r for r in kg if r["kind"] == "extrapolated" and r["implementation"] == oss and r["n"] == "24"
               and r["w"] == w and r["h"] == h and r["method"].endswith("scaled per SHA-256 compression")]
        assert len(hit) == 1, (w, h, len(hit))
        return f(hit[0]["wall_s"])
    m("RkeygenMeasWfourS", num(measured("4")),
      f"lms_keygen.csv: median wall_s, in s [kind=measured, implementation={oss}, n=32, w=4, h=20]")
    m("RkeygenMeasWeightMin", num(measured("8") / 60),
      f"lms_keygen.csv: median wall_s, in min [kind=measured, implementation={oss}, n=32, w=8, h=20]")
    m("RkeygenScaledWfourMin", num(scaled("4", "20") / 60, 1),
      f"lms_keygen.csv: wall_s, in min [kind=extrapolated, implementation={oss}, n=24, w=4, h=20, scaled per SHA-256 compression]")
    m("RkeygenScaledWeightMin", num(scaled("8", "20") / 60),
      f"lms_keygen.csv: wall_s, in min [kind=extrapolated, implementation={oss}, n=24, w=8, h=20, scaled per SHA-256 compression]")
    m("RkeygenScaledWfourHtwentyfiveH", num(scaled("4", "25") / 3600, 1),
      f"lms_keygen.csv: wall_s, in h [kind=extrapolated, implementation={oss}, n=24, w=4, h=25, scaled per SHA-256 compression]")
    m("RkeygenScaledWeightHtwentyfiveH", num(scaled("8", "25") / 3600, 1),
      f"lms_keygen.csv: wall_s, in h [kind=extrapolated, implementation={oss}, n=24, w=8, h=25, scaled per SHA-256 compression]")
    rc = rows("rotation_catchup.csv")[0]
    m("RrotExtraKB", num(f(rc["extra_total_bytes"]) / 1e3, 1), "rotation_catchup.csv: extra_total_bytes / 1000 (single row)")
    m("RrotPackageBytes", num(rc["rotation_package_bytes"]), "rotation_catchup.csv: rotation_package_bytes (single row)")


# ---------------------------------------------------------------------------------------------
# Device-side bundle (Table IV) and proofs
# ---------------------------------------------------------------------------------------------
BUNDLE_NAMES = {"ed25519": "Ed25519", "ml-dsa-44": "ML-DSA-44", "ml-dsa-65": "ML-DSA-65", "ml-dsa-87": "ML-DSA-87",
                "falcon-512": r"Falcon-512$^\dagger$", "slh-dsa-sha2-128s": r"SLH-DSA-SHA2-128s$^\dagger$",
                "lms-m24_h10-w8": r"LMS SHA-256/192 $w{=}8$$^\ddagger$",
                "hybrid-ed25519-ml-dsa-44": "Hybrid Ed25519+ML-DSA-44"}


def bundle() -> None:
    section("Checkpoint adoption and proofs, Table IV (bundle_sizes.csv; operator LMS w=8, k=4, s=2^20)")
    bs = rows("bundle_sizes.csv")
    body = []
    for r in bs:
        body.append(" & ".join([BUNDLE_NAMES[r["witness_scheme"]], num(r["cosig_bytes_total"]), num(r["adopt_bytes"]),
                                num(f(r["witness_verify_cycles_m4"]) / F_M4 * 1e3, 1)]) + r" \\")
    _lines.append("% Table IV body. bundle_sizes.csv, one row per witness_scheme in CSV order: cosig_bytes_total, "
                  "adopt_bytes, witness_verify_cycles_m4 / 168 MHz (ms)")
    _lines.append("\\newcommand{\\Mtabbundle}{%\n" + "\n".join(body) + "}")
    _names.add("Mtabbundle")
    for s, key in SCHEMES.items():
        r = one(bs, witness_scheme=s)
        if key in ("Ed", "MldsaA", "MldsaC", "LmsEight"):
            m(f"RadoptBytes{key}", num(r["adopt_bytes"]), f"bundle_sizes.csv: adopt_bytes [witness_scheme={s}]")
        if key in ("Ed", "MldsaA", "MldsaC", "LmsEight", "Falcon"):
            m(f"RadoptMs{key}", num(f(r["witness_verify_cycles_m4"]) / F_M4 * 1e3, 1),
              f"bundle_sizes.csv: witness_verify_cycles_m4 / 168 MHz, in ms [witness_scheme={s}]")
    r = one(bs, witness_scheme="ml-dsa-44")
    m("RadoptKBMldsaA", num(f(r["adopt_bytes"]) / 1e3, 1), "bundle_sizes.csv: adopt_bytes / 1000 [witness_scheme=ml-dsa-44]")
    m("RadoptRatioMldsaA", num(f(r["adopt_bytes"]) / f(one(bs, witness_scheme="ed25519")["adopt_bytes"]), 1),
      "bundle_sizes.csv: adopt_bytes [witness_scheme=ml-dsa-44] / [witness_scheme=ed25519]")
    m("RadoptMsIntMldsaA", num(f(r["witness_verify_cycles_m4"]) / F_M4 * 1e3),
      "bundle_sizes.csv: witness_verify_cycles_m4 / 168 MHz, in ms, no decimals [witness_scheme=ml-dsa-44]")
    m("RcosigKBMldsaA", num(f(r["cosig_bytes_total"]) / 1e3, 1), "bundle_sizes.csv: cosig_bytes_total / 1000 [witness_scheme=ml-dsa-44]")
    m("RopSigBytes", num(r["operator_sig_bytes"]), "bundle_sizes.csv: operator_sig_bytes [witness_scheme=ml-dsa-44; equal in all rows]")
    m("RconsBytes", num(r["consistency_bytes"]), "bundle_sizes.csv: consistency_bytes [witness_scheme=ml-dsa-44; equal in all rows]")
    m("RinclBytes", num(r["inclusion_bytes"]), "bundle_sizes.csv: inclusion_bytes [witness_scheme=ml-dsa-44; equal in all rows]")
    m("RinclBlocks", num(r["inclusion_sha256_blocks"]), "bundle_sizes.csv: inclusion_sha256_blocks [witness_scheme=ml-dsa-44]")
    m("RinclEntryBlocks", num(f(r["inclusion_sha256_blocks"]) - 2 * f(r["inclusion_bytes"]) / 32),
      "bundle_sizes.csv: inclusion_sha256_blocks - 2 * inclusion_bytes/32 (two blocks per interior node) [witness_scheme=ml-dsa-44]")
    m("RentryBytes", num(r["entry_bytes"]), "bundle_sizes.csv: entry_bytes (manifest + ML-DSA-44 vendor signature) [witness_scheme=ml-dsa-44]")
    cm = one(rows("lorawan_commitment.csv"), dr="0", devices="1000", setup_frames="3")
    dr0 = int(cm["data_bytes_per_frame"])
    m("RentryFramesDRzero", num(math.ceil(f(r["entry_bytes"]) / dr0)),
      "ceil(bundle_sizes.csv: entry_bytes / lorawan_commitment.csv: data_bytes_per_frame [dr=0, devices=1000, setup_frames=3])")
    m("RnonrevBytes", num(r["nonrevocation_bytes"]), "bundle_sizes.csv: nonrevocation_bytes [witness_scheme=ml-dsa-44]")
    m("RnonrevSiblings", num((f(r["nonrevocation_bytes"]) - 32) / 32),
      "bundle_sizes.csv: (nonrevocation_bytes - 32-B bitmap of D=256 bits) / 32 [witness_scheme=ml-dsa-44]")
    m("RnonrevBlocks", num(r["nonrevocation_sha256_blocks"]), "bundle_sizes.csv: nonrevocation_sha256_blocks [witness_scheme=ml-dsa-44]")
    m("RnonrevMs", num(f(r["nonrevocation_sha256_blocks"]) * CPB / F_M4 * 1e3, 1),
      "bundle_sizes.csv: nonrevocation_sha256_blocks * 4,870 cycles / 168 MHz, in ms [witness_scheme=ml-dsa-44]")
    pb = f(r["inclusion_sha256_blocks"]) + f(r["nonrevocation_sha256_blocks"])
    m("RproofsBlocks", num(pb), "bundle_sizes.csv: inclusion_sha256_blocks + nonrevocation_sha256_blocks [witness_scheme=ml-dsa-44]")
    m("RproofsMs", num(pb * CPB / F_M4 * 1e3, 1),
      "bundle_sizes.csv: (inclusion_sha256_blocks + nonrevocation_sha256_blocks) * 4,870 cycles / 168 MHz, in ms")
    m("RproofsBytes", num(f(r["inclusion_bytes"]) + f(r["nonrevocation_bytes"])),
      "bundle_sizes.csv: inclusion_bytes + nonrevocation_bytes [witness_scheme=ml-dsa-44]")
    m("RadoptBlocks", num(r["adopt_sha256_blocks"]), "bundle_sizes.csv: adopt_sha256_blocks [witness_scheme=ml-dsa-44]")
    lms = one(bs, witness_scheme="lms-m24_h10-w8")
    m("RadoptBlocksLmsEight", num(lms["adopt_sha256_blocks"]), "bundle_sizes.csv: adopt_sha256_blocks [witness_scheme=lms-m24_h10-w8]")
    m("RlmsWitnessBlocksMetered", num(lms["witness_sha256_blocks_metered"]),
      "bundle_sizes.csv: witness_sha256_blocks_metered [witness_scheme=lms-m24_h10-w8]")
    ed = one(bs, witness_scheme="ed25519")
    m("RskipOpSigBytes", num(f(ed["adopt_bytes"]) - f(ed["adopt_bytes_skip_opsig"])),
      "bundle_sizes.csv: adopt_bytes - adopt_bytes_skip_opsig [witness_scheme=ed25519; equal in all rows]")
    falcon, ml87, slh = (one(bs, witness_scheme=s) for s in ("falcon-512", "ml-dsa-87", "slh-dsa-sha2-128s"))
    m("RadoptKBIntFalcon", num(f(falcon["adopt_bytes"]) / 1e3), "bundle_sizes.csv: adopt_bytes / 1000, no decimals [witness_scheme=falcon-512]")
    m("RadoptKBIntMldsaC", num(f(ml87["adopt_bytes"]) / 1e3), "bundle_sizes.csv: adopt_bytes / 1000, no decimals [witness_scheme=ml-dsa-87]")
    m("RadoptKBIntSlh", num(f(slh["adopt_bytes"]) / 1e3), "bundle_sizes.csv: adopt_bytes / 1000, no decimals [witness_scheme=slh-dsa-sha2-128s]")
    m("RresignGB", num(f(r["log_size"]) * f(one(rows("eth_gas.csv"), operation="register + publish vendor signature",
                                                  sig_scheme="ml-dsa-44")["sig_bytes"]) / 1e9, 1),
      "bundle_sizes.csv: log_size [witness_scheme=ml-dsa-44] * eth_gas.csv: sig_bytes [sig_scheme=ml-dsa-44] / 1e9")


# ---------------------------------------------------------------------------------------------
# Update check: radio, CPU and energy (Table V)
# ---------------------------------------------------------------------------------------------
ENERGY_NAMES = {"ed25519": "Ed25519", "ml-dsa-44": "ML-DSA-44", "ml-dsa-65": "ML-DSA-65", "ml-dsa-87": "ML-DSA-87",
                "falcon-512": r"Falcon-512$^\dagger$", "slh-dsa-sha2-128s": r"SLH-DSA-128s$^\dagger$",
                "lms-m24_h10-w8": r"LMS $w{=}8$", "hybrid-ed25519-ml-dsa-44": "Hybrid Ed25519+ML-DSA-44"}
SF12, SF7, BLE = "LoRaWAN EU868 DR0 (SF12)", "LoRaWAN EU868 DR5 (SF7)", "BLE 1M (notifications)"
NRF, STM = "nRF52840 @64 MHz", "STM32F407 @168 MHz"


def energy() -> None:
    section("One update check, Table V (device_energy.csv; operator lms-m24_h10-w8)")
    de = [r for r in rows("device_energy.csv") if r["operator"] == "lms-m24_h10-w8"]
    body = []
    for r in de:
        body.append(" & ".join([ENERGY_NAMES[r["witness"]], num(r["bytes"]), num(r[f"{SF12}|frames"]),
                                num(r[f"{SF12}|airtime_s"]), num(f(r[f"{SF12}|rx_mj"]) / 1e3, 2),
                                num(r[f"{SF7}|frames"]), num(r[f"{SF7}|rx_mj"]), num(r[f"{BLE}|rx_mj"], 2),
                                num(r[f"{NRF}|cpu_mj"], 2), num(r[f"{STM}|cpu_ms"])]) + r" \\")
    _lines.append("% Table V body. device_energy.csv [operator=lms-m24_h10-w8], one row per witness in CSV order: bytes, "
                  f"{SF12}|frames, |airtime_s, |rx_mj/1000 (J), {SF7}|frames, |rx_mj (mJ), {BLE}|rx_mj, "
                  f"{NRF}|cpu_mj, {STM}|cpu_ms")
    _lines.append("\\newcommand{\\Mtabenergy}{%\n" + "\n".join(body) + "}")
    _names.add("Mtabenergy")
    w = {r["witness"]: r for r in de}
    ml, ed = w["ml-dsa-44"], w["ed25519"]
    sel = "device_energy.csv [operator=lms-m24_h10-w8, witness=ml-dsa-44]"
    m("RchkFramesSFtwelve", num(ml[f"{SF12}|frames"]), f"{sel}: {SF12}|frames")
    m("RchkAirSFtwelve", num(ml[f"{SF12}|airtime_s"]), f"{sel}: {SF12}|airtime_s")
    m("RchkJSFtwelve", num(f(ml[f"{SF12}|rx_mj"]) / 1e3, 1), f"{sel}: {SF12}|rx_mj / 1000")
    m("RchkCpuMJnrf", num(ml[f"{NRF}|cpu_mj"], 1), f"{sel}: {NRF}|cpu_mj")
    m("RchkDedJ", num(ml[f"{SF12}|class_a_dedicated_j"], 1), f"{sel}: {SF12}|class_a_dedicated_j")
    m("RchkDedMinH", num(ml[f"{SF12}|class_a_dedicated_min_hours"], 1), f"{sel}: {SF12}|class_a_dedicated_min_hours")
    m("RchkClassCJ", num(ml[f"{SF12}|class_c_j"], 1), f"{sel}: {SF12}|class_c_j")
    for s, key in (("ml-dsa-44", "MldsaA"), ("falcon-512", "Falcon"), ("lms-m24_h10-w8", "LmsEight")):
        m(f"RchkRatio{key}", num(f(w[s][f"{SF12}|rx_mj"]) / f(ed[f"{SF12}|rx_mj"]), 1),
          f"device_energy.csv: {SF12}|rx_mj [witness={s}] / [witness=ed25519] (operator=lms-m24_h10-w8)")
    m("RchkBleMJ", num(ml[f"{BLE}|rx_mj"], 1), f"{sel}: {BLE}|rx_mj")
    m("RchkStmMs", num(ml[f"{STM}|cpu_ms"]), f"{sel}: {STM}|cpu_ms")
    m("RchkStmMsSkipOp", num(ml[f"skipop_{STM}|cpu_ms"]), f"{sel}: skipop_{STM}|cpu_ms")
    m("RopVerifyMsStm", num(f(ml[f"{STM}|cpu_ms"]) - f(ml[f"skipop_{STM}|cpu_ms"])),
      f"{sel}: {STM}|cpu_ms - skipop_{STM}|cpu_ms (operator-signature check on our checkpoint)")
    m("RchkMinDelivHEd", num(f(ed[f"{SF12}|min_delivery_s"]) / 3600, 1),
      f"device_energy.csv [operator=lms-m24_h10-w8, witness=ed25519]: {SF12}|min_delivery_s / 3600")
    m("RchkMinDelivHMldsaA", num(f(ml[f"{SF12}|min_delivery_s"]) / 3600, 1), f"{sel}: {SF12}|min_delivery_s / 3600")
    cm = one(rows("lorawan_commitment.csv"), dr="0", devices="1000", setup_frames="3")
    img = math.ceil(100_000 / int(cm["data_bytes_per_frame"]))
    m("RimageFramesSFtwelve", num(img),
      "ceil(100 kB / lorawan_commitment.csv: data_bytes_per_frame [dr=0, devices=1000, setup_frames=3])")
    m("RchkOverImagePct", num(f(ml[f"{SF12}|frames"]) / img * 100), f"{sel}: {SF12}|frames / RimageFramesSFtwelve * 100")

    section("Operator Winternitz parameter (winternitz_breakeven.csv, cycles_per_block=4870)")
    wb = rows("winternitz_breakeven.csv")
    met_n, met_s = (one(wb, operator_blocks_basis="metered", cycles_per_block="4870", platform=p) for p in (NRF, STM))
    exp_n, exp_s = (one(wb, operator_blocks_basis="expected", cycles_per_block="4870", platform=p) for p in (NRF, STM))
    m("RwSavedBytes", num(met_n["delta_bytes_w4_minus_w8"]), "winternitz_breakeven.csv: delta_bytes_w4_minus_w8")
    m("RwCpuMJnrf", num(met_n["delta_cpu_mj"], 1), f"winternitz_breakeven.csv: delta_cpu_mj [metered, 4870, {NRF}]")
    m("RwCpuMsStm", num(met_s["delta_cpu_ms"]), f"winternitz_breakeven.csv: delta_cpu_ms [metered, 4870, {STM}]")
    m("RwCpuMJstm", num(met_s["delta_cpu_mj"], 1), f"winternitz_breakeven.csv: delta_cpu_mj [metered, 4870, {STM}]")
    m("RwBreakNrf", num(met_n["breakeven_uj_per_byte"], 1), f"winternitz_breakeven.csv: breakeven_uj_per_byte [metered, 4870, {NRF}]")
    m("RwBreakStm", num(met_s["breakeven_uj_per_byte"], 1), f"winternitz_breakeven.csv: breakeven_uj_per_byte [metered, 4870, {STM}]")
    m("RwBreakNrfExp", num(exp_n["breakeven_uj_per_byte"], 1), f"winternitz_breakeven.csv: breakeven_uj_per_byte [expected, 4870, {NRF}]")
    m("RwBreakStmExp", num(exp_s["breakeven_uj_per_byte"], 1), f"winternitz_breakeven.csv: breakeven_uj_per_byte [expected, 4870, {STM}]")
    m("RuJBsfSeven", num(met_n["SF7|uj_per_byte"]), "winternitz_breakeven.csv: SF7|uj_per_byte (equal in all rows)")
    m("RmJBsfTwelve", num(f(met_n["SF12|uj_per_byte"]) / 1e3, 2), "winternitz_breakeven.csv: SF12|uj_per_byte / 1000 (equal in all rows)")
    m("RuJBnbiot", num(met_n["NB-IoT|uj_per_byte"]), "winternitz_breakeven.csv: NB-IoT|uj_per_byte (equal in all rows)")
    m("RuJBble", num(met_n["BLE|uj_per_byte"], 2), "winternitz_breakeven.csv: BLE|uj_per_byte (equal in all rows)")
    m("RuJBzigbee", num(met_n["802.15.4|uj_per_byte"], 1), "winternitz_breakeven.csv: 802.15.4|uj_per_byte (equal in all rows)")


# ---------------------------------------------------------------------------------------------
# Sensitivity (sweep_*.csv)
# ---------------------------------------------------------------------------------------------
def sensitivity() -> None:
    section("Quorum, log size, revocation and amortisation (sweep_quorum.csv, sweep_logsize.csv, sweep_revocation.csv, sweep_amortisation.csv)")
    q = rows("sweep_quorum.csv")
    e54, e55 = one(q, n="5", k="4", witness_scheme="ed25519"), one(q, n="5", k="5", witness_scheme="ed25519")
    a54, a55 = one(q, n="5", k="4", witness_scheme="ml-dsa-44"), one(q, n="5", k="5", witness_scheme="ml-dsa-44")
    a75 = one(q, n="7", k="5", witness_scheme="ml-dsa-44")
    m("RqCosigBytesEd", num(f(e55["adopt_bytes"]) - f(e54["adopt_bytes"])),
      "sweep_quorum.csv: adopt_bytes [n=5, k=5] - [n=5, k=4] (witness_scheme=ed25519)")
    m("RqCosigBytesMldsaA", num(f(a55["adopt_bytes"]) - f(a54["adopt_bytes"])),
      "sweep_quorum.csv: adopt_bytes [n=5, k=5] - [n=5, k=4] (witness_scheme=ml-dsa-44)")
    m("RqCosigMsMldsaA", num(f(a55["witness_verify_ms"]) - f(a54["witness_verify_ms"]), 1),
      "sweep_quorum.csv: witness_verify_ms [n=5, k=5] - [n=5, k=4] (witness_scheme=ml-dsa-44)")
    m("RqSevenAdoptKB", num((f(a75["adopt_bytes"]) - f(a54["adopt_bytes"])) / 1e3, 1),
      "sweep_quorum.csv: adopt_bytes [n=7, k=5] - [n=5, k=4], / 1000 (witness_scheme=ml-dsa-44; both f=2)")
    m("RqSevenKeysKB", num((f(a75["device_key_bytes"]) - f(a54["device_key_bytes"])) / 1e3, 1),
      "sweep_quorum.csv: device_key_bytes [n=7, k=5] - [n=5, k=4], / 1000 (witness_scheme=ml-dsa-44)")
    ls = rows("sweep_logsize.csv")
    l10, l20, l32 = (one(ls, log2_size=x) for x in ("10", "20", "32"))
    m("RinclBytesSten", num(l10["inclusion_bytes"]), "sweep_logsize.csv: inclusion_bytes [log2_size=10]")
    m("RinclBytesSthirtytwo", num(l32["inclusion_bytes"]), "sweep_logsize.csv: inclusion_bytes [log2_size=32]")
    m("RinclMsSten", num(l10["inclusion_ms_m4"], 1), "sweep_logsize.csv: inclusion_ms_m4 [log2_size=10]")
    m("RinclMsSthirtytwo", num(l32["inclusion_ms_m4"], 1), "sweep_logsize.csv: inclusion_ms_m4 [log2_size=32]")
    m("RconsWorstBytes", num(l20["worst_consistency_bytes_bound"]), "sweep_logsize.csv: worst_consistency_bytes_bound [log2_size=20]")
    rv = rows("sweep_revocation.csv")
    for rev, key in (("1000", "Kilo"), ("10000", "TenKilo")):
        rr = [r for r in rv if r["revoked"] == rev]
        blocks = {r["sha256_blocks"] for r in rr}
        ms = {r["verify_ms_m4"] for r in rr}
        assert len(blocks) == 1 and len(ms) == 1, (rev, blocks, ms)
        m(f"RrevBlocks{key}", num(rr[0]["sha256_blocks"]), f"sweep_revocation.csv: sha256_blocks [revoked={rev}; equal for every depth]")
        m(f"RrevMs{key}", num(rr[0]["verify_ms_m4"], 1), f"sweep_revocation.csv: verify_ms_m4 [revoked={rev}; equal for every depth]")
        pb = [f(r["proof_bytes_mean"]) for r in rr]
        m(f"RrevProof{key}", f"{num(min(pb))}--{num(max(pb))}",
          f"sweep_revocation.csv: min--max of proof_bytes_mean over depth [revoked={rev}]")
    am = rows("sweep_amortisation.csv")
    a100 = one(am, witness_scheme="ml-dsa-44", checks_per_adoption="100")
    m("RamHalfBytes", num(a100["m_half_bytes"]), "sweep_amortisation.csv: m_half_bytes [witness_scheme=ml-dsa-44]")
    m("RamHalfMs", num(a100["m_half_ms"]), "sweep_amortisation.csv: m_half_ms [witness_scheme=ml-dsa-44]")
    m("RamHundredBytes", num(a100["bytes_per_check"]), "sweep_amortisation.csv: bytes_per_check [witness_scheme=ml-dsa-44, checks_per_adoption=100]")
    m("RamHundredMs", num(a100["ms_per_check"], 1), "sweep_amortisation.csv: ms_per_check [witness_scheme=ml-dsa-44, checks_per_adoption=100]")


# ---------------------------------------------------------------------------------------------
# Migration: fleet lead time and LoRaWAN delivery (Table III)
# ---------------------------------------------------------------------------------------------
LORA_NAMES = {"ed25519": "Ed25519 (classical ref.)", "falcon-512": r"Falcon-512$^\dagger$", "lms-m24_h10-w8": r"LMS $w{=}8$",
              "ml-dsa-44": "ML-DSA-44", "hybrid-ed25519-ml-dsa-44": "Hybrid Ed25519+ML-DSA-44", "ml-dsa-65": "ML-DSA-65",
              "ml-dsa-87": "ML-DSA-87", "slh-dsa-sha2-128s": r"SLH-DSA-128s$^\dagger$"}


def migration() -> None:
    section("Lead time before Q-day (fleet_deadline_q.csv, fleet_deadline_seeds.csv)")
    dq = rows("fleet_deadline_q.csv")

    def lead(dist: str, mean: str, sigma: str = "") -> float:
        return f(one(dq, dist=dist, mean_days=mean, sigma=sigma, dormant="0.0")["lead_999_days"])
    m("RfleetDevices", num(dq[0]["devices"]), "fleet_deadline_q.csv: devices (equal in all rows)")
    m("RleadPeriodicMax", num(max(f(r["lead_999_days"]) for r in dq if r["dist"] == "periodic" and r["dormant"] == "0.0")),
      "fleet_deadline_q.csv: max lead_999_days [dist=periodic, dormant=0.0]")
    m("RleadExpSeven", num(lead("poisson", "7")), "fleet_deadline_q.csv: lead_999_days [dist=poisson, mean_days=7, dormant=0.0]")
    m("RleadExpThirty", num(lead("poisson", "30")), "fleet_deadline_q.csv: lead_999_days [dist=poisson, mean_days=30, dormant=0.0]")
    m("RleadLogOneDays", num(lead("lognormal", "1", "1.5")),
      "fleet_deadline_q.csv: lead_999_days [dist=lognormal, mean_days=1, sigma=1.5, dormant=0.0]")
    m("RleadLogSevenYears", num(lead("lognormal", "7", "1.5") / DAYS_PER_YEAR, 1),
      "fleet_deadline_q.csv: lead_999_days / 365.25 [dist=lognormal, mean_days=7, sigma=1.5, dormant=0.0]")
    m("RleadLogThirtyYears", num(lead("lognormal", "30", "1.5") / DAYS_PER_YEAR),
      "fleet_deadline_q.csv: lead_999_days / 365.25 [dist=lognormal, mean_days=30, sigma=1.5, dormant=0.0]")
    m("RleadSigmaHalfDays", num(lead("lognormal", "7", "0.5")),
      "fleet_deadline_q.csv: lead_999_days [dist=lognormal, mean_days=7, sigma=0.5, dormant=0.0]")
    m("RleadSigmaTwoYears", num(lead("lognormal", "7", "2.0") / DAYS_PER_YEAR),
      "fleet_deadline_q.csv: lead_999_days / 365.25 [dist=lognormal, mean_days=7, sigma=2.0, dormant=0.0]")
    ds = rows("fleet_deadline_seeds.csv")
    qs = ("99", "999")
    ci = max(f(r[f"lead_{x}_ci95"]) / f(r[f"lead_{x}_mean"]) for r in ds for x in qs)
    ext = max(abs(f(r[f"lead_{x}_{e}"]) - f(r[f"lead_{x}_mean"])) / f(r[f"lead_{x}_mean"])
              for r in ds for x in qs for e in ("min", "max"))
    m("RseedsCiPct", num(math.ceil(ci * 100)), "ceil(100 * max over rows and q of fleet_deadline_seeds.csv: lead_q_ci95 / lead_q_mean)")
    m("RseedsExtremePct", num(math.ceil(ext * 100)),
      "ceil(100 * max over rows, q and min/max of fleet_deadline_seeds.csv: |lead_q_min or _max - lead_q_mean| / lead_q_mean)")

    section("LoRaWAN delivery of the trust-anchor update, Table III (lorawan_migration.csv; 1,000 devices, "
            "setup_frames=3, redundancy=0 unless stated)")
    lm = rows("lorawan_migration.csv")

    def mig(s: str, dr: str, setup: str = "3", red: str = "0.0", devices: str = "1000") -> dict:
        return one(lm, witness_scheme=s, dr=dr, devices=devices, setup_frames=setup, redundancy=red)
    body = []
    for s in LORA_NAMES:
        d0, d3, d5 = (mig(s, dr) for dr in ("0", "3", "5"))
        body.append(" & ".join([LORA_NAMES[s], num(d0["bundle_bytes"]), num(d0["frames"])]
                               + [num(d["unicast_median_days"], 1) for d in (d0, d3, d5)]
                               + [num(d["multicast_hours"], 1) for d in (d0, d3, d5)]
                               + [num(d0[c], 1) for c in ("e_class_a_piggyback_j", "e_class_a_dedicated_j", "e_class_c_j")])
                    + r" \\")
    _lines.append("% Table III body. lorawan_migration.csv [devices=1000, setup_frames=3, redundancy=0.0], one row per "
                  "witness_scheme: bundle_bytes, frames (dr=0), unicast_median_days (dr=0,3,5), multicast_hours (dr=0,3,5), "
                  "e_class_a_piggyback_j, e_class_a_dedicated_j, e_class_c_j (dr=0)")
    _lines.append("\\newcommand{\\Mtablorawan}{%\n" + "\n".join(body) + "}")
    _names.add("Mtablorawan")
    for s, key in (("ml-dsa-44", "MldsaA"), ("falcon-512", "Falcon"), ("lms-m24_h10-w8", "LmsEight"), ("ed25519", "Ed")):
        m(f"RupdKB{key}", num(f(mig(s, "0")["bundle_bytes"]) / 1e3, 1), f"lorawan_migration.csv: bundle_bytes / 1000 [witness_scheme={s}]")
    ml0, ml3, ml5, ed0 = mig("ml-dsa-44", "0"), mig("ml-dsa-44", "3"), mig("ml-dsa-44", "5"), mig("ed25519", "0")
    sel = "lorawan_migration.csv [witness_scheme=ml-dsa-44, devices=1000, setup_frames=3, redundancy=0.0"
    m("RloraAirDRzero", num(ml0["frame_airtime_s"], 2), f"{sel}, dr=0]: frame_airtime_s")
    m("RloraFramesDRzero", num(ml0["frames"]), f"{sel}, dr=0]: frames")
    m("RloraFairUseDays", num(math.ceil(f(ml0["frames"]) / 10)), f"ceil({sel}, dr=0]: frames / 10 downlinks a day)")
    m("RloraBoundDays", num(f(ml0["devices"]) * f(ml0["frames"]) * f(ml0["frame_airtime_s"]) / 0.10 / 86400),
      f"{sel}, dr=0]: devices * frames * frame_airtime_s / 10% duty cycle / 86,400 s")
    m("RloraUniMedDRzero", num(ml0["unicast_median_days"]), f"{sel}, dr=0]: unicast_median_days")
    m("RloraUniLastDRzero", num(ml0["unicast_last_days"]), f"{sel}, dr=0]: unicast_last_days")
    m("RloraUniMedDRthree", num(ml3["unicast_median_days"], 1), f"{sel}, dr=3]: unicast_median_days")
    m("RloraUniMedDRfive", num(ml5["unicast_median_days"], 1), f"{sel}, dr=5]: unicast_median_days")
    m("RloraUniMedEd", num(ed0["unicast_median_days"]), "lorawan_migration.csv [witness_scheme=ed25519, devices=1000, setup_frames=3, redundancy=0.0, dr=0]: unicast_median_days")
    m("RloraMcDRzero", num(ml0["multicast_hours"]), f"{sel}, dr=0]: multicast_hours")
    m("RloraMcTenSetup", num(mig("ml-dsa-44", "0", setup="10")["multicast_hours"]),
      "lorawan_migration.csv [witness_scheme=ml-dsa-44, devices=1000, setup_frames=10, redundancy=0.0, dr=0]: multicast_hours")
    m("RloraBroadcastEd", num(f(ed0["frames"]) * f(ed0["frame_airtime_s"]) / 0.10 / 3600, 1),
      "lorawan_migration.csv [witness_scheme=ed25519, dr=0, devices=1000, setup_frames=3]: frames * frame_airtime_s / 10% duty cycle / 3,600 s")
    m("RloraPiggyJ", num(ml0["e_class_a_piggyback_j"], 1), f"{sel}, dr=0]: e_class_a_piggyback_j")
    m("RloraPiggyJInt", num(ml0["e_class_a_piggyback_j"]), f"{sel}, dr=0]: e_class_a_piggyback_j, no decimals")
    m("RloraDedJ", num(ml0["e_class_a_dedicated_j"], 1), f"{sel}, dr=0]: e_class_a_dedicated_j")
    m("RloraDedMinH", num(ml0["class_a_dedicated_min_hours"], 1), f"{sel}, dr=0]: class_a_dedicated_min_hours")
    m("RloraClassCJ", num(ml0["e_class_c_j"], 1), f"{sel}, dr=0]: e_class_c_j")
    m("RloraClassCJInt", num(ml0["e_class_c_j"]), f"{sel}, dr=0]: e_class_c_j, no decimals")
    m("RloraClassCRedJ", num(mig("ml-dsa-44", "0", red="0.25")["e_class_c_j"], 1),
      "lorawan_migration.csv [witness_scheme=ml-dsa-44, devices=1000, setup_frames=3, redundancy=0.25, dr=0]: e_class_c_j")
    for d, key in ((ml3, "DRthree"), (ml5, "DRfive")):
        m(f"RloraPiggyJ{key}", num(d["e_class_a_piggyback_j"], 1), f"{sel}, dr={d['dr']}]: e_class_a_piggyback_j")
        m(f"RloraDedJ{key}", num(d["e_class_a_dedicated_j"], 1), f"{sel}, dr={d['dr']}]: e_class_a_dedicated_j")
        m(f"RloraClassCJ{key}", num(d["e_class_c_j"], 1), f"{sel}, dr={d['dr']}]: e_class_c_j")
    sd = one(rows("lorawan_seeds.csv"), witness_scheme="ml-dsa-44", dr="0")
    m("RloraSeedMean", num(sd["unicast_median_days_mean"], 1), "lorawan_seeds.csv: unicast_median_days_mean [witness_scheme=ml-dsa-44, dr=0]")
    m("RloraSeedCi", num(sd["unicast_median_days_ci95"], 2), "lorawan_seeds.csv: unicast_median_days_ci95 [witness_scheme=ml-dsa-44, dr=0]")
    up = rows("lorawan_uplink_sweep.csv")
    u1 = one(up, bundle="ml-dsa-44", dr="0", uplink_period_h="1")
    m("RloraMcSetupH", num(u1["multicast_setup_hours"]), "lorawan_uplink_sweep.csv: multicast_setup_hours [bundle=ml-dsa-44, dr=0, uplink_period_h=1]")
    m("RloraMcBroadcastH", num(u1["multicast_broadcast_hours"], 1),
      "lorawan_uplink_sweep.csv: multicast_broadcast_hours [bundle=ml-dsa-44, dr=0, uplink_period_h=1]")
    for p, key in (("0.25", "Quarter"), ("24", "Day")):
        r = one(up, bundle="ml-dsa-44", dr="0", uplink_period_h=p)
        m(f"RupUniMed{key}", num(r["unicast_median_days"]), f"lorawan_uplink_sweep.csv: unicast_median_days [bundle=ml-dsa-44, dr=0, uplink_period_h={p}]")
        m(f"RupMc{key}", num(r["multicast_hours"]), f"lorawan_uplink_sweep.csv: multicast_hours [bundle=ml-dsa-44, dr=0, uplink_period_h={p}]")
    m("RupCommitLastMax", num(max(f(r["unicast_last_days"]) for r in up if r["bundle"] == "commitment"), 1),
      "max of lorawan_uplink_sweep.csv: unicast_last_days [bundle=commitment, every dr and uplink_period_h]")
    m("RupCommitLastMin", num(min(f(r["unicast_last_days"]) for r in up if r["bundle"] == "commitment"), 1),
      "min of lorawan_uplink_sweep.csv: unicast_last_days [bundle=commitment, every dr and uplink_period_h]")

    section("Commitment, frame loss, fragmentation (lorawan_commitment.csv, lorawan_per.csv, lorawan_fragmentation.csv)")
    cm = one(rows("lorawan_commitment.csv"), dr="0", devices="1000", setup_frames="3")
    m("RcommitLastH", num(cm["unicast_last_hours"]), "lorawan_commitment.csv: unicast_last_hours [dr=0, devices=1000, setup_frames=3]")
    m("RcommitMedH", num(cm["unicast_median_hours"]), "lorawan_commitment.csv: unicast_median_hours [dr=0, devices=1000, setup_frames=3]")
    m("RcommitBytes", num(cm["bundle_bytes"]), "lorawan_commitment.csv: bundle_bytes [dr=0, devices=1000, setup_frames=3]")
    m("RcommitFramesDRzero", num(cm["frames"]), "lorawan_commitment.csv: frames [dr=0, devices=1000, setup_frames=3]")
    m("RcommitMcH", num(cm["multicast_hours"]), "lorawan_commitment.csv: multicast_hours [dr=0, devices=1000, setup_frames=3]")
    m("RcommitEntryBytes", num(int(cm["bundle_bytes"]) - 8 - 32 * 20),
      "lorawan_commitment.csv: bundle_bytes - 8-B index - 20 x 32-B inclusion proof (2^20-entry log)")
    co = [r for r in rows("fleet_composed.csv") if r["bundle"] == "commitment" and r["dr"] == "0"]
    m("RcommitAddUniDays", num(math.ceil(max(f(r["lead_999_unicast_days"]) - f(r["lead_999_contact_days"]) for r in co))),
      "ceil(max over fleet_composed.csv [bundle=commitment, dr=0] of lead_999_unicast_days - lead_999_contact_days)")
    m("RcommitAddMcDays", num(max(f(r["lead_999_multicast_days"]) - f(r["lead_999_contact_days"]) for r in co), 1),
      "max over fleet_composed.csv [bundle=commitment, dr=0] of lead_999_multicast_days - lead_999_contact_days")
    pr = rows("lorawan_per.csv")
    p0, p5 = one(pr, witness_scheme="ml-dsa-44", dr="0", per="0.0"), one(pr, witness_scheme="ml-dsa-44", dr="0", per="0.05")
    m("RperUniMedFive", num(p5["unicast_median_days"], 1), "lorawan_per.csv: unicast_median_days [witness_scheme=ml-dsa-44, dr=0, per=0.05]")
    m("RperUniMedZero", num(p0["unicast_median_days"], 1), "lorawan_per.csv: unicast_median_days [witness_scheme=ml-dsa-44, dr=0, per=0.0]")
    m("RperRedPct", num(f(p5["mc_redundancy_for_99pct"]) * 100, 1),
      "lorawan_per.csv: mc_redundancy_for_99pct * 100 [witness_scheme=ml-dsa-44, dr=0, per=0.05]")
    fr = rows("lorawan_fragmentation.csv")
    f0 = one(fr, bundle="ml-dsa-44", dr="0", devices="1000", frag_header_bytes="0", setup_frames="3", redundancy="0.0")
    f3 = one(fr, bundle="ml-dsa-44", dr="0", devices="1000", frag_header_bytes="3", setup_frames="3", redundancy="0.0")
    m("RfragPct", num((f(f3["unicast_median_days"]) / f(f0["unicast_median_days"]) - 1) * 100),
      "lorawan_fragmentation.csv: unicast_median_days [frag_header_bytes=3] / [frag_header_bytes=0] - 1, in % "
      "[bundle=ml-dsa-44, dr=0, devices=1000, setup_frames=3, redundancy=0.0]")

    section("Class B multicast (lorawan_classb.csv; ml-dsa-44, 1,000 devices)")
    cb = rows("lorawan_classb.csv")
    b05, c0 = one(cb, dr="0", mode="class_b", periodicity="5"), one(cb, dr="0", mode="class_c")
    b33 = one(cb, dr="3", mode="class_b", periodicity="3")
    m("RcbDelivH", num(b05["delivery_last_hours"], 1), "lorawan_classb.csv: delivery_last_hours [dr=0, mode=class_b, periodicity=5]")
    m("RcbPingS", num(b05["ping_period_s"]), "lorawan_classb.csv: ping_period_s [dr=0, mode=class_b, periodicity=5]")
    m("RcbPingSDRthree", num(b33["ping_period_s"]), "lorawan_classb.csv: ping_period_s [dr=3, mode=class_b, periodicity=3]")
    m("RcbBroadcastH", num(b05["broadcast_hours"], 1), "lorawan_classb.csv: broadcast_hours [dr=0, mode=class_b, periodicity=5]")
    m("RccBroadcastH", num(c0["broadcast_hours"], 1), "lorawan_classb.csv: broadcast_hours [dr=0, mode=class_c]")
    m("RcbJ", num(b05["energy_j"], 1), "lorawan_classb.csv: energy_j [dr=0, mode=class_b, periodicity=5]")
    m("RcbCRatio", num(b05["class_c_over_this"], 1), "lorawan_classb.csv: class_c_over_this [dr=0, mode=class_b, periodicity=5]")
    m("RcbDelivHDRthree", num(b33["delivery_last_hours"], 1), "lorawan_classb.csv: delivery_last_hours [dr=3, mode=class_b, periodicity=3]")
    m("RcbJDRthree", num(b33["energy_j"], 1), "lorawan_classb.csv: energy_j [dr=3, mode=class_b, periodicity=3]")

    section("Data-rate mixes, RX1 and several gateways (lorawan_adr.csv, lorawan_gateways.csv)")
    ad = rows("lorawan_adr.csv")
    m("RadrVdaMed", num(one(ad, mix="vda-1gw", rx2_dr="device", windows="rx2", channels="3")["update_unicast_median_days"]),
      "lorawan_adr.csv: update_unicast_median_days [mix=vda-1gw, rx2_dr=device, windows=rx2, channels=3]")
    m("RadrVdaMedRxtwoDRzero", num(one(ad, mix="vda-1gw", rx2_dr="0", windows="rx2", channels="3")["update_unicast_median_days"]),
      "lorawan_adr.csv: update_unicast_median_days [mix=vda-1gw, rx2_dr=0, windows=rx2, channels=3]")
    m("RadrRxoneMed", num(one(ad, mix="all DR0", rx2_dr="device", windows="rx1+rx2", channels="3")["update_unicast_median_days"]),
      "lorawan_adr.csv: update_unicast_median_days [mix=all DR0, rx2_dr=device, windows=rx1+rx2, channels=3]")
    gw = rows("lorawan_gateways.csv")
    for g, key in (("2", "Two"), ("4", "Four")):
        r = one(gw, mix="all DR0", gateways=g, windows="rx2")
        m(f"RgwUniMed{key}", num(r["update_unicast_median_days"]),
          f"lorawan_gateways.csv: update_unicast_median_days [mix=all DR0, gateways={g}, windows=rx2]")
        m(f"RgwMc{key}", num(r["mc_lowest_hours"]), f"lorawan_gateways.csv: mc_lowest_hours [mix=all DR0, gateways={g}, windows=rx2]")


# ---------------------------------------------------------------------------------------------
# Attacks (Table II) and the executed LM-OTS forgery
# ---------------------------------------------------------------------------------------------
ATTACK_LABELS = {"A1": "Split view (targeted image)", "A2": "Rollback", "A3": "Revoked image (also re-signed)",
                 "A4": "Stolen operator or validator key", "A5": "Byzantine witnesses/validators",
                 "A6": "Quantum forgery of signatures", "A7": "Censorship of all updates", "A8": "Stale LMS state",
                 "A9": "Legacy-history forgery", "A10": "Selective censorship of a patch", "A11": "Revocation removal",
                 "A12": "Withholding witnesses/validators"}
DESIGN_ORDER = ("pqft", "pqft-cl", "b1", "b2", "b2-pq", "b3", "b4")
FOOTNOTE = {("A8", "b1"): r"$^\S$", ("A12", "b3"): r"$^\P$"}   # markers of the table's notes


def _attack_cell(attack: str, design: str, outcome: str, basis: str) -> str:
    star = outcome.endswith("*")
    o = outcome.rstrip("*").replace("X", r"\texttimes")
    if basis == "reasoned":
        o = f"\\textit{{{o}}}"
    o += {"by-construction": "$^c$", "copied": "$^=$"}.get(basis, "")
    if star:
        o += r"$^\ast$"
    return o + FOOTNOTE.get((attack, design), "")


def attacks() -> None:
    section("Attack matrix, Table II (attacks.csv: outcome and basis per attack and design)")
    at = rows("attacks.csv")
    cell = {(r["attack"], r["design"]): (r["outcome"], r["basis"]) for r in at}
    body = []
    for a, label in ATTACK_LABELS.items():
        body.append(" & ".join([a, label] + [_attack_cell(a, d, *cell[(a, d)]) for d in DESIGN_ORDER]) + r" \\")
    _lines.append("% Table II body. attacks.csv: outcome (X = \\texttimes; trailing * = $^\\ast$), basis "
                  "(reasoned = italic, by-construction = $^c$, copied = $^=$); row labels and the note markers "
                  "of A8/B1 and A12/B3 are fixed text")
    _lines.append("\\newcommand{\\Mtabattacks}{%\n" + "\n".join(body) + "}")
    _names.add("Mtabattacks")
    note = one(at, attack="A8", design="pqft")["note"]

    def grab(pattern: str) -> str:
        hit = re.search(pattern, note)
        assert hit, pattern
        return hit.group(1)
    m("RforgeConvAttempts", sci(grab(r"found after (\d+) attempts")),
      "attacks.csv [attack=A8, design=pqft]: note, 'found after N attempts' (conventional LMS)")
    m("RforgeConvSeconds", num(grab(r"attempts, ([\d.]+) s single-threaded")),
      "attacks.csv [attack=A8, design=pqft]: note, 'X s single-threaded'")
    m("RforgeEvidence", num(grab(r"(\d+) evidence records")), "attacks.csv [attack=A8, design=pqft]: note, 'N evidence records' (log-indexed)")
    m("RforgeSameIdx", sci(grab(r"forgery at q=\d+ for epoch \d+ \((\d+) attempts")),
      "attacks.csv [attack=A8, design=pqft]: note, forgery at the reused index for its own epoch, attempts")
    m("RforgeLaterEpoch", sci(grab(r"for later epoch \d+ \((\d+) attempts")),
      "attacks.csv [attack=A8, design=pqft]: note, forgery for a later epoch, attempts")
    fc = rows("lms_forgery_cost.csv")
    m("RforgeMedWeight", sci(one(fc, w="8", case="one reused index")["attempts_median"]),
      "lms_forgery_cost.csv: attempts_median [w=8, case=one reused index]")
    m("RforgeMedWfour", sci(one(fc, w="4", case="one reused index")["attempts_median"]),
      "lms_forgery_cost.csv: attempts_median [w=4, case=one reused index]")
    m("RforgeMedWfourCheapest", sci(one(fc, w="4", case="cheapest of 4 reused indices")["attempts_median"]),
      "lms_forgery_cost.csv: attempts_median [w=4, case=cheapest of 4 reused indices]")
    m("RforgeSamplesOne", num(one(fc, w="4", case="one reused index")["samples"]),
      "lms_forgery_cost.csv: samples [w=4, case=one reused index]")
    m("RforgeSamplesFour", num(one(fc, w="4", case="cheapest of 4 reused indices")["samples"]),
      "lms_forgery_cost.csv: samples [w=4, case=cheapest of 4 reused indices]")


# ---------------------------------------------------------------------------------------------
# Gateways (gateway_agreement.csv, gateway_crypto_timing.csv, liboqs_speed.csv)
# ---------------------------------------------------------------------------------------------
def gateways() -> None:
    section("CPU times on the host (gateway_crypto_timing.csv, liboqs_speed.csv)")
    ct = rows("gateway_crypto_timing.csv")
    t = {r["scheme"]: r for r in ct}
    m("RtimReps", num(t["ed25519"]["reps"]), "gateway_crypto_timing.csv: reps [scheme=ed25519; also ml-dsa-*, hybrid]")
    slh, fal, lms, ml = t["slh-dsa-sha2-128s"], t["falcon-512"], t["lms-m24_h10-w8"], t["ml-dsa-44"]
    m("RtimSlhSign", num(slh["sign_ms"]), "gateway_crypto_timing.csv: sign_ms [scheme=slh-dsa-sha2-128s]")
    m("RtimSlhSignRange", f"{num(slh['sign_min_ms'])}--{num(slh['sign_max_ms'])}",
      "gateway_crypto_timing.csv: sign_min_ms--sign_max_ms [scheme=slh-dsa-sha2-128s]")
    m("RtimSlhVerify", num(slh["verify_ms"], 2), "gateway_crypto_timing.csv: verify_ms [scheme=slh-dsa-sha2-128s]")
    m("RtimFalconSign", num(fal["sign_ms"], 2), "gateway_crypto_timing.csv: sign_ms [scheme=falcon-512]")
    m("RtimFalconVerify", num(fal["verify_ms"], 3), "gateway_crypto_timing.csv: verify_ms [scheme=falcon-512]")
    m("RtimLmsSign", num(lms["sign_ms"], 1), "gateway_crypto_timing.csv: sign_ms [scheme=lms-m24_h10-w8]")
    m("RtimLmsVerify", num(lms["verify_ms"], 1), "gateway_crypto_timing.csv: verify_ms [scheme=lms-m24_h10-w8]")
    m("RtimMldsaSignRange", f"{num(ml['sign_p5_ms'], 2)}--{num(ml['sign_p95_ms'], 2)}",
      "gateway_crypto_timing.csv: sign_p5_ms--sign_p95_ms [scheme=ml-dsa-44]")
    lq = rows("liboqs_speed.csv")

    def med(impl: str, scheme: str, col: str) -> float:
        return statistics.median(f(r[col]) for r in lq if r["implementation"] == impl and r["scheme"] == scheme)
    m("RtimAvxSignRatio", num(f(ml["sign_ms"]) / med("liboqs-avx2", "ml-dsa-44", "sign_ms"), 1),
      "gateway_crypto_timing.csv: sign_ms [ml-dsa-44] / median of liboqs_speed.csv: sign_ms [liboqs-avx2, ml-dsa-44]")
    m("RtimAvxVerifyRatio", num(f(ml["verify_ms"]) / med("liboqs-avx2", "ml-dsa-44", "verify_ms"), 1),
      "gateway_crypto_timing.csv: verify_ms [ml-dsa-44] / median of liboqs_speed.csv: verify_ms [liboqs-avx2, ml-dsa-44]")
    m("RtimFalconPortableSign", num(med("liboqs-generic", "falcon-512", "sign_ms"), 1),
      "median of liboqs_speed.csv: sign_ms [implementation=liboqs-generic, scheme=falcon-512]")

    section("Agreement among gateways (gateway_agreement.csv; n=13, 10 Mbit/s unless stated)")
    ga = rows("gateway_agreement.csv")

    def g(p: str, s: str = "ml-dsa-44", n: str = "13", bw: str = "10.0") -> dict:
        return one(ga, protocol=p, scheme=s, n=n, bandwidth_mbps=bw)
    ci = max(f(r[c]) for r in ga for c in ("latency_ci95_ms", "all_decided_ci95_ms") if r[c])
    m("RgwCiMs", num(math.ceil(ci)), "ceil(max of gateway_agreement.csv: latency_ci95_ms and all_decided_ci95_ms, all rows)")
    dist, dmed = rows("gateway_agreement_cpudist.csv"), rows("gateway_agreement_cpudist_median.csv")
    key = lambda r: (r["protocol"], r["scheme"], r["n"], r["bandwidth_mbps"])
    base = {key(r): r for r in dmed}
    slh = "slh-dsa-sha2-128s"
    shift = [f(r["latency_ms"]) - f(base[key(r)]["latency_ms"]) for r in dist if r["scheme"] != slh]
    shift_slh = [abs(f(r["latency_ms"]) - f(base[key(r)]["latency_ms"])) for r in dist if r["scheme"] == slh]
    cis = lambda rs: max(f(r[c]) for r in rs for c in ("latency_ci95_ms", "all_decided_ci95_ms") if r[c])
    m("RgwDistShiftMin", num(min(shift), 1), "min over rows (scheme != SLH-DSA) of gateway_agreement_cpudist.csv latency_ms - gateway_agreement_cpudist_median.csv latency_ms (same protocol, scheme, n, bandwidth)")
    m("RgwDistShiftMax", num(max(shift), 1), "max of the same difference")
    m("RgwDistShiftSlh", num(max(shift_slh), 1), "max |difference| for scheme=SLH-DSA")
    m("RgwDistCiMs", num(math.ceil(cis([r for r in dist if r["scheme"] != slh]))), "ceil(max of gateway_agreement_cpudist.csv latency_ci95_ms, all_decided_ci95_ms; scheme != SLH-DSA)")
    m("RgwDistCiSlhMs", num(math.ceil(cis([r for r in dist if r["scheme"] == slh]))), "ceil(same max; scheme = SLH-DSA)")
    ED, RAFT = "ed25519", "n/a (unsigned)"
    S = "gateway_agreement.csv"
    m("RgwPbftKBEd", num(f(g("pbft", ED)["bytes"]) / 1e3), f"{S}: bytes / 1000 [pbft, ed25519, n=13, 10 Mbit/s]")
    m("RgwPbftKB", num(f(g("pbft")["bytes"]) / 1e3), f"{S}: bytes / 1000 [pbft, ml-dsa-44, n=13, 10 Mbit/s]")
    m("RgwPbftRatio", num(f(g("pbft")["bytes"]) / f(g("pbft", ED)["bytes"])), f"{S}: bytes [pbft, ml-dsa-44] / [pbft, ed25519] (n=13)")
    m("RgwHsMsgs", num(g("hotstuff")["messages"]), f"{S}: messages [hotstuff, ml-dsa-44, n=13]")
    m("RgwPbftMsgs", num(g("pbft")["messages"]), f"{S}: messages [pbft, ml-dsa-44, n=13]")
    m("RgwHsKBEd", num(f(g("hotstuff", ED)["bytes"]) / 1e3), f"{S}: bytes / 1000 [hotstuff, ed25519, n=13]")
    m("RgwHsKB", num(f(g("hotstuff")["bytes"]) / 1e3), f"{S}: bytes / 1000 [hotstuff, ml-dsa-44, n=13]")
    m("RgwHsRatio", num(f(g("hotstuff")["bytes"]) / f(g("hotstuff", ED)["bytes"])), f"{S}: bytes [hotstuff, ml-dsa-44] / [hotstuff, ed25519] (n=13)")
    m("RgwCertKBEd", num(f(g("pbft", ED)["cert_bytes"]) / 1e3, 1), f"{S}: cert_bytes / 1000 [pbft, ed25519, n=13]")
    m("RgwCertKB", num(f(g("pbft")["cert_bytes"]) / 1e3, 1), f"{S}: cert_bytes / 1000 [pbft, ml-dsa-44, n=13]")
    m("RgwHsSlowS", num(f(g("hotstuff", bw="1.0")["latency_ms"]) / 1e3, 1), f"{S}: latency_ms / 1000 [hotstuff, ml-dsa-44, n=13, 1 Mbit/s]")
    m("RgwHsSlowSEd", num(f(g("hotstuff", ED, bw="1.0")["latency_ms"]) / 1e3, 2), f"{S}: latency_ms / 1000 [hotstuff, ed25519, n=13, 1 Mbit/s]")
    m("RgwPbftSlowS", num(f(g("pbft", bw="1.0")["latency_ms"]) / 1e3, 2), f"{S}: latency_ms / 1000 [pbft, ml-dsa-44, n=13, 1 Mbit/s]")
    m("RgwMacSigns", num(g("pbft-mac")["signs"]), f"{S}: signs [pbft-mac, ml-dsa-44, n=13]")
    m("RgwPbftSigns", num(g("pbft")["signs"]), f"{S}: signs [pbft, ml-dsa-44, n=13]")
    m("RgwHsSigns", num(g("hotstuff")["signs"]), f"{S}: signs [hotstuff, ml-dsa-44, n=13]")
    m("RgwMacKB", num(f(g("pbft-mac")["bytes"]) / 1e3), f"{S}: bytes / 1000 [pbft-mac, ml-dsa-44, n=13]")
    m("RgwCollKB", num(f(g("pbft-mac-collector")["bytes"]) / 1e3), f"{S}: bytes / 1000 [pbft-mac-collector, ml-dsa-44, n=13]")
    m("RgwMacLatMs", num(g("pbft-mac")["latency_ms"]), f"{S}: latency_ms [pbft-mac, ml-dsa-44, n=13, 10 Mbit/s]")
    m("RgwMacCertMs", num(g("pbft-mac")["cert_ms"]), f"{S}: cert_ms [pbft-mac, ml-dsa-44, n=13, 10 Mbit/s]")
    m("RgwPbftCertMs", num(g("pbft")["cert_ms"]), f"{S}: cert_ms [pbft, ml-dsa-44, n=13, 10 Mbit/s]")
    m("RgwMacCertSlowMs", num(g("pbft-mac", bw="1.0")["cert_ms"]), f"{S}: cert_ms [pbft-mac, ml-dsa-44, n=13, 1 Mbit/s]")
    m("RgwPbftCertSlowMs", num(g("pbft", bw="1.0")["cert_ms"]), f"{S}: cert_ms [pbft, ml-dsa-44, n=13, 1 Mbit/s]")
    m("RgwMacKBEd", num(f(g("pbft-mac", ED)["bytes"]) / 1e3), f"{S}: bytes / 1000 [pbft-mac, ed25519, n=13]")
    cos = f(g("cosign")["bytes"])
    m("RgwCosKB", num(cos / 1e3), f"{S}: bytes / 1000 [cosign, ml-dsa-44, n=13]")
    m("RgwCollCosRatio", num(f(g("pbft-mac-collector")["bytes"]) / cos, 1), f"{S}: bytes [pbft-mac-collector] / [cosign] (ml-dsa-44, n=13)")
    m("RgwCollCosRatioInt", num(f(g("pbft-mac-collector")["bytes"]) / cos), f"{S}: bytes [pbft-mac-collector] / [cosign], no decimals (ml-dsa-44, n=13)")
    m("RgwMacCosRatio", num(f(g("pbft-mac")["bytes"]) / cos), f"{S}: bytes [pbft-mac] / [cosign] (ml-dsa-44, n=13)")
    m("RgwPbftCosRatio", num(f(g("pbft")["bytes"]) / cos), f"{S}: bytes [pbft] / [cosign] (ml-dsa-44, n=13)")
    m("RgwCosLatMs", num(g("cosign")["latency_ms"]), f"{S}: latency_ms [cosign, ml-dsa-44, n=13, 10 Mbit/s]")
    m("RgwRaftLatMs", num(g("raft", RAFT)["latency_ms"]), f"{S}: latency_ms [raft, n=13, 10 Mbit/s]")
    m("RgwCosDayMB", num(cos * 1440 / 1e6), f"{S}: bytes [cosign, ml-dsa-44, n=13] * 1,440 checkpoints a day / 1e6")
    m("RgwPbftDayGB", num(f(g("pbft")["bytes"]) * 1440 / 1e9, 1), f"{S}: bytes [pbft, ml-dsa-44, n=13] * 1,440 / 1e9")
    m("RgwCosKbps", num(cos * 8 / 60 / 1e3, 1), f"{S}: bytes [cosign, ml-dsa-44, n=13] * 8 bit / 60 s / 1000")
    m("RgwPbftKbps", num(f(g("pbft")["bytes"]) * 8 / 60 / 1e3), f"{S}: bytes [pbft, ml-dsa-44, n=13] * 8 bit / 60 s / 1000")
    m("RgwCosCertKB", num(f(g("cosign")["cert_bytes"]) / 1e3, 1), f"{S}: cert_bytes / 1000 [cosign, ml-dsa-44, n=13]")
    m("RgwPbftCosRatioEd", num(f(g("pbft", ED)["bytes"]) / f(g("cosign", ED)["bytes"]), 1),
      f"{S}: bytes [pbft, ed25519] / [cosign, ed25519] (n=13)")
    m("RgwCollKBnFour", num(f(g("pbft-mac-collector", n="4")["bytes"]) / 1e3, 1), f"{S}: bytes / 1000 [pbft-mac-collector, ml-dsa-44, n=4]")
    m("RgwCosKBnFour", num(f(g("cosign", n="4")["bytes"]) / 1e3, 1), f"{S}: bytes / 1000 [cosign, ml-dsa-44, n=4]")
    SL = "slh-dsa-sha2-128s"

    def lat_range(p: str, d_lo: int, d_hi: int) -> str:
        v = [f(r["latency_ms"]) / 1e3 for r in ga if r["protocol"] == p and r["scheme"] == SL and r["n"] == "13"]
        return f"{num(min(v), d_lo)}--{num(max(v), d_hi)}"
    m("RgwSlhCosRange", lat_range("cosign", 2, 2), f"{S}: min--max over bandwidth of latency_ms / 1000 [cosign, {SL}, n=13]")
    m("RgwSlhPbftRange", lat_range("pbft", 2, 1), f"{S}: min--max over bandwidth of latency_ms / 1000 [pbft, {SL}, n=13]")
    m("RgwSlhHsRange", lat_range("hotstuff", 1, 0), f"{S}: min--max over bandwidth of latency_ms / 1000 [hotstuff, {SL}, n=13]")
    hy = 0.0
    for r in ga:
        if r["scheme"] == "hybrid-ed25519-ml-dsa-44":
            b = one(ga, protocol=r["protocol"], scheme="ml-dsa-44", n=r["n"], bandwidth_mbps=r["bandwidth_mbps"])
            hy = max([hy] + [f(r[c]) / f(b[c]) - 1 for c in ("bytes", "latency_ms", "cert_ms") if r[c]])
    m("RgwHybridPct", num(math.ceil(hy * 100)),
      f"ceil(100 * max over protocol, n, bandwidth and bytes/latency_ms/cert_ms of {S}: hybrid / ml-dsa-44 - 1)")
    m("RgwRaftCosKB", num((f(g("raft", RAFT)["bytes"]) + cos) / 1e3), f"{S}: bytes [raft] + bytes [cosign, ml-dsa-44], / 1000 (n=13)")
    # like-for-like end states (R5): the certificate at every gateway. Cosigning leaves it at the log; shipping
    # it to the other n - 1 gateways (which already hold the checkpoint through Raft) adds (n - 1) * cert_bytes.
    dist = 12 * f(g("cosign")["cert_bytes"])
    raftcos = f(g("raft", RAFT)["bytes"]) + cos
    m("RgwDistKB", num(dist / 1e3), f"12 * {S}: cert_bytes [cosign, ml-dsa-44, n=13] / 1000 (certificate to every gateway)")
    m("RgwRaftCosDistKB", num((raftcos + dist) / 1e3), f"({S}: bytes [raft] + bytes [cosign] + 12 * cert_bytes [cosign]) / 1000, ml-dsa-44, n=13")
    for key, proto in (("Pbft", "pbft"), ("Mac", "pbft-mac"), ("Hs", "hotstuff")):
        m(f"Rgw{key}AllRatio", num(f(g(proto)["bytes"]) / (raftcos + dist), 1),
          f"{S}: bytes [{proto}] / (bytes [raft] + bytes [cosign] + 12 * cert_bytes [cosign]) (ml-dsa-44, n=13)")
    m("RgwCollRaftCosRatio", num(f(g("pbft-mac-collector")["bytes"]) / raftcos, 1),
      f"{S}: bytes [pbft-mac-collector] / (bytes [raft] + bytes [cosign]) (ml-dsa-44, n=13; certificate at one node)")


# ---------------------------------------------------------------------------------------------
# Baselines: gas, catch-up, complexity (Table VI); patch-compliance proofs
# ---------------------------------------------------------------------------------------------
def baselines() -> None:
    section("On-chain cost (eth_gas.csv)")
    eg = rows("eth_gas.csv")

    def gas(op: str, s: str = "") -> float:
        return f(one(eg, operation=op, sig_scheme=s)["gas"])
    m("RgasRegister", num(gas("register (hash only)")), "eth_gas.csv: gas [operation=register (hash only)]")
    m("RgasRegisterFirst", num(gas("register (first release of a class)")), "eth_gas.csv: gas [operation=register (first release of a class)]")
    pub = "register + publish vendor signature"
    for s, key in (("ed25519", "Ed"), ("ml-dsa-44", "MldsaA"), ("slh-dsa-sha2-128s", "Slh")):
        m(f"RgasPublish{key}", num(gas(pub, s)), f"eth_gas.csv: gas [operation={pub}, sig_scheme={s}]")
    anchor = gas("anchor (subsequent checkpoint)")
    m("RgasAnchor", num(anchor), "eth_gas.csv: gas [operation=anchor (subsequent checkpoint)]")
    m("RgasAnchorHourYear", sci(anchor * 24 * DAYS_PER_YEAR), "eth_gas.csv: gas [anchor (subsequent checkpoint)] * 24 * 365.25")
    m("RgasAnchorMinuteYear", sci(anchor * 1440 * DAYS_PER_YEAR), "eth_gas.csv: gas [anchor (subsequent checkpoint)] * 1,440 * 365.25")
    m("RgasWeeklyYear", sci(gas(pub, "ml-dsa-44") * DAYS_PER_YEAR / 7),
      f"eth_gas.csv: gas [{pub}, ml-dsa-44] * 365.25 / 7")

    section("Catch-up after being offline (catchup.csv)")
    cu = rows("catchup.csv")
    h1, h24, h720 = (one(cu, offline_hours=h) for h in ("1", "24", "720"))
    m("RcatchLogEd", num(h1["log_ed25519"]), "catchup.csv: log_ed25519 [offline_hours=1; equal in all rows]")
    m("RcatchLogMldsa", num(h1["log_ml-dsa-44"]), "catchup.csv: log_ml-dsa-44 [offline_hours=1; equal in all rows]")
    m("RpoaHeaderEd", num(f(h1["poa_ed25519"]) / f(h1["blocks_missed"])), "catchup.csv: poa_ed25519 / blocks_missed [offline_hours=1]")
    m("RpoaHeaderMldsa", num(f(h1["poa_ml-dsa-44"]) / f(h1["blocks_missed"])), "catchup.csv: poa_ml-dsa-44 / blocks_missed [offline_hours=1]")
    m("RpoaDayKBEd", num(f(h24["poa_ed25519"]) / 1e3), "catchup.csv: poa_ed25519 / 1000 [offline_hours=24]")
    m("RpoaDayMBMldsa", num(f(h24["poa_ml-dsa-44"]) / 1e6, 1), "catchup.csv: poa_ml-dsa-44 / 1e6 [offline_hours=24]")
    m("RpoaMonthMBEd", num(f(h720["poa_ed25519"]) / 1e6, 1), "catchup.csv: poa_ed25519 / 1e6 [offline_hours=720]")
    m("RpoaMonthMBMldsa", num(f(h720["poa_ml-dsa-44"]) / 1e6), "catchup.csv: poa_ml-dsa-44 / 1e6 [offline_hours=720]")
    m("RbftSkipEd", num(h1["bft_skip_ed25519"]), "catchup.csv: bft_skip_ed25519 [offline_hours=1; equal in all rows]")
    m("RbftSkipMldsa", num(h1["bft_skip_ml-dsa-44"]), "catchup.csv: bft_skip_ml-dsa-44 [offline_hours=1; equal in all rows]")
    m("RbftSkipFtwoEd", num(h1["bft_skip_f2_ed25519"]), "catchup.csv: bft_skip_f2_ed25519 [N=7, q=5; offline_hours=1]")
    m("RbftSkipFtwoMldsa", num(h1["bft_skip_f2_ml-dsa-44"]), "catchup.csv: bft_skip_f2_ml-dsa-44 [N=7, q=5; offline_hours=1]")
    sq = rows("sweep_quorum.csv")
    q75 = one(sq, n="7", k="5", witness_scheme="ml-dsa-44")
    q54 = one(sq, n="5", k="4", witness_scheme="ml-dsa-44")
    m("RcatchLogMldsaKfive", num(f(h1["log_ml-dsa-44"]) + f(q75["adopt_bytes"]) - f(q54["adopt_bytes"])),
      "catchup.csv: log_ml-dsa-44 [offline_hours=1] + sweep_quorum.csv: adopt_bytes [n=7, k=5] - [n=5, k=4] (ml-dsa-44)")

    section("Complexity, Table VI (complexity.csv)")
    cx = {r["design"]: r for r in rows("complexity.csv")}
    m("RlocPqft", num(cx["PQ-FT"]["python_loc"]), "complexity.csv: python_loc [design=PQ-FT]")
    m("RlocBone", num(cx["B1"]["python_loc"]), "complexity.csv: python_loc [design=B1]")
    m("RlocBtwo", num(cx["B2"]["python_loc"]), "complexity.csv: python_loc [design=B2]")
    m("RlocBthree", num(cx["B3"]["solidity_loc"]), "complexity.csv: solidity_loc [design=B3]")
    m("RlocPqftOverBone", num(f(cx["PQ-FT"]["python_loc"]) - f(cx["B1"]["python_loc"])),
      "complexity.csv: python_loc [design=PQ-FT] - python_loc [design=B1]")

    section("Patch-compliance proofs (zk_compliance.csv, zk_verify.csv, zk_gas.csv, zk_hash_constraints.csv, zk_log_compliance.csv)")
    zc = one(rows("zk_compliance.csv"), log_depth="20", smt_levels="32")
    m("RzkConstraints", num(zc["constraints"]), "zk_compliance.csv: constraints [log_depth=20, smt_levels=32]")
    m("RzkProveS", num(f(zc["prove_ms"]) / 1e3, 2), "zk_compliance.csv: prove_ms / 1000 [log_depth=20, smt_levels=32]")
    m("RzkProofBytes", num(zc["proof_bytes"]), "zk_compliance.csv: proof_bytes [log_depth=20, smt_levels=32]")
    zv = rows("zk_verify.csv")
    m("RzkVerifyMs", num(statistics.median(f(r["median"]) for r in zv), 1), "median over runs of zk_verify.csv: median")
    m("RzkGas", num(one(rows("zk_gas.csv"), operation="verifyProof (estimate, incl. 21000 base)")["gas"]),
      "zk_gas.csv: gas [operation=verifyProof (estimate, incl. 21000 base)]")
    hc = rows("zk_hash_constraints.csv")
    m("RzkShaOverPoseidon", num(f(one(hc, hash="SHA-256 RFC 9162 node")["constraints"]) / f(one(hc, hash="Poseidon(2)")["constraints"])),
      "zk_hash_constraints.csv: constraints [hash=SHA-256 RFC 9162 node] / [hash=Poseidon(2)]")
    zl = rows("zk_log_compliance.csv")
    bound, plain = one(zl, circuit="bound"), one(zl, circuit="plain")
    m("RzkBoundConstraints", num(bound["constraints"]), "zk_log_compliance.csv: constraints [circuit=bound]")
    m("RzkBoundProveS", num(f(bound["prove_ms"]) / 1e3, 2), "zk_log_compliance.csv: prove_ms / 1000 [circuit=bound]")
    m("RzkPlainProveS", num(f(plain["prove_ms"]) / 1e3, 2), "zk_log_compliance.csv: prove_ms / 1000 [circuit=plain]")
    zp = rows("zk_policy_compliance.csv")
    m("RzkPolicyExtraConstraints", num(f(one(zp, circuit="plain+policy")["constraints"]) - f(plain["constraints"])),
      "zk_policy_compliance.csv: constraints [circuit=plain+policy] - zk_log_compliance.csv: constraints [circuit=plain]")
    wg = rows("zk_gas_witnessed.csv")
    m("RzkWitnessedSubmitGas", num(one(wg, operation="submitRoots (4 of 5 witness signatures)")["gas"]),
      "zk_gas_witnessed.csv: gas [operation=submitRoots (4 of 5 witness signatures)]")
    lines = (RES / "zk_stark.csv").read_text(encoding="utf-8").splitlines()
    st = list(csv.DictReader([x for x in lines if not x.startswith("#")]))
    for cfg, tag in (("conj", "Std"), ("prov", "Prov")):
        r = one(st, config=cfg, zk="true", threads="12")
        m(f"RstarkProveS{tag}", num(r["prove_med_s"], 2), f"zk_stark.csv: prove_med_s [config={cfg}, zk=true, threads=12]")
        m(f"RstarkProofKB{tag}", num(f(r["proof_bytes"]) / 1e3), f"zk_stark.csv: proof_bytes / 1000 [config={cfg}, zk=true, threads=12]")


def freshness() -> None:
    section("Challenge-response freshness (freshness_nonce.csv)")
    fr = rows("freshness_nonce.csv")
    pd, b1k = one(fr, variant="per_device"), one(fr, variant="batched", batch_size="1000")
    m("RfreshBytes", num(pd["device_bytes_total"]), "freshness_nonce.csv: device_bytes_total [variant=per_device]")
    m("RfreshMs", num(pd["device_ms_168mhz"], 1), "freshness_nonce.csv: device_ms_168mhz [variant=per_device]")
    m("RfreshBatchUnicast", num(b1k["unicast_bytes"]), "freshness_nonce.csv: unicast_bytes [variant=batched, batch_size=1000]")
    m("RfreshAirtimeRatio", num(f(pd["gateway_dr0_airtime_s_per_1000_checks"]) / f(b1k["gateway_dr0_airtime_s_per_1000_checks"])),
      "freshness_nonce.csv: gateway_dr0_airtime_s_per_1000_checks [per_device] / [batched, batch_size=1000]")


def b3_light_client() -> None:
    section("B3 sync-committee light client, modelled (b3_light_client.csv; STM32F407 at 168 MHz)")
    b = rows("b3_light_client.csv")
    ms = "STM32F407 @168 MHz|cpu_ms_"
    sel = lambda **c: one(b, **c)
    chk = sel(design="B3", variant="sync-committee LC", scenario="check")
    per = sel(design="B3", variant="sync-committee LC", scenario="per_period_upkeep")
    mlo = sel(design="B3", variant="sync-committee LC, n=min", scenario="catchup", offline_hours="720")
    mhi = sel(design="B3", variant="sync-committee LC, n=max", scenario="catchup", offline_hours="720")
    pq = sel(design="PQ-FT", variant="ed25519 witnesses, lms-m24_h10-w8 operator", scenario="check")
    b2 = sel(design="B2", variant="PoA, ed25519 validators", scenario="catchup", offline_hours="720")
    src = "b3_light_client.csv"
    m("RbthreeCheckKB", num(f(chk["bytes_total"]) / 1e3, 1), f"{src}: bytes_total / 1000 [B3, check]")
    m("RbthreeCheckSlo", num(f(chk[ms + "lo"]) / 1e3, 2), f"{src}: cpu_ms_lo / 1000 [B3, check]")
    m("RbthreeCheckShi", num(f(chk[ms + "hi"]) / 1e3, 2), f"{src}: cpu_ms_hi / 1000 [B3, check]")
    m("RbthreePeriodKB", num(f(per["bytes_total"]) / 1e3, 1), f"{src}: bytes_total / 1000 [B3, per_period_upkeep]")
    m("RbthreePeriodSlo", num(f(per[ms + "lo"]) / 1e3, 1), f"{src}: cpu_ms_lo / 1000 [B3, per_period_upkeep]")
    m("RbthreePeriodShi", num(f(per[ms + "hi"]) / 1e3, 1), f"{src}: cpu_ms_hi / 1000 [B3, per_period_upkeep]")
    m("RbthreeMonthMBlo", num(f(mlo["bytes_total"]) / 1e6, 2), f"{src}: bytes_total / 1e6 [B3, n=min, catchup 720 h]")
    m("RbthreeMonthMBhi", num(f(mhi["bytes_total"]) / 1e6, 2), f"{src}: bytes_total / 1e6 [B3, n=max, catchup 720 h]")
    m("RbthreeMonthSlo", num(f(mlo[ms + "lo"]) / 1e3), f"{src}: cpu_ms_lo / 1000 [B3, n=min, catchup 720 h]")
    m("RbthreeMonthShi", num(f(mhi[ms + "hi"]) / 1e3), f"{src}: cpu_ms_hi / 1000 [B3, n=max, catchup 720 h]")
    m("RbthreePqftCheckKB", num(f(pq["bytes_total"]) / 1e3, 1), f"{src}: bytes_total / 1000 [PQ-FT, ed25519, check]")
    m("RbthreePqftCheckS", num(f(pq[ms + "lo"]) / 1e3, 2), f"{src}: cpu_ms_lo / 1000 [PQ-FT, ed25519, check]")
    pqm = sel(design="PQ-FT", variant="ml-dsa-44 witnesses, lms-m24_h10-w8 operator", scenario="check")
    m("RbthreePqftMlCheckKB", num(f(pqm["bytes_total"]) / 1e3, 1), f"{src}: bytes_total / 1000 [PQ-FT, ml-dsa-44, check]")
    m("RbthreePqftMlCheckS", num(f(pqm[ms + "lo"]) / 1e3, 2), f"{src}: cpu_ms_lo / 1000 [PQ-FT, ml-dsa-44, check]")
    m("RbthreeBtwoMonthS", num(f(b2[ms + "lo"]) / 1e3), f"{src}: cpu_ms_lo / 1000 [B2 PoA ed25519, catchup 720 h]")
    m("RbthreeBtwoMonthRatio", num(f(b2["bytes_total"]) / f(mhi["bytes_total"])), f"{src}: bytes_total [B2 PoA ed25519, 720 h] / [B3, n=max, 720 h]")


def _delta(d: str) -> str:
    x = float(d)
    return f"{round(x * 24)}~h" if x < 1 else f"{round(x)}~d"


def update_check_macros() -> None:
    section("Update-check CPU, expected / p95 / max (device_energy.csv; operator lms-m24_h10-w8)")
    de = {r["witness"]: r for r in rows("device_energy.csv") if r["operator"] == "lms-m24_h10-w8"}
    for s_, key in (("ml-dsa-44", "MldsaA"), ("ed25519", "Ed")):
        r = de[s_]
        sel = f"device_energy.csv [operator=lms-m24_h10-w8, witness={s_}]"
        m(f"RchkMsExp{key}", num(r[f"{STM}|cpu_ms"]), f"{sel}: {STM}|cpu_ms (expected LMS block counts)")
        m(f"RchkMsPnf{key}", num(r[f"{STM}|cpu_ms_p95"]), f"{sel}: {STM}|cpu_ms_p95")
        m(f"RchkMsMax{key}", num(r[f"{STM}|cpu_ms_max"]), f"{sel}: {STM}|cpu_ms_max (largest attainable LMS counts)")
    lm = de["lms-m24_h10-w8"]
    m("RchkMsMaxLmsEight", num(lm[f"{STM}|cpu_ms_max"]), "device_energy.csv [lms-m24_h10-w8 operator and witnesses]: cpu_ms_max")
    m("RchkMsExpLmsEight", num(lm[f"{STM}|cpu_ms"]), "device_energy.csv [lms-m24_h10-w8 operator and witnesses]: cpu_ms")
    ml = de["ml-dsa-44"]
    awake = f(ml[f"{BLE}|airtime_s"]) * 3.3e-3 * 3.0 * 1e3
    m("RchkBleAwakeMJ", num(f(ml[f"{BLE}|rx_mj"]) + awake, 1),
      f"device_energy.csv [ml-dsa-44]: {BLE}|rx_mj + {BLE}|airtime_s * 3.3 mA * 3 V (awake nRF52840)")

    section("Steady-state freshness budget (freshness_budget.csv; refresh of an idle log, k=4; LMS priced as adoption)")
    fb = rows("freshness_budget.csv")

    def cls(r):
        return r["rx_class"].split(" ")[0]

    def fr(scheme, radio, c, kind="refresh", devices="1000"):
        dev = devices if radio.startswith("LoRa") else ""
        return one([r for r in fb if cls(r) == c or (c == "r" and not radio.startswith("LoRa"))],
                   scheme=scheme, radio=radio, kind=kind, devices=dev)

    def pct_at(r, d):
        n = 10 * 365.25 / (float(d) / 2)
        return 100 * (n * f(r["e_refresh_j"]) + f(r["standing_j_per_day"]) * 3652.5) / 11880

    body = []
    for radio, c, label in (("LoRaWAN DR0", "A", "LoRaWAN DR0, A"), ("LoRaWAN DR0", "B-od", "LoRaWAN DR0, B-od"),
                            ("LoRaWAN DR0", "C", "LoRaWAN DR0, C"), ("LoRaWAN DR3", "A", "LoRaWAN DR3, A"),
                            ("LoRaWAN DR3", "B-od", "LoRaWAN DR3, B-od"), ("LoRaWAN DR3", "C", "LoRaWAN DR3, C"),
                            ("LoRaWAN DR5", "A", "LoRaWAN DR5, A"), ("LoRaWAN DR5", "B-od", "LoRaWAN DR5, B-od"),
                            ("LoRaWAN DR5", "C", "LoRaWAN DR5, C"),
                            ("NB-IoT", "r", "NB-IoT$^\\ast$"), ("IEEE 802.15.4", "r", "802.15.4$^\\ast$"),
                            ("BLE 1M", "r", "BLE 1M$^\\ast$")):
        cells = [label]
        for sch in ("ed25519", "ml-dsa-44", "falcon-512", "lms-m24_h10-w8"):
            r = fr(sch, radio, c)
            d = r["recommended_delta_d"]
            cells.append("--" if d == "" else f"{_delta(d)} ({num(pct_at(r, d), 1)}\\%)")
        body.append(" & ".join(cells) + r" \\")
    _lines.append("% Freshness table body. freshness_budget.csv [kind=refresh, devices=1000 for LoRaWAN]: recommended_delta_d and "
                  "the decade battery share at it, per radio/class (rows) and scheme (ed25519, ml-dsa-44, falcon-512, lms-m24_h10-w8)")
    _lines.append("\\newcommand{\\Mtabfresh}{%\n" + "\n".join(body) + "}")
    _names.add("Mtabfresh")
    a0, c0, b0 = fr("ml-dsa-44", "LoRaWAN DR0", "A"), fr("ml-dsa-44", "LoRaWAN DR0", "C"), fr("ml-dsa-44", "LoRaWAN DR0", "B-od")
    src = "freshness_budget.csv [ml-dsa-44, refresh, LoRaWAN DR0, devices=1000"
    m("RfbFramesDRzero", num(a0["frames"]), f"{src}, A]: frames")
    m("RfbRoundDRzeroD", num(f(a0["cell_round_h"]) / 24), f"{src}, A]: cell_round_h / 24")
    m("RfbEDRzeroA", num(a0["e_refresh_j"], 1), f"{src}, A]: e_refresh_j")
    m("RfbEDRzeroC", num(c0["e_refresh_j"]), f"{src}, C]: e_refresh_j")
    m("RfbEDRzeroBod", num(b0["e_refresh_j"], 1), f"{src}, B-od]: e_refresh_j")
    m("RfbPctDRzeroBodNinety", num(b0["decade_battery_pct_delta90d"], 1), f"{src}, B-od]: decade_battery_pct_delta90d")
    m("RfbRoundDRzeroBodH", num(b0["cell_round_h"]), f"{src}, B-od]: cell_round_h")
    m("RfbOccDRzeroBod", num(b0["rx2_occupancy_pct_at_recommended"], 1), f"{src}, B-od]: rx2_occupancy_pct_at_recommended")
    m("RfbPctDRzeroCSeven", num(c0["decade_battery_pct_delta7d"]), f"{src}, C]: decade_battery_pct_delta7d")
    m("RfbPctDRzeroAThirty", num(a0["decade_battery_pct_delta30d"]), f"{src}, A]: decade_battery_pct_delta30d")
    ok_a0 = [int(r["devices"]) for r in fb if r["scheme"] == "ml-dsa-44" and r["kind"] == "refresh"
             and r["radio"] == "LoRaWAN DR0" and cls(r) == "A" and r["recommended_delta_d"] != ""]
    m("RfbDRzeroADevMax", num(max(ok_a0)), "max devices over freshness_budget.csv [ml-dsa-44, refresh, DR0, A] with a recommended_delta_d")
    a3, a5 = fr("ml-dsa-44", "LoRaWAN DR3", "A"), fr("ml-dsa-44", "LoRaWAN DR5", "A")
    m("RfbRoundDRthreeD", num(f(a3["cell_round_h"]) / 24, 1), "freshness_budget.csv [ml-dsa-44, refresh, DR3, A, devices=1000]: cell_round_h / 24")
    m("RfbOccDRthreeA", num(a3["rx2_occupancy_pct_at_recommended"]), "freshness_budget.csv [ml-dsa-44, refresh, DR3, A, devices=1000]: rx2_occupancy_pct_at_recommended")
    m("RfbOccDRfiveA", num(a5["rx2_occupancy_pct_at_recommended"]), "freshness_budget.csv [ml-dsa-44, refresh, DR5, A, devices=1000]: rx2_occupancy_pct_at_recommended")
    for key, radio in (("DRthree", "LoRaWAN DR3"), ("DRfive", "LoRaWAN DR5")):
        for dev in ("300", "1000"):
            r = fr("ml-dsa-44", radio, "A", devices=dev)
            m(f"RfbRec{key}A{'Three' if dev == '300' else 'Thousand'}", _delta(r["recommended_delta_d"]).replace("~", "~"),
              f"freshness_budget.csv [ml-dsa-44, refresh, {radio}, A, devices={dev}]: recommended_delta_d")
        r = fr("ml-dsa-44", radio, "B-od")
        m(f"RfbRec{key}Bod", _delta(r["recommended_delta_d"]), f"freshness_budget.csv [ml-dsa-44, refresh, {radio}, B-od, devices=1000]: recommended_delta_d")
    ratio = max(f(r["cell_round_h"]) / f(r["cell_round_bound_h"]) for r in fb
                if r["radio"].startswith("LoRa") and cls(r) == "A" and r["kind"] == "refresh" and r["devices"] == "1000"
                and r["scheme"] == "ml-dsa-44")
    m("RfbSimOverBound", num(ratio, 2), "max over freshness_budget.csv [ml-dsa-44, LoRaWAN, A, refresh, devices=1000] of cell_round_h / cell_round_bound_h")
    bmin = min(f(r["decade_battery_pct_delta30d"]) for r in fb if cls(r) == "B" and r["kind"] == "refresh")
    m("RfbClassBMinPct", num(math.floor(bmin)), "min over freshness_budget.csv [rx_class=B standing, refresh] of decade_battery_pct_delta30d, floor")
    lms7 = fr("lms-m24_h10-w8", "LoRaWAN DR5", "A", devices="100")
    m("RfbLmsKeyYearsSeven", num(lms7["lms_h10_key_years_at_recommended"], 1),
      "freshness_budget.csv [lms-m24_h10-w8, refresh, DR5, A, devices=100]: lms_h10_key_years_at_recommended (Delta_max 7 d)")
    bc = [r for r in fb if r["kind"] == "clockless-batched" and r["devices"] == "1000"]
    cb0 = one([r for r in bc if cls(r) == "C"], radio="LoRaWAN DR0")
    bb3 = one([r for r in bc if cls(r) == "B"], radio="LoRaWAN DR3")
    m("RfbBatchDRzeroCJ", num(cb0["e_refresh_j"]), "freshness_budget.csv [clockless-batched, DR0, C, devices=1000]: e_refresh_j")
    m("RfbBatchDRthreeBJ", num(bb3["e_refresh_j"], 2), "freshness_budget.csv [clockless-batched, DR3, B, devices=1000]: e_refresh_j")

    section("Commitment-first: frozen interval from commitment receipt (lorawan_frozen.csv; ML-DSA-44 anchors)")
    fz = rows("lorawan_frozen.csv")
    for dr, key in (("0", "DRzero"), ("3", "DRthree"), ("5", "DRfive")):
        st, cc = one(fz, strategy="stream", dr=dr), one(fz, strategy="classc", dr=dr)
        m(f"RfrozStreamMed{key}", num(st["frozen_median_days"]), f"lorawan_frozen.csv: frozen_median_days [stream, dr={dr}]")
        m(f"RfrozStreamMax{key}", num(st["frozen_max_days"]), f"lorawan_frozen.csv: frozen_max_days [stream, dr={dr}]")
        m(f"RfrozCMed{key}", num(cc["frozen_median_h"]), f"lorawan_frozen.csv: frozen_median_h [classc, dr={dr}]")
        m(f"RfrozCMax{key}", num(cc["frozen_max_h"]), f"lorawan_frozen.csv: frozen_max_h [classc, dr={dr}]")
    m("RfrozAnchorFrames", num(one(fz, strategy="stream", dr="0")["anchor_frames"]), "lorawan_frozen.csv: anchor_frames [stream, dr=0]")
    for dr, key in (("0", "DRzero"), ("3", "DRthree"), ("5", "DRfive")):
        m(f"RfrozOneMax{key}", num(one(fz, strategy="classc1", dr=dr)["frozen_max_h"], 1),
          f"lorawan_frozen.csv: frozen_max_h [classc1, dr={dr}]")

    section("Uneven-split equivocation sweep (gateway_safety_splits.csv)")
    sp = rows("gateway_safety_splits.csv")
    byz = lambda r: int(r["byzantine_others"]) + (r["byzantine_leader"] == "True")
    within = [r for r in sp if byz(r) <= int(r["f_design"]) and r["protocol"] != "raft"]
    assert all(r["unsafe_splits"] == "0" for r in within)
    assert all(int(r["runs_with_decision"]) > 0 for r in within)
    m("RsplitConfigs", num(sum(int(r["splits"]) for r in sp)), "sum over gateway_safety_splits.csv of splits")
    m("RsplitRuns", num(sum(int(r["runs"]) for r in sp)), "sum over gateway_safety_splits.csv of runs")


def round4() -> None:
    section("Transparency overhead vs. full boot check; commitment under loss; freshness sensitivity; dormant fleets")
    b = rows("b3_light_client.csv")
    pqm = one(b, design="PQ-FT", variant="ml-dsa-44 witnesses, lms-m24_h10-w8 operator", scenario="check")
    entry = f(one(rows("bundle_sizes.csv"), witness_scheme="ml-dsa-44")["entry_bytes"])
    m("RtransBytes", num(pqm["bytes_total"]), "b3_light_client.csv: bytes_total [PQ-FT, ml-dsa-44, check]")
    m("RtransEntryBytes", num(f(pqm["bytes_total"]) + entry),
      "b3_light_client.csv: bytes_total [PQ-FT, ml-dsa-44, check] + bundle_sizes.csv: entry_bytes [ml-dsa-44]")
    img = 100_000
    blocks = -(-(img + 9) // 64)  # SHA-256 padding: 1 byte 0x80 + 8-byte length
    hash_ms = blocks * CPB / F_M4 * 1e3
    m("RbootImgBlocks", num(blocks), "model: ceil((100,000 + 9) / 64) SHA-256 blocks for a 100-kB image")
    m("RbootHashMs", num(hash_ms), "model: image blocks * 4,870 cycles / 168 MHz, in ms")
    vend = f(one(rows("bundle_sizes.csv"), witness_scheme="ml-dsa-44")["witness_verify_cycles_m4"]) / 4 / F_M4 * 1e3
    m("RbootVendorMs", num(vend, 1), "bundle_sizes.csv: witness_verify_cycles_m4 / k / 168 MHz [ml-dsa-44], one ML-DSA-44 verify")
    tr = f(one(rows("device_energy.csv"), operator="lms-m24_h10-w8", witness="ml-dsa-44")["STM32F407 @168 MHz|cpu_ms"])
    m("RbootTotalMs", num(tr + hash_ms + vend),
      "transparency check (device_energy.csv STM32F407 cpu_ms [ml-dsa-44]) + image hash + vendor verify, in ms")

    cp = rows("lorawan_commitment_per.csv")
    one_ = one(cp, dr="0", per="0.01")
    m("RcpIntactPct", num(f(one_["p_intact_unprotected"]) * 100), "lorawan_commitment_per.csv: p_intact_unprotected * 100 [dr=0, per=0.01]")
    m("RcpFramesOne", num(one_["frames_for_999pct"]), "lorawan_commitment_per.csv: frames_for_999pct [dr=0, per=0.01]")
    m("RcpFramesFive", num(one(cp, dr="0", per="0.05")["frames_for_999pct"]), "lorawan_commitment_per.csv: frames_for_999pct [dr=0, per=0.05]")
    m("RcpFramesTen", num(one(cp, dr="0", per="0.1")["frames_for_999pct"]), "lorawan_commitment_per.csv: frames_for_999pct [dr=0, per=0.1]")
    m("RcpMcOneH", num(one_["mc_hours_for_999pct"], 1), "lorawan_commitment_per.csv: mc_hours_for_999pct [dr=0, per=0.01]")
    m("RcpMcTenH", num(one(cp, dr="0", per="0.1")["mc_hours_for_999pct"], 1), "lorawan_commitment_per.csv: mc_hours_for_999pct [dr=0, per=0.1]")
    m("RcpUniLastTenH", num(one(cp, dr="0", per="0.1")["unicast_last_h"]), "lorawan_commitment_per.csv: unicast_last_h [dr=0, per=0.1]")

    co = rows("fleet_composed.csv")
    for bun, key in (("commitment", "Commit"), ("ml-dsa-44", "Upd")):
        r = one(co, dist="poisson", mean_days="7", bundle=bun, dr="0")
        src = f"fleet_composed.csv [poisson, mean 7 d, dr=0, bundle={bun}]"
        m(f"Rsched{key}Contact", num(r["lead_999_contact_days"], 1), f"{src}: lead_999_contact_days")
        m(f"Rsched{key}Mc", num(r["lead_999_multicast_days"], 1), f"{src}: lead_999_multicast_days")
        m(f"Rsched{key}Btb", num(r["lead_999_mc_sched0d_days"], 1), f"{src}: lead_999_mc_sched0d_days")
        m(f"Rsched{key}Week", num(r["lead_999_mc_sched7d_days"], 1), f"{src}: lead_999_mc_sched7d_days")

    fs = [r for r in rows("freshness_sensitivity.csv") if r["scheme"] == "ml-dsa-44" and r["devices"] == "1000"
          and r["radio"] == "LoRaWAN DR0" and r["rx_class"].startswith("B-od")]
    for var, key in (("4.6 mA", "Base"), ("5.3 mA", "Boost"), ("10.1 mA", "Ten"), ("4.6 mA + host", "Host")):
        r = [x for x in fs if x["variant"] == var]
        r = r[0]  # first block of rows: the idle-log refresh
        m(f"Rsens{key}", num(r["battery_pct_delta90d"], 1),
          f"freshness_sensitivity.csv: battery_pct_delta90d [ml-dsa-44, DR0, B-od, 1000, {var}]")
    m("RsensTenPctMa", num(fs[0]["rx_current_ma_at_10pct"], 1),
      "freshness_sensitivity.csv: rx_current_ma_at_10pct [ml-dsa-44, DR0, B-od, 1000, 4.6 mA]")

    fc = [r for r in rows("freshness_changing.csv") if r["scheme"] == "ml-dsa-44" and r["radio"] == "LoRaWAN DR0"
          and r["rx_class"].startswith("B-od")]
    for per, key in (("0.0", "Zero"), ("0.01", "One"), ("0.05", "Five")):
        r = one(fc, per=per)
        m(f"Rchg{key}", num(r["battery_pct_at_recommended"], 1),
          f"freshness_changing.csv: battery_pct_at_recommended [ml-dsa-44, DR0, B-od, per={per}]")
    m("RchgOccLo", num(min(f(r["rx2_occupancy_pct_at_recommended"]) for r in fc), 1),
      "freshness_changing.csv: min rx2_occupancy_pct_at_recommended [ml-dsa-44, DR0, B-od]")
    m("RchgOccHi", num(max(f(r["rx2_occupancy_pct_at_recommended"]) for r in fc), 1),
      "freshness_changing.csv: max rx2_occupancy_pct_at_recommended [ml-dsa-44, DR0, B-od]")
    st = max(f(r["stale_fraction_per_round"]) for r in fc)
    m("RchgStale", sci(st, braces=True), "freshness_changing.csv: max stale_fraction_per_round [ml-dsa-44, DR0, B-od]")

    dq = rows("fleet_deadline_q.csv")
    for dist, key in (("poisson", "Exp"), ("lognormal", "Log")):
        r = one(dq, dist=dist, mean_days="7", dormant="0.001")
        m(f"Rdorm{key}Seven", num(r["lead_999_days"], 1 if dist == "poisson" else 0),
          f"fleet_deadline_q.csv: lead_999_days [{dist}, mean 7 d, dormant=0.001]")


def main() -> None:
    round4()
    update_check_macros()
    freshness()
    schemes()
    lms_lifecycle()
    bundle()
    energy()
    sensitivity()
    migration()
    attacks()
    gateways()
    baselines()
    b3_light_client()
    OUT.write_text("% Generated by paper/results_macros.py from results/*.csv. Do not edit.\n"
                   "% Each definition is preceded by its source: CSV: column [row selection], and any arithmetic.\n"
                   + "\n".join(_lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(_names)} definitions")


if __name__ == "__main__":
    main()
