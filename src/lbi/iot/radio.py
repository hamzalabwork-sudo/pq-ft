"""Radio and device models: bytes -> frames -> airtime -> receive energy, and
cycles -> time -> CPU energy. These are lower-bound models: they ignore MAC
retransmissions, listening windows, connection setup and protocol headers
beyond those stated (lorawan_device_energy adds Class A uplinks and RX windows
and Class C listening). Sources:

  LoRa time on air: SX1276/77/78/79 datasheet Rev 7 (May 2020), section 4.1.1.7.
  LoRaWAN EU868 max application payload per DR: LoRaWAN RP002-1.0.3, Table 12.
  EU868 868.0-868.6 MHz duty cycle 1%: ERC Recommendation 70-03 (Feb 2025), band h1.5.
  SX1262 RX current 4.6 mA (LoRa 125 kHz, DC-DC): SX1261/2 datasheet Rev 2.2 (Dec 2024), Table 3-5.
  SX1262 TX current 45 mA at +14 dBm (868/915 MHz, optimal PA settings, VBAT 3.3 V):
    same datasheet, Table 3-6.
  BLE 1M: max ATT notification payload 244 B, 702.8 kbps application throughput:
    Nordic S140 SoftDevice Specification (throughput); nRF52840 RX 6.26 mA (DC/DC):
    nRF52840 Product Specification v1.11.
  NB-IoT: Quectel BC66 downlink 25.5 kbps, the rate BC66 LPWA spec V1.5 lists under "single-tone"
  (the label below keeps that wording for CSV compatibility; NB-IoT downlink is not single-tone);
    chipset RX current 60 mA (Martinez et al., IEEE IoT-J 6(3), 2019, fn. 3).
  IEEE 802.15.4 / 6LoWPAN: 127-B PHY frame; 81 B left after MAC header and
    AES-CCM-128 (RFC 4944, section 4); 250 kbps O-QPSK; nRF52840 RX 6.53 mA (DC/DC).
  CPU: nRF52840 64 MHz 3.3 mA at 3 V (DC/DC, cache on); STM32F407 168 MHz 40 mA at
    3.3 V (ART on, peripherals off; DS8626 Rev 12, Table 20).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


# --- LoRa ------------------------------------------------------------------
def lora_time_on_air(payload: int, sf: int, bw: float = 125e3, cr: int = 1, preamble: int = 8,
                     explicit_header: bool = True, crc: bool = True, ldro: bool | None = None) -> float:
    """Seconds on air for one LoRa packet (SX127x datasheet formula). cr=1 is 4/5."""
    t_sym = (2**sf) / bw
    if ldro is None:
        ldro = t_sym > 16e-3  # low-data-rate optimisation mandated above 16 ms symbols
    de = 1 if ldro else 0
    ih = 0 if explicit_header else 1
    num = 8 * payload - 4 * sf + 28 + 16 * (1 if crc else 0) - 20 * ih
    n_payload = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25) * t_sym + n_payload * t_sym


LORAWAN_OVERHEAD = 13  # MHDR 1 + FHDR 7 (no FOpts) + FPort 1 + MIC 4
EU868_MAX_APP_PAYLOAD = {0: 51, 1: 51, 2: 51, 3: 115, 4: 222, 5: 222}  # RP002-1.0.3 Table 12
EU868_SF = {0: 12, 1: 11, 2: 10, 3: 9, 4: 8, 5: 7}
# LoRaWAN Fragmented Data Block Transport (TS004-1.0.0, DataFragment command): every fragment is
# sent on the fragmentation FPort (201; already in LORAWAN_OVERHEAD) as the command
# DataFragment = CID (1 B, 0x08) || IndexAndN (2 B: FragIndex 2 bits, fragment number N 14 bits)
# || payload. So 3 B of each FRMPayload are header: 48 B of bundle data per frame at DR0-2.
TS004_FRAG_HEADER = 3


def frag_frames(nbytes: int, payload: int, header: int = 0) -> tuple[int, int, int]:
    """(frames, full frames, bytes in the last partial frame) for nbytes of bundle data when each
    frame of at most `payload` application bytes carries a `header`-byte fragment header."""
    data = payload - header
    full, last = divmod(nbytes, data)
    return max(1, full + (1 if last else 0)), full, last


@dataclass(frozen=True)
class Radio:
    name: str
    frame_payload: int  # application bytes per frame
    airtime: Callable[[int], float]  # seconds to receive one frame carrying n app bytes
    rx_current_a: float
    voltage: float
    duty_cycle: float = 1.0  # sender-side regulatory duty cycle (limits delivery time)

    def frames(self, nbytes: int) -> int:
        return max(1, math.ceil(nbytes / self.frame_payload))

    def receive(self, nbytes: int) -> dict:
        n = self.frames(nbytes)
        full, last = divmod(nbytes, self.frame_payload)
        t = full * self.airtime(self.frame_payload) + (self.airtime(last) if last else 0.0)
        return {
            "frames": n,
            "airtime_s": t,
            "rx_energy_mj": t * self.rx_current_a * self.voltage * 1e3,
            "min_delivery_s": t / self.duty_cycle,
        }


def lorawan_eu868(dr: int, max_payload: int | None = None) -> Radio:
    """max_payload: application bytes per frame; None = the RP002 Table 12 limit (sensitivity only)."""
    sf = EU868_SF[dr]
    # LoRaWAN downlinks carry no payload CRC
    return Radio(
        f"LoRaWAN EU868 DR{dr} (SF{sf})", EU868_MAX_APP_PAYLOAD[dr] if max_payload is None else max_payload,
        lambda n, sf=sf: lora_time_on_air(n + LORAWAN_OVERHEAD, sf, crc=False),
        rx_current_a=4.6e-3, voltage=3.3, duty_cycle=0.01,
    )


# Device-side LoRaWAN energy beyond the downlink airtime (Class A and Class C).
# TX current: set from the SX1261/2 datasheet (see SX1262_TX_A below); RX as above.
SX1262_RX_A = 4.6e-3
SX1262_TX_A = 45e-3  # +14 dBm (EU868 limit), optimal PA settings; datasheet Rev 2.2 Table 3-6
RX_WINDOW_SYMBOLS = 6  # preamble-detection timeout of an RX window that carries no frame
UPLINK_BYTES = LORAWAN_OVERHEAD + 1  # an empty confirmed-style uplink that only opens RX windows


# EU868 Class A receive windows and downlink sub-bands (used by fleet.lorawan_cell_ext).
# RX1 opens RECEIVE_DELAY1 = 1 s and RX2 RECEIVE_DELAY2 = 2 s after the end of the uplink; RX1 uses the
# uplink channel at DR = max(uplink DR - RX1DROffset, 0) (EU868 RX1DROffset 0..5), RX2 a fixed frequency
# and DR, by default 869.525 MHz / DR0 (RP002-1.0.3 s2.4.7). Gateway duty cycle per ERC Rec. 70-03 (Feb
# 2025) Annex 1: h1.4 865-868 MHz 1%, h1.5 868.0-868.6 MHz 1% (the three default channels 868.1/868.3/
# 868.5 MHz, RP002 Table 6), h1.7 869.4-869.65 MHz 10% (RX2). The duty cycle is per band, shared by all
# channels in it. ChirpStack's default network config is rx_window = 0 ("RX1 / RX2"), rx1_dr_offset = 0,
# rx2_dr = 0, rx2_frequency = 869525000 (https://www.chirpstack.io/docs/chirpstack/configuration.html).
RECEIVE_DELAY1_S = 1.0
RECEIVE_DELAY2_S = 2.0
EU868_SUBBAND_DUTY = {"h1.4": 0.01, "h1.5": 0.01, "h1.7": 0.10}
RX2_SUBBAND = "h1.7"
EU868_DEFAULT_CHANNEL_BANDS = ("h1.5", "h1.5", "h1.5")  # 868.1, 868.3, 868.5 MHz
# The Things Network's EU863-870 plan adds 867.1-867.9 MHz (h1.4) to the three default channels
# (https://www.thethingsnetwork.org/docs/lorawan/frequency-plans/).
TTN_EU868_CHANNEL_BANDS = ("h1.5",) * 3 + ("h1.4",) * 5


def eu868_rx1_dr(uplink_dr: int, offset: int = 0) -> int:
    """RX1 data rate for an EU868 uplink at uplink_dr with RX1DROffset offset (RP002-1.0.3 s2.4.7)."""
    if not 0 <= offset <= 5:
        raise ValueError("EU868 RX1DROffset must be 0..5")
    return max(uplink_dr - offset, 0)


def uplink_time_on_air(dr: int) -> float:
    """Time on air of the empty UPLINK_BYTES uplink at EU868 DR dr (explicit header, CRC on)."""
    return lora_time_on_air(UPLINK_BYTES, EU868_SF[dr], crc=True)


def lorawan_device_energy(bundle_bytes: int, dr: int, *, duty: float = 0.10, redundancy: float = 0.0,
                          setup_frames: int = 3, tx_current_a: float | None = None,
                          voltage: float = 3.3, frag_header: int = 0, rx_current_a: float | None = None,
                          max_payload: int | None = None) -> dict:
    """Energy (J) one device spends to obtain a bundle over LoRaWAN EU868 at data rate dr.

    class_a_piggyback  Class A, one downlink frame after each *existing* application
                       uplink: only the downlink reception is extra (RX windows open anyway).
    class_a_dedicated  Class A, the device sends one extra uplink per frame to pull the
                       bundle: + uplink TX + an empty RX1 window per frame.
    class_c            Class C multicast (TS005): the receiver listens continuously while
                       the gateway, limited by its duty cycle, sends frames*(1+redundancy)
                       frames, plus setup_frames unicast setup frames (piggy-backed).
    frag_header        bytes of each frame taken by a fragmentation header (TS004: 3), 0 = none.
    rx_current_a       receive current (A); None = SX1262_RX_A (sensitivity only).
    max_payload        application bytes per frame; None = the RP002 Table 12 limit (sensitivity only)."""
    tx_a = tx_current_a if tx_current_a is not None else SX1262_TX_A
    if tx_a is None:
        raise ValueError("SX1262 TX current not set")
    rx_a = rx_current_a if rx_current_a is not None else SX1262_RX_A
    r = lorawan_eu868(dr, max_payload)
    sf = EU868_SF[dr]
    if frag_header:
        frames, full, last = frag_frames(bundle_bytes, r.frame_payload, frag_header)
        dl = full * r.airtime(r.frame_payload) + (r.airtime(last + frag_header) if last else 0.0)
    else:
        frames = r.frames(bundle_bytes)
        dl = r.receive(bundle_bytes)["airtime_s"]
    t_frame = r.airtime(r.frame_payload)
    e_rx = dl * rx_a * voltage
    t_ul = lora_time_on_air(UPLINK_BYTES, sf, crc=True)
    t_win = RX_WINDOW_SYMBOLS * (2**sf) / 125e3
    e_ded = e_rx + frames * (t_ul * tx_a + t_win * rx_a) * voltage
    sent = math.ceil(frames * (1 + redundancy))
    listen = sent * t_frame / duty
    setup = setup_frames * t_frame * rx_a * voltage
    e_c = listen * rx_a * voltage + setup
    return {"frames": frames, "downlink_airtime_s": dl, "uplink_airtime_s": t_ul,
            "class_a_piggyback_j": e_rx, "class_a_dedicated_j": e_ded,
            "class_a_dedicated_min_hours": frames * t_ul / 0.01 / 3600,  # 1% uplink duty cycle (h1.5)
            "class_c_listen_s": listen, "class_c_j": e_c}


# --- LoRaWAN Class B (analytic model; not a measurement) ---------------------------------------
# Timing: LoRaWAN L2 1.0.4 (TS001-1.0.4) s11.1-11.2, Table 58/59: beacon period 128 s, BEACON_RESERVED
# 2.120 s, BEACON_GUARD 3.000 s, BEACON_WINDOW 122.880 s = 4096 ping slots of 30 ms; periodicity k:
# PingNb = 2^(7-k) slots per beacon period, PingPeriod = 2^(5+k) slots (= 0.96 * 2^k s), PingOffset
# pseudo-random in [0, PingPeriod) per beacon period. Beacon PHY: s13.1, preamble of 10 unmodulated
# symbols, implicit header, no CRC. EU868: RP002-1.0.3 s2.4.8: beacon DR3 (SF9/125 kHz), CR 4/5, at
# 869.525 MHz; default Class B ping-slot frequency 869.525 MHz (the RX2 frequency, ERC 70-03 band h1.7,
# 10% duty cycle); default PING_SLOT_DATARATE = the beacon DR (s2.3). Beacon payload 17 B
# (RP002-1.0.3 s2.4.8 footnote 16).
BEACON_PERIOD_S = 128.0
BEACON_RESERVED_S = 2.120
BEACON_GUARD_S = 3.000
PING_SLOT_S = 0.030
PING_SLOTS = 4096
EU868_BEACON_SF = 9
EU868_BEACON_PAYLOAD = 17
BEACON_PREAMBLE_SYMBOLS = 10


def beacon_time_on_air() -> float:
    """EU868 Class B beacon: 17 B at SF9/125 kHz, 10-symbol preamble, implicit header, no CRC (152.6 ms)."""
    return lora_time_on_air(EU868_BEACON_PAYLOAD, EU868_BEACON_SF, preamble=BEACON_PREAMBLE_SYMBOLS,
                            explicit_header=False, crc=False)


def ping_nb(periodicity: int) -> int:
    """Ping slots per beacon period for periodicity k in 0..7."""
    if not 0 <= periodicity <= 7:
        raise ValueError("Class B periodicity must be 0..7")
    return 2 ** (7 - periodicity)


def ping_period_slots(periodicity: int) -> int:
    ping_nb(periodicity)
    return 2 ** (5 + periodicity)


def ping_window_s(sf: int, symbols: int = RX_WINDOW_SYMBOLS, rx_error_s: float = 0.0) -> float:
    """Receive time of a ping slot that carries no frame: the preamble-detection timeout. With
    rx_error_s = 0 it is `symbols` LoRa symbols (6, as for an empty Class A RX window: the default
    MinRxSymbols of Semtech's LoRaMac-node). With a clock error it follows LoRaMac-node's window
    MAX((2*symbols - 8)*Tsym + 2*rx_error, symbols*Tsym). An assumption, not a measurement."""
    t_sym = 2**sf / 125e3
    return max((2 * symbols - 8) * t_sym + 2 * rx_error_s, symbols * t_sym)


def lorawan_classb_energy(dr: int, *, frames_sent: int, slots_opened: int, beacons: int,
                          setup_frames: int = 3, beacon_search_s: float = BEACON_PERIOD_S,
                          window_symbols: int = RX_WINDOW_SYMBOLS, rx_error_s: float = 0.0,
                          voltage: float = 3.3) -> dict:
    """Energy (J) one Class B multicast receiver spends on a session (analytic model).

    frames_sent    multicast frames the gateway sent in the group's ping slots (all received, full size)
    slots_opened   group ping slots the device opened during the session (incl. those with a frame)
    beacons        beacons received during the session (each: full beacon time on air)
    setup_frames   unicast setup frames, piggybacked on Class A uplinks: reception only (as for Class C)
    beacon_search_s  listening to acquire the first beacon before the session; default one beacon
                   period (worst case, no prior time synchronisation)
    Empty ping slots cost the preamble-detection window ping_window_s()."""
    r = lorawan_eu868(dr)
    sf = EU868_SF[dr]
    t_frame = r.airtime(r.frame_payload)
    w = ping_window_s(sf, window_symbols, rx_error_s)
    p = SX1262_RX_A * voltage
    e = {"frame_airtime_s": t_frame, "ping_window_s": w, "beacon_airtime_s": beacon_time_on_air(),
         "e_frames_j": frames_sent * t_frame * p,
         "e_idle_slots_j": (slots_opened - frames_sent) * w * p,
         "e_beacons_j": beacons * beacon_time_on_air() * p,
         "e_setup_j": setup_frames * t_frame * p,
         "e_beacon_search_j": beacon_search_s * p}
    e["class_b_j"] = e["e_frames_j"] + e["e_idle_slots_j"] + e["e_beacons_j"] + e["e_setup_j"] + e["e_beacon_search_j"]
    return e


def ble_1m() -> Radio:
    rate = 702.8e3
    return Radio("BLE 1M (notifications)", 244, lambda n: 8 * n / rate, rx_current_a=6.26e-3, voltage=3.0)


def nbiot_bc66() -> Radio:
    rate = 25.5e3
    return Radio("NB-IoT (BC66, single-tone DL)", 1000, lambda n: 8 * n / rate,
                 rx_current_a=60e-3, voltage=3.3)


def ieee802154() -> Radio:
    us_per_byte = 32e-6  # 250 kbps
    phy_extra = 6  # 4 preamble + 1 SFD + 1 PHR
    mac_sec_overhead = 127 - 81  # MAC header + AES-CCM-128 (RFC 4944)
    return Radio("IEEE 802.15.4 (6LoWPAN, secured)", 81,
                 lambda n: (n + mac_sec_overhead + phy_extra) * us_per_byte,
                 rx_current_a=6.53e-3, voltage=3.0)


def all_radios() -> list[Radio]:
    return [lorawan_eu868(0), lorawan_eu868(5), nbiot_bc66(), ieee802154(), ble_1m()]


# --- CPU ---------------------------------------------------------------------
@dataclass(frozen=True)
class Platform:
    name: str
    hz: float
    current_a: float
    voltage: float

    def run(self, cycles: float) -> dict:
        t = cycles / self.hz
        return {"cpu_s": t, "cpu_energy_mj": t * self.current_a * self.voltage * 1e3}


NRF52840 = Platform("nRF52840 @64 MHz", 64e6, 3.3e-3, 3.0)
STM32F407 = Platform("STM32F407 @168 MHz", 168e6, 40e-3, 3.3)
