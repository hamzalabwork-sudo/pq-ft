"""Fleet-scale migration to PQ trust anchors (RQ2).

Two questions, two models.

A. Deadline coverage. In-band migration (C3) delivers PQ witness keys and the
   PQ-cosigned checkpoint C* in an update authenticated by the *current*
   (classical) keys, so it must reach a device before Q-day. A device that has
   not been reached by then can no longer be migrated in-band. Each device
   contacts the update service as a stationary renewal process with mean gap
   ``mean``. The rollout is staged: device i becomes eligible at a uniform time
   in [0, ramp]. A fraction ``dormant`` never connects before the deadline.
   Gap distributions are scenario parameters, not measurements:
     * periodic  – fixed gap, random phase
     * poisson   – exponential gaps
     * lognormal – log-normal gaps with the same mean and shape ``sigma`` (heavy tail)
   Stationary residual time = U * (length-biased gap), sampled exactly.

B. LoRaWAN cell capacity. One gateway must deliver a bundle of B bytes to D
   Class A devices. Downlinks use RX2 (869.525 MHz, RP002-1.0.3 s2.4.7), a band
   with a 10% duty cycle (ERC 70-03 h1.7). After each frame of airtime t the
   gateway stays silent for t*(1/duty - 1). A Class A device can receive one
   frame per uplink, and uplinks every ``period`` (+/- ``jitter``, so that devices drift
   relative to each other) from a random phase.
     * unicast   – frames sent one per device uplink, devices served as they come
     * multicast – after ``setup_frames`` unicast frames per device, one Class C
                   session (TS005) broadcasts all frames (+ redundancy) to everyone
   ``redundancy`` adds extra multicast frames.
     * frame loss (``per``, default 0): each downlink frame is lost independently with
       probability per. Unicast: a lost frame is re-sent at the device's next uplink (it
       still occupies the gateway's airtime and off-time). Multicast: setup frames are
       unicast as above; a device completes the broadcast iff it receives at least
       ``frames`` of the frames*(1+redundancy) broadcast frames, i.e. an IDEAL erasure code
       (TS004's low-density FEC needs slightly more), otherwise it never completes (inf).
     * fragmentation (``frag_header``, default 0): bytes of each frame taken by a
       fragment header (TS004 DataFragment: 3 B), so fewer bundle bytes per frame.
     * classb (lorawan_classb_cell) – the same unicast setup, then a Class B multicast session
                   (TS005 McClassBSessionReq) from the next beacon: the gateway sends one frame per
                   ping slot of the group (periodicity k: a slot every 0.96*2^k s inside the beacon
                   window, L2 1.0.4 s11) whenever its 10% duty cycle allows. EU868 ping slots default
                   to 869.525 MHz (RP002-1.0.3 s2.4.8), i.e. the RX2 sub-band h1.7. An analytic slot-level
                   model, not a measurement; device energy in radio.lorawan_classb_energy.
     * B2 (lorawan_cell_ext) – a mix of device data rates, the gateway answering in RX1 (1% sub-band) as
                   well as RX2, and 1, 2 or 4 gateways; simulated with the same seed and method, and equal to
                   lorawan_cell in its default configuration (assumptions in the B2 section below).

C. Deadline-critical commitment. Only the AUTHENTICITY of the new trust anchors is
   deadline-critical. Before Q-day the vendor logs, under its current Ed25519 key, a short
   commitment to the new PQ keys, the policy and the epoch e0 of the PQ-cosigned checkpoint
   C*; a device accepts it only with an inclusion proof against a checkpoint it trusts, so
   the commitment is as public as any release. The keys and C* (with its PQ cosignatures)
   can follow at any time, even after Q-day: the device checks the keys against the
   commitment (hash only) and C* against the committed keys. A device accepts one logged
   commitment and refuses any later one; recovery from a wrong one is out of band.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .radio import (BEACON_PERIOD_S, BEACON_RESERVED_S, EU868_MAX_APP_PAYLOAD, PING_SLOT_S, beacon_time_on_air,
                    frag_frames, lorawan_eu868, ping_nb, ping_period_slots)

DAY = 86_400.0
HOUR = 3_600.0


# =============================================================================
# A. Deadline coverage
# =============================================================================
@dataclass(frozen=True)
class ContactModel:
    dist: str  # periodic | poisson | lognormal
    mean_s: float
    sigma: float = 1.5  # lognormal shape

    def residual(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Time from an arbitrary instant to the next contact (stationary renewal)."""
        m = self.mean_s
        if self.dist == "periodic":
            return rng.uniform(0.0, m, n)
        if self.dist == "poisson":
            return rng.exponential(m, n)
        if self.dist == "lognormal":
            mu = math.log(m) - self.sigma**2 / 2  # so that E[gap] = m
            biased = rng.lognormal(mu + self.sigma**2, self.sigma, n)  # length-biased gap
            return rng.uniform(0.0, 1.0, n) * biased
        raise ValueError(self.dist)


def migration_times(model: ContactModel, n: int, ramp_s: float, dormant: float = 0.0,
                    seed: int = 0) -> np.ndarray:
    """Time (from rollout start) at which each device holds the PQ trust anchors; inf if never.
    Exactly round(n * dormant) devices, chosen at random, are dormant."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, ramp_s, n) + model.residual(rng, n)
    if dormant > 0:
        t[rng.choice(n, size=round(n * dormant), replace=False)] = np.inf
    return t


def poisson_fraction(lead_s: float, mean_s: float, ramp_s: float) -> float:
    """Closed form of P(T <= L) for the poisson model without dormant devices (validation)."""
    if ramp_s == 0:
        return 1 - math.exp(-lead_s / mean_s)
    a = min(lead_s, ramp_s)
    return (a - mean_s * (math.exp(-(lead_s - a) / mean_s) - math.exp(-lead_s / mean_s))) / ramp_s


# =============================================================================
# B. LoRaWAN cell
# =============================================================================
@dataclass(frozen=True)
class CellResult:
    frames_per_device: int
    frame_airtime_s: float
    completion_s: np.ndarray  # per device (inf: never completes)
    @property
    def median_s(self) -> float:
        return float(np.median(self.completion_s))

    @property
    def last_s(self) -> float:
        return float(np.max(self.completion_s))

    @property
    def fraction_done(self) -> float:
        return float(np.mean(np.isfinite(self.completion_s)))


def _unicast_schedule(frames: int, devices: int, period_s: float, gap_s: float,
                      rng: np.random.Generator, jitter: float = 0.1, start_s: float = 0.0,
                      per: float = 0.0, loss_seed: int = 0, mark: int | None = None):
    """Event-level RX2 scheduler. Each device uplinks every period*(1 +/- jitter); after an
    uplink the gateway sends that device its next frame if the duty cycle allows
    (it has been silent for gap_s since its last frame), else the opportunity is lost.
    A sent frame is lost with probability per (independent; separate random stream, so
    per = 0 reproduces the loss-free schedule exactly) and then re-sent at a later uplink.
    Returns per-device completion times; with ``mark``, also the times at which each device held its
    first ``mark`` frames (e.g. a commitment sent ahead of the anchors in one stream)."""
    import heapq
    import random

    if frames <= 0:  # nothing to send: every device is done at once (and rng is not consumed)
        return np.full(devices, float(start_s)) if mark is None else (np.full(devices, float(start_s)),) * 2
    r = random.Random(int(rng.integers(2**63)))
    lo, hi = period_s * (1 - jitter), period_s * (1 + jitter)
    heap = [(start_s + r.uniform(0.0, period_s), i) for i in range(devices)]
    heapq.heapify(heap)
    remaining = [frames] * devices
    done = np.zeros(devices)
    marked = np.zeros(devices)
    free_at = start_s
    left = devices
    lost = random.Random(loss_seed) if per > 0 else None
    while left:
        u, dev = heapq.heappop(heap)
        if u >= free_at:
            free_at = u + gap_s
            if lost is not None and lost.random() < per:
                heapq.heappush(heap, (u + r.uniform(lo, hi), dev))
                continue
            remaining[dev] -= 1
            if mark is not None and frames - remaining[dev] == mark:
                marked[dev] = u
            if remaining[dev] == 0:
                done[dev] = u
                left -= 1
                continue
        heapq.heappush(heap, (u + r.uniform(lo, hi), dev))
    return done if mark is None else (done, marked)


def lorawan_cell(bundle_bytes: int, devices: int, period_s: float, dr: int = 0,
                 duty: float = 0.10, mode: str = "unicast", setup_frames: int = 3,
                 redundancy: float = 0.0, seed: int = 0, per: float = 0.0,
                 frag_header: int = 0, max_payload: int | None = None) -> CellResult:
    """max_payload: application bytes per frame; None = the RP002 Table 12 limit (sensitivity only)."""
    radio = lorawan_eu868(dr, max_payload)
    payload = EU868_MAX_APP_PAYLOAD[dr] if max_payload is None else max_payload
    t_frame = radio.airtime(payload)  # every frame is sent full (fragments are equal-sized)
    gap = t_frame / duty  # airtime + off-time
    frames = math.ceil(bundle_bytes / payload) if not frag_header else frag_frames(bundle_bytes, payload, frag_header)[0]
    rng = np.random.default_rng(seed)
    if mode == "unicast":
        done = _unicast_schedule(frames, devices, period_s, gap, rng, per=per, loss_seed=seed + 7919)
    elif mode == "multicast":
        setup_done = _unicast_schedule(setup_frames, devices, period_s, gap, rng, per=per,
                                       loss_seed=seed + 7919).max()
        sent = math.ceil(frames * (1 + redundancy))
        broadcast = sent * gap
        done = np.full(devices, setup_done + broadcast)
        if per > 0:  # ideal erasure code: complete iff >= frames of the sent frames arrive
            got = np.random.default_rng(seed + 104729).binomial(sent, 1 - per, devices)
            done[got < frames] = np.inf
    else:
        raise ValueError(mode)
    return CellResult(frames, t_frame, done)


@dataclass(frozen=True)
class ClassBSchedule:
    """Gateway-side schedule of one Class B multicast broadcast, from the session start (a beacon)."""
    sent: int
    end_s: float  # end of the last frame, from the session start
    slots_opened: int  # group ping slots from the session start up to the last frame's slot
    beacons: int  # beacons from the session start up to end_s (the first one included)
    starts: tuple[float, ...] = ()  # start time of each frame, from the session start


def classb_broadcast(sent: int, dr: int, periodicity: int, duty: float = 0.10, seed: int = 0) -> ClassBSchedule:
    """Slot-level schedule of a Class B multicast session (analytic simulation, LoRaWAN L2 1.0.4 s11).

    The session starts at a beacon. In each beacon period the group's ping slots start at
    BEACON_RESERVED + (PingOffset + j*PingPeriod)*30 ms, j < PingNb; PingOffset is drawn uniformly per
    beacon period (a stand-in for the AES-based pseudo-random offset of s11.2). The gateway sends the
    next frame in a slot iff its duty cycle allows (silent for airtime/duty since its last frame), as
    in lorawan_cell. Beacons are sent on the same 10% sub-band (EU868, 869.525 MHz), so each beacon also
    adds beacon airtime/duty to the gateway's silence. BEACON_GUARD (3 s) exceeds the longest frame
    (2.79 s at DR0), so a frame never overlaps the next beacon."""
    radio = lorawan_eu868(dr)
    t_frame = radio.airtime(EU868_MAX_APP_PAYLOAD[dr])
    gap, b_gap = t_frame / duty, beacon_time_on_air() / duty
    nb, per_slots = ping_nb(periodicity), ping_period_slots(periodicity)
    rng = np.random.default_rng(seed)
    free_at, opened, period = 0.0, 0, 0
    starts: list[float] = []
    while True:
        b = period * BEACON_PERIOD_S
        free_at = max(free_at, b) + b_gap
        offset = int(rng.integers(per_slots))
        for j in range(nb):
            s = b + BEACON_RESERVED_S + (offset + j * per_slots) * PING_SLOT_S
            opened += 1
            if s >= free_at:
                free_at = s + gap
                starts.append(s)
                if len(starts) == sent:
                    return ClassBSchedule(sent, s + t_frame, opened, period + 1, tuple(starts))
        period += 1


def lorawan_classb_cell(bundle_bytes: int, devices: int, period_s: float, dr: int, periodicity: int,
                        duty: float = 0.10, setup_frames: int = 3, redundancy: float = 0.0, seed: int = 0,
                        frag_header: int = 0) -> dict:
    """Class B multicast delivery to a cell (analytic simulation). Setup: setup_frames unicast frames per
    device on Class A uplinks, simulated exactly as for Class C in lorawan_cell (same seed, so the same
    setup time). The session then starts at the next beacon (TS005 McClassBSessionReq gives the session
    start; we align it with the beacon period) and runs classb_broadcast. All devices finish together."""
    payload = EU868_MAX_APP_PAYLOAD[dr]
    t_frame = lorawan_eu868(dr).airtime(payload)
    gap = t_frame / duty
    frames = math.ceil(bundle_bytes / payload) if not frag_header else frag_frames(bundle_bytes, payload, frag_header)[0]
    rng = np.random.default_rng(seed)
    setup = _unicast_schedule(setup_frames, devices, period_s, gap, rng, loss_seed=seed + 7919).max()
    start = math.ceil(setup / BEACON_PERIOD_S) * BEACON_PERIOD_S
    sent = math.ceil(frames * (1 + redundancy))
    sch = classb_broadcast(sent, dr, periodicity, duty, seed=seed + 31337)
    return {"frames": frames, "sent": sent, "frame_airtime_s": t_frame, "setup_s": float(setup),
            "session_start_s": start, "broadcast_s": sch.end_s, "done_s": start + sch.end_s,
            "slots_opened": sch.slots_opened, "beacons": sch.beacons}


def multicast_completion(frames: int, sent: int, per: float) -> float:
    """P(a device receives >= frames of `sent` broadcast frames), independent loss per (exact)."""
    q = 1 - per
    return float(sum(math.comb(sent, j) * q**j * per ** (sent - j) for j in range(frames, sent + 1)))


def redundancy_for(frames: int, per: float, target: float = 0.99) -> tuple[int, float]:
    """Smallest number of broadcast frames (and the redundancy) such that a device completes with
    probability >= target (ideal erasure code)."""
    sent = frames
    while multicast_completion(frames, sent, per) < target:
        sent += 1
    return sent, sent / frames - 1


# =============================================================================
# B2. LoRaWAN cell with a data-rate mix, RX1 and several gateways (simulation)
# =============================================================================
# Extends the B model above; with dr_mix=None, gateways=1, windows=("rx2",) and rx2_dr=None it is the B
# model (same random streams, same arithmetic), so the published cells reproduce exactly (tests/test_fleet.py).
#
# Assumptions (beyond those of B):
#  * Data-rate mix. Each device keeps one uplink DR for the whole delivery (ADR has converged). A mix
#    {DR: fraction} is allocated exactly (largest remainder) and shuffled over the devices with a separate
#    random stream. No published measurement gives the device-level SF mix of a typical managed cell, so
#    the mixes are scenarios (see ADR_MIXES): two from the ns-3 study of Van den Abeele et al. (IEEE IoT-J
#    4(6), 2017, arXiv:1705.05899, Table IV: devices uniform in a 6.1-km disc, SF = lowest with PER <= 1%
#    to the closest gateway; a simulation, not a measurement) and one from the passive single-gateway
#    measurement of Kocak et al. (Sensors 26(21):6855, 2026, Table 3, data uplinks in Ankara: 9,126 SF12
#    and 2,974 SF8-SF11 frames, no SF7; frames, not devices, and the split of SF8-SF11 is not given, so we
#    split it evenly, an assumption).
#  * Receive windows. RX1 at max(uplink DR - RX1DROffset, 0) on the uplink channel, whose sub-band (h1.5
#    for the three default channels; h1.4 or h1.5 for TTN's eight) has a 1% duty cycle; RX2 at
#    rx2_dr (None: the device's uplink DR, i.e. the network sets RX2 per device with RXParamSetupReq, which
#    for a single-DR cell is the B model; 0: the RP002 default) on 869.525 MHz, h1.7, 10%. The uplink
#    channel is drawn uniformly per uplink. For each uplink the network server tries the gateways that
#    heard it, best link first (a Class A downlink must go through a gateway that received the uplink;
#    ChirpStack docs), and on each gateway the windows in the order given (("rx1", "rx2") is ChirpStack's
#    default rx_window = 0); it sends one frame in the first window whose sub-band duty cycle allows it
#    (silent for airtime/duty since its last frame on that sub-band, as in B) and whose transmission does not
#    overlap another frame of that gateway (one transmit chain). Otherwise the uplink is lost for the bundle.
#    Frame start = uplink start + uplink airtime (14-B empty uplink) + 1 s (RX1) or 2 s (RX2); we time the
#    gateway relative to the RX2 start of the cell's slowest uplink DR, a constant shift. Completion is
#    recorded at the uplink, as in B. Uplink collisions, gateway half-duplex blocking of uplinks and frame
#    loss are not modelled (as in B).
#  * Bytes per frame. Every frame occupies the gateway as a full frame at its DR (as in B), but frames of
#    one device may use different DRs (RX1 vs RX2), so unicast is a byte stream: each frame carries up to the
#    DR's maximum application payload (RP002 Table 12) of the remaining bytes, i.e. the application can
#    re-chunk per frame (an upper bound on what fixed-size TS004 fragments allow). Device receive energy uses
#    the bytes actually carried (as lorawan_device_energy does), SX1262 RX 4.6 mA at 3.3 V.
#  * Several gateways (geometry of Van den Abeele et al.): devices uniform in a disc of radius R; 1 gateway
#    at the centre, 2 at (+-R/2, 0), 4 at the corners of a centred square with diagonal R. SF ranges: the
#    radius of SF s is R*sqrt(cumulative fraction of SF7..s) in their one-gateway row (11/6/8/12/20/43%),
#    which gives SF7..SF11 radii 0.332..0.755 R in steps of about 1.23 (2.5 dB per SF at path-loss exponent 3);
#    the SF12 radius extends this geometric step (0.927 R). With ADR (sf=None) a device takes the lowest SF
#    whose range covers its closest gateway (SF12 if none does). A gateway hears a device iff it lies within
#    the range of the device's SF; a device out of every range is heard by its closest gateway only. Downlink
#    reach equals uplink reach (RX1 is sent at 14 dBm like the uplink; RX2 may use 27 dBm, not credited).
#    Each gateway has its own sub-band budgets.
#  * Multicast (Class C, TS005). Setup frames as in B (unicast, full frames, now with the windows and
#    gateways above). groups="lowest": one session at the lowest DR in the cell; groups="per_dr": one session
#    per DR present, run one after another, fastest first, all after the last device's setup, on 869.525 MHz
#    at 10%. With several gateways every gateway that covers a group member sends the session; their
#    transmissions of one frame are staggered, which fits in the 9x-airtime off-time for G <= 10, so the
#    broadcast time is that of one gateway (analytic). Class C energy: listening for the own session's frames
#    times airtime/duty (as in B) plus the setup frames received.
VDA_SF_MIX = {1: {7: 0.11, 8: 0.06, 9: 0.08, 10: 0.12, 11: 0.20, 12: 0.43},  # Van den Abeele et al. Table IV
              2: {7: 0.21, 8: 0.10, 9: 0.17, 10: 0.18, 11: 0.16, 12: 0.18},
              4: {7: 0.40, 8: 0.16, 9: 0.23, 10: 0.17, 11: 0.04, 12: 0.00}}
SF_TO_DR = {12: 0, 11: 1, 10: 2, 9: 3, 8: 4, 7: 5}
_KOCAK_SF12 = 9126 / 12100  # Kocak et al. 2026, Table 3, data uplinks
ADR_MIXES = {
    "vda-1gw": {SF_TO_DR[s]: f for s, f in VDA_SF_MIX[1].items()},
    "vda-4gw": {SF_TO_DR[s]: f for s, f in VDA_SF_MIX[4].items() if f > 0},
    "kocak-2026": {0: _KOCAK_SF12, **{dr: (1 - _KOCAK_SF12) / 4 for dr in (1, 2, 3, 4)}},
}


def sf_ranges(mix: dict[int, float] | None = None) -> dict[int, float]:
    """Range of each SF as a fraction of the disc radius R (see the assumptions above)."""
    mix = mix or VDA_SF_MIX[1]
    cum, r = 0.0, {}
    for sf in range(7, 12):
        cum += mix[sf]
        r[sf] = math.sqrt(cum)
    r[12] = r[11] * (r[11] / r[7]) ** (1 / 4)
    return r


def gateway_positions(gateways: int) -> list[tuple[float, float]]:
    """Gateway positions in a unit disc, as in Van den Abeele et al. (Fig. 7)."""
    if gateways == 1:
        return [(0.0, 0.0)]
    if gateways == 2:
        return [(-0.5, 0.0), (0.5, 0.0)]
    if gateways == 4:
        a = 0.5 / math.sqrt(2)
        return [(a, a), (-a, a), (-a, -a), (a, -a)]
    raise ValueError("gateways must be 1, 2 or 4")


def disc_geometry(devices: int, gateways: int, seed: int, sf: int | None = None
                  ) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """(uplink DR per device, gateways that hear each device, best first) for devices uniform in the unit
    disc. sf=None: ADR (lowest SF whose range covers the closest gateway); else every device at that SF."""
    rng = np.random.default_rng(seed)
    rad, th = np.sqrt(rng.uniform(0.0, 1.0, devices)), rng.uniform(0.0, 2 * math.pi, devices)
    xy = np.stack([rad * np.cos(th), rad * np.sin(th)], axis=1)
    gw = np.array(gateway_positions(gateways))
    d = np.linalg.norm(xy[:, None, :] - gw[None, :, :], axis=2)
    ranges = sf_ranges()
    drs, heard = np.zeros(devices, dtype=int), []
    for i in range(devices):
        order = np.argsort(d[i], kind="stable")
        s = sf if sf is not None else next((x for x in range(7, 13) if d[i, order[0]] <= ranges[x]), 12)
        drs[i] = SF_TO_DR[s]
        h = tuple(int(j) for j in order if d[i, j] <= ranges[s]) or (int(order[0]),)
        heard.append(h)
    return drs, heard


def assign_mix(devices: int, mix: dict[int, float], seed: int) -> np.ndarray:
    """Uplink DR per device: exact counts by largest remainder, shuffled (separate random stream)."""
    keys = sorted(mix)
    raw = np.array([mix[k] for k in keys]) / sum(mix.values()) * devices
    n = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - n), kind="stable")[: devices - n.sum()]:
        n[j] += 1
    drs = np.repeat(keys, n)
    np.random.default_rng(seed).shuffle(drs)
    return drs


@dataclass(frozen=True)
class ExtCellResult:
    completion_s: np.ndarray  # per device
    energy_j: np.ndarray  # per device receive energy (unicast: frames received; multicast: setup + listening)
    dev_dr: np.ndarray
    n_heard: np.ndarray  # gateways that hear each device
    frames: int  # frames sent (unicast: all devices; multicast: setup frames)
    rx1_frames: int
    setup_s: float = float("nan")  # multicast: last setup frame
    broadcast_s: float = float("nan")  # multicast: all sessions

    @property
    def median_s(self) -> float:
        return float(np.median(self.completion_s))

    @property
    def last_s(self) -> float:
        return float(np.max(self.completion_s))

    @property
    def rx1_share(self) -> float:
        return self.rx1_frames / self.frames if self.frames else 0.0


def _unicast_schedule_ext(need: int, byte_mode: bool, dev_dr: np.ndarray, heard: list[tuple[int, ...]],
                          n_gateways: int, period_s: float, rng: np.random.Generator, *, windows: tuple[str, ...],
                          rx2_dr: int | None, rx1_dr_offset: int, channel_bands: tuple[str, ...], chan_seed: int,
                          jitter: float = 0.1, start_s: float = 0.0, log: list | None = None
                          ) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Event-level Class A scheduler with RX1/RX2 and several gateways (assumptions above). need: bytes
    (byte_mode) or frames per device. Returns (completion times, received airtime per device, frames, RX1
    frames). Uses rng exactly as _unicast_schedule does, so the uplink times are the same. If log is a list,
    each frame is appended as (uplink time, device, gateway, window, sub-band, DR, start, airtime), start on
    the shifted gateway clock."""
    import heapq
    import random

    from .radio import (EU868_SUBBAND_DUTY, RECEIVE_DELAY1_S, RECEIVE_DELAY2_S, RX2_SUBBAND, eu868_rx1_dr,
                        uplink_time_on_air)
    devices = len(dev_dr)
    if need <= 0:  # nothing to send (see _unicast_schedule)
        return np.full(devices, float(start_s)), np.zeros(devices), 0, 0
    r = random.Random(int(rng.integers(2**63)))
    lo, hi = period_s * (1 - jitter), period_s * (1 + jitter)
    heap = [(start_s + r.uniform(0.0, period_s), i) for i in range(devices)]
    heapq.heapify(heap)
    remaining = [need] * devices
    done, air = np.zeros(devices), np.zeros(devices)
    radios = {d: lorawan_eu868(d) for d in range(6)}
    t_full = {d: radios[d].airtime(EU868_MAX_APP_PAYLOAD[d]) for d in range(6)}
    ref = uplink_time_on_air(int(min(dev_dr))) + RECEIVE_DELAY2_S  # constant time shift of the gateway clock
    opts_by_dr: dict[tuple[int, str], list] = {}

    def options(d_up: int, band_up: str) -> list:
        k = (d_up, band_up)
        if k not in opts_by_dr:
            t_ul, o = uplink_time_on_air(d_up), []
            for w in windows:
                if w == "rx1":
                    dw = eu868_rx1_dr(d_up, rx1_dr_offset)
                    o.append((dw, band_up, EU868_SUBBAND_DUTY[band_up], (t_ul + RECEIVE_DELAY1_S) - ref, True))
                elif w == "rx2":
                    dw = d_up if rx2_dr is None else rx2_dr
                    o.append((dw, RX2_SUBBAND, EU868_SUBBAND_DUTY[RX2_SUBBAND], (t_ul + RECEIVE_DELAY2_S) - ref, False))
                else:
                    raise ValueError(w)
            opts_by_dr[k] = o
        return opts_by_dr[k]

    bands = {RX2_SUBBAND, *channel_bands}
    free = [{b: start_s for b in bands} for _ in range(n_gateways)]
    busy: list[list[tuple[float, float]]] = [[] for _ in range(n_gateways)]
    ch = random.Random(chan_seed)
    nb = len(channel_bands)
    frames = rx1 = 0
    left = devices
    while left:
        u, dev = heapq.heappop(heap)
        d_up = int(dev_dr[dev])
        opts = options(d_up, channel_bands[ch.randrange(nb)])  # uplink channel, uniform per uplink
        sent = False
        for g in heard[dev]:
            q = busy[g]
            if q and q[0][1] < u - 10.0:
                q[:] = [iv for iv in q if iv[1] >= u - 10.0]
            for dw, band, duty, off, is_rx1 in opts:
                s = u + off
                if s < free[g][band]:
                    continue
                t = t_full[dw]
                if any(a < s + t and s < b for a, b in q):
                    continue
                free[g][band] = s + t / duty
                q.append((s, s + t))
                if log is not None:
                    log.append((u, dev, g, "rx1" if is_rx1 else "rx2", band, dw, s, t))
                frames += 1
                rx1 += is_rx1
                if byte_mode:
                    p = EU868_MAX_APP_PAYLOAD[dw]
                    air[dev] += t if remaining[dev] >= p else radios[dw].airtime(remaining[dev])
                    remaining[dev] -= p
                else:
                    air[dev] += t
                    remaining[dev] -= 1
                sent = True
                break
            if sent:
                break
        if sent and remaining[dev] <= 0:
            done[dev] = u
            left -= 1
            continue
        heapq.heappush(heap, (u + r.uniform(lo, hi), dev))
    return done, air, frames, rx1


def lorawan_cell_ext(bundle_bytes: int, devices: int, period_s: float, *, dr: int = 0,
                     dr_mix: dict[int, float] | None = None, gateways: int = 1, adr_geometry: bool = False,
                     windows: tuple[str, ...] = ("rx2",), rx2_dr: int | None = None, rx1_dr_offset: int = 0,
                     channel_bands: tuple[str, ...] | None = None, mode: str = "unicast", setup_frames: int = 3,
                     groups: str = "lowest", seed: int = 0, voltage: float = 3.3) -> ExtCellResult:
    """LoRaWAN cell with a DR mix, RX1 and several gateways (simulation; assumptions in the B2 comment).

    Device DRs: dr_mix (exact mix, gateways must be 1) or, with adr_geometry, ADR on the disc geometry; else
    every device at dr. With gateways > 1 the disc geometry decides which gateways hear a device (all devices
    at dr unless adr_geometry). The defaults are the B model (lorawan_cell)."""
    from .radio import EU868_DEFAULT_CHANNEL_BANDS, SX1262_RX_A
    bands = channel_bands or EU868_DEFAULT_CHANNEL_BANDS
    if dr_mix is not None:
        if gateways != 1 or adr_geometry:
            raise ValueError("dr_mix is for one gateway; use adr_geometry with several")
        dev_dr, heard = assign_mix(devices, dr_mix, seed + 4241), [(0,)] * devices
    elif adr_geometry or gateways > 1:
        dev_dr, heard = disc_geometry(devices, gateways, seed + 6563,
                                      sf=None if adr_geometry else {v: k for k, v in SF_TO_DR.items()}[dr])
    else:
        dev_dr, heard = np.full(devices, dr), [(0,)] * devices
    n_heard = np.array([len(h) for h in heard])
    rng = np.random.default_rng(seed)
    kw = dict(windows=tuple(windows), rx2_dr=rx2_dr, rx1_dr_offset=rx1_dr_offset, channel_bands=tuple(bands),
              chan_seed=seed + 7577)
    p = SX1262_RX_A * voltage
    if mode == "unicast":
        done, air, frames, rx1 = _unicast_schedule_ext(bundle_bytes, True, dev_dr, heard, gateways, period_s, rng, **kw)
        return ExtCellResult(done, air * p, dev_dr, n_heard, frames, rx1)
    if mode != "multicast":
        raise ValueError(mode)
    done_setup, air, frames, rx1 = _unicast_schedule_ext(setup_frames, False, dev_dr, heard, gateways, period_s, rng,
                                                         **kw)
    setup = float(done_setup.max())
    present = sorted({int(x) for x in dev_dr}, reverse=True)  # fastest first
    if groups == "lowest":
        sessions = [(min(present), present)]
    elif groups == "per_dr":
        sessions = [(d, [d]) for d in present]
    else:
        raise ValueError(groups)
    done, listen = np.zeros(devices), np.zeros(devices)
    t = setup
    for d, members in sessions:
        tf = lorawan_eu868(d).airtime(EU868_MAX_APP_PAYLOAD[d])
        n = math.ceil(bundle_bytes / EU868_MAX_APP_PAYLOAD[d])
        t += n * (tf / 0.10)
        m = np.isin(dev_dr, members)
        done[m], listen[m] = t, n * tf / 0.10
    return ExtCellResult(done, (air + listen) * p, dev_dr, n_heard, frames, rx1, setup, t - setup)


# =============================================================================
# C. Deadline-critical commitment bundle
# =============================================================================
# Log entry (all integers big-endian), 119 bytes with an Ed25519 signature:
#   version          1 B   0x01
#   e0               8 B   epoch of the PQ-cosigned checkpoint C* the device will adopt
#   policy          10 B   k (1) | n (1) | witness scheme id (2) |
#                          operator LMS typecode (2) | LM-OTS typecode (2) | vendor scheme id (2)
#   commitment      32 B   SHA-256(COMMIT_TAG || policy || n witness pks || operator pk ||
#                          vendor pk), each key length-prefixed (u16)
#   key id           4 B   of the current (classical) vendor/update key, as in checkpoints
#   signature       64 B   Ed25519 over everything above
# Delivered with its leaf index (8 B) and an inclusion proof against a checkpoint the device
# already trusts (32 B per level; 640 B in a 2^20-entry log): 767 B. The checkpoint itself comes
# with the routine refresh. C* is not committed: its size and root are authenticated by the k
# PQ cosignatures under the committed witness keys. The keys, C* and its cosignatures follow later.
COMMIT_TAG = b"lbi-pq-anchor-commitment/v1\n"
COMMIT_VERSION = 1
SCHEME_IDS = {"ed25519": 1, "ml-dsa-44": 2, "ml-dsa-65": 3, "ml-dsa-87": 4, "falcon-512": 5,
              "slh-dsa-sha2-128s": 6, "lms-m24_h10-w8": 7, "hybrid-ed25519-ml-dsa-44": 8}


def anchor_policy(k: int, n: int, witness_scheme: str, operator_lms: int, operator_lmots: int,
                  vendor_scheme: str) -> bytes:
    return struct.pack(">BBHHHH", k, n, SCHEME_IDS[witness_scheme], operator_lms, operator_lmots,
                       SCHEME_IDS[vendor_scheme])


def anchor_commitment(policy: bytes, witness_pks: list[bytes], operator_pk: bytes, vendor_pk: bytes) -> bytes:
    h = hashlib.sha256(COMMIT_TAG + policy)
    for pk in [*witness_pks, operator_pk, vendor_pk]:
        h.update(struct.pack(">H", len(pk)) + pk)
    return h.digest()


def commitment_body(e0: int, policy: bytes, commitment: bytes) -> bytes:
    return struct.pack(">BQ", COMMIT_VERSION, e0) + policy + commitment


def commitment_bundle(e0: int, policy: bytes, commitment: bytes, key_id: bytes,
                      sign: Callable[[bytes], bytes]) -> bytes:
    """The logged commitment entry: body || key id || classical signature over the body."""
    body = commitment_body(e0, policy, commitment)
    return body + key_id + sign(body)


def commitment_delivery(entry: bytes, index: int, proof: list[bytes]) -> bytes:
    """What the device receives: the logged entry, its leaf index and its inclusion proof."""
    return entry + struct.pack(">Q", index) + b"".join(proof)
