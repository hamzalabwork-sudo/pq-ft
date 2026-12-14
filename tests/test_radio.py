import pytest

from lbi.iot.radio import NRF52840, ble_1m, lora_time_on_air, lorawan_eu868


def test_lora_time_on_air_hand_computed():
    # SF7/125 kHz/CR4-5, 8 preamble, explicit header, CRC on, 51 B:
    # Tsym 1.024 ms; preamble 12.25 sym; payload 8 + ceil(424/28)*5 = 88 sym -> 102.656 ms
    assert lora_time_on_air(51, 7) == pytest.approx(0.102656, rel=1e-9)
    # SF12 needs low-data-rate optimisation: 8 + ceil(404/40)*5 = 63 sym; Tsym 32.768 ms
    assert lora_time_on_air(51, 12) == pytest.approx((12.25 + 63) * 0.032768, rel=1e-9)


def test_frames_and_energy_scale():
    r = lorawan_eu868(0)
    one = r.receive(51)
    two = r.receive(52)
    assert one["frames"] == 1 and two["frames"] == 2
    assert two["airtime_s"] > one["airtime_s"]
    assert one["min_delivery_s"] == pytest.approx(one["airtime_s"] / 0.01)
    b = ble_1m().receive(2420)
    assert b["frames"] == 10 and b["airtime_s"] == pytest.approx(8 * 2420 / 702.8e3)


def test_cpu_model():
    out = NRF52840.run(64e6)
    assert out["cpu_s"] == pytest.approx(1.0)
    assert out["cpu_energy_mj"] == pytest.approx(3.3e-3 * 3.0 * 1e3)


def test_lorawan_energy_with_fragment_header():
    from lbi.iot.radio import TS004_FRAG_HEADER, frag_frames, lorawan_device_energy
    assert frag_frames(480, 51, TS004_FRAG_HEADER) == (10, 10, 0)
    a = lorawan_device_energy(19_236, 0)
    b = lorawan_device_energy(19_236, 0, frag_header=0)
    assert a == b
    c = lorawan_device_energy(19_236, 0, frag_header=TS004_FRAG_HEADER)
    assert c["frames"] == -(-19_236 // 48) and c["class_a_piggyback_j"] > a["class_a_piggyback_j"]


def test_classb_beacon_and_ping_slot_timing():
    from lbi.iot.radio import (PING_SLOT_S, PING_SLOTS, beacon_time_on_air, ping_nb, ping_period_slots,
                               ping_window_s)
    # 17 B, SF9, implicit header, no CRC: 8 + ceil((136 - 36 + 28 - 20)/36)*5 = 23 payload symbols,
    # preamble 10 + 4.25 symbols of 4.096 ms -> 152.576 ms
    assert beacon_time_on_air() == pytest.approx((10 + 4.25 + 23) * 4.096e-3, rel=1e-9)
    for k in range(8):
        assert ping_nb(k) * ping_period_slots(k) == PING_SLOTS  # the 4,096 slots of the beacon window
        assert ping_period_slots(k) * PING_SLOT_S == pytest.approx(0.96 * 2**k)
    assert ping_nb(0) == 128 and ping_nb(7) == 1
    with pytest.raises(ValueError):
        ping_nb(8)
    assert ping_window_s(12) == pytest.approx(6 * 32.768e-3)
    # LoRaMac-node window with a 10-ms clock error: max((2*6 - 8)*Tsym + 2*err, 6*Tsym)
    assert ping_window_s(9, rx_error_s=0.010) == pytest.approx(4 * 4.096e-3 + 0.020)
    assert ping_window_s(12, rx_error_s=0.010) == pytest.approx(6 * 32.768e-3)


def test_classb_energy_components():
    from lbi.iot.radio import (SX1262_RX_A, beacon_time_on_air, lorawan_classb_energy, lorawan_device_energy,
                               ping_window_s)
    p = SX1262_RX_A * 3.3
    e = lorawan_classb_energy(0, frames_sent=100, slots_opened=250, beacons=40, setup_frames=3, beacon_search_s=0.0)
    t = lorawan_eu868(0).airtime(51)
    assert e["e_frames_j"] == pytest.approx(100 * t * p)
    assert e["e_idle_slots_j"] == pytest.approx(150 * ping_window_s(12) * p)
    assert e["e_beacons_j"] == pytest.approx(40 * beacon_time_on_air() * p)
    assert e["class_b_j"] == pytest.approx(e["e_frames_j"] + e["e_idle_slots_j"] + e["e_beacons_j"] + e["e_setup_j"])
    # receiving the frames costs what piggybacked Class A reception costs (full frames)
    assert e["e_frames_j"] == pytest.approx(lorawan_device_energy(51 * 100, 0)["class_a_piggyback_j"])
