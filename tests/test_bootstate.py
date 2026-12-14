"""Power loss during commitment-first migration and trial boots (software model of flash; lbi.app.bootstate).

Every transition is persisted with a write that is torn at every byte offset; after the simulated
reboot the device must hold either the old or the new record, never a mixture, and the safety rules
must still hold: a frozen device stays frozen, a kept classical view still needs PQ confirmation,
and an unconfirmed trial image runs at most once before the bootloader reverts.
"""

import hashlib

import pytest

from lbi.app.bootstate import (RECORD_BYTES, BootRecord, Flash, PowerLoss, RecordStore, Refused, accept_commitment,
                               adopt, anchor, boot, confirm, frozen, stage_trial)

H = lambda s: hashlib.sha256(s.encode()).digest()  # noqa: E731
DIGEST = H("anchors")


def scenario() -> list[tuple[str, callable]]:
    """The transitions of one device, from factory state to an anchored device running a PQ-era image."""
    return [
        ("adopt classical checkpoint", lambda r: adopt(r, 100, 10, H("c10"), 1_000)),
        ("stage trial image v2", lambda r: stage_trial(r, 2, H("v2"))),
        ("trial boot v2", lambda r: boot(r)[0]),
        ("confirm v2", confirm),
        ("adopt classical checkpoint", lambda r: adopt(r, 120, 12, H("c12"), 2_000)),
        ("accept commitment (freeze)", lambda r: accept_commitment(r, 11, DIGEST)),
        ("anchors, kept newer classical view", lambda r: anchor(r, DIGEST, 11, (110, H("cstar")), keep=True)),
        ("adopt PQ-cosigned checkpoint", lambda r: adopt(r, 130, 13, H("c13"), 3_000)),
        ("stage trial image v3", lambda r: stage_trial(r, 3, H("v3"))),
        ("trial boot v3", lambda r: boot(r)[0]),
        ("confirm v3", confirm),
    ]


def _store_with(rec: BootRecord, history: list[BootRecord]) -> RecordStore:
    st = RecordStore(Flash())
    for h in history:
        st.commit(h)
    assert st.load() == rec
    return st


def test_every_torn_write_leaves_the_old_or_the_new_record():
    st, pre = RecordStore(Flash()), BootRecord()
    history: list[BootRecord] = []
    cases = 0
    for name, step in scenario():
        post = step(pre)
        for k in range(RECORD_BYTES + 1):
            s = _store_with(pre, history)
            s.flash.fail_after = k
            try:
                s.commit(post)
                assert k == RECORD_BYTES
            except PowerLoss:
                assert k < RECORD_BYTES
            got = s.load()  # reboot
            want = pre if k < RECORD_BYTES else post
            assert {f: getattr(got, f) for f in got.__dataclass_fields__ if f != "seq"} == \
                   {f: getattr(want, f) for f in want.__dataclass_fields__ if f != "seq"}, (name, k)
            if frozen(pre):  # a device frozen on a commitment never thaws through a power loss
                assert got.phase in ("committed", "anchored")
            if pre.pq_confirm_after >= 0 and got.cp_epoch <= pre.pq_confirm_after:
                with pytest.raises(Refused):  # a kept classical view still needs PQ confirmation
                    stage_trial(got, 9, H("x"))
            cases += 1
        pre = st.commit(post)
        history.append(pre)
    assert pre.phase == "anchored" and pre.confirmed_version == 3 and pre.cp_epoch == 13
    assert cases == len(scenario()) * (RECORD_BYTES + 1)


def test_frozen_device_refuses_adoption_and_installation_after_reboot():
    st = RecordStore(Flash())
    r = st.commit(accept_commitment(adopt(BootRecord(), 50, 5, H("c5"), 10), 6, DIGEST))
    st2 = RecordStore(st.flash)  # reboot
    r2 = st2.load()
    assert r2 == r and frozen(r2)
    with pytest.raises(Refused):
        adopt(r2, 60, 6, H("c6"), 20)
    with pytest.raises(Refused):
        stage_trial(r2, 2, H("v2"))
    with pytest.raises(Refused):  # anchors that do not hash to the commitment
        anchor(r2, H("other anchors"), 6, (55, H("cstar")), keep=False)
    with pytest.raises(Refused):  # a second commitment
        accept_commitment(r2, 7, H("second"))


def test_unconfirmed_trial_image_reverts_after_power_loss():
    st = RecordStore(Flash())
    r = st.commit(stage_trial(BootRecord(confirmed_version=1, confirmed_digest=H("v1")), 2, H("v2")))
    nxt, img = boot(r)
    assert img == 2
    r = st.commit(nxt)  # the trial boot is recorded before the trial image starts
    # power lost before the new image confirms: the next boot runs the confirmed image
    nxt, img = boot(RecordStore(st.flash).load())
    assert img == 1 and nxt.trial_version == 0
    st.commit(nxt)
    assert RecordStore(st.flash).load().confirmed_version == 1
    # power lost while recording the trial boot itself: the trial is still pending, and runs once
    st = RecordStore(Flash())
    r = st.commit(stage_trial(BootRecord(confirmed_version=1, confirmed_digest=H("v1")), 2, H("v2")))
    st.flash.fail_after = RECORD_BYTES // 2
    with pytest.raises(PowerLoss):
        st.commit(boot(r)[0])
    assert RecordStore(st.flash).load() == r


def test_anchoring_on_an_older_view_replaces_the_checkpoint_with_cstar():
    r = accept_commitment(adopt(BootRecord(), 90, 9, H("c9"), 10), 11, DIGEST)
    a = anchor(r, DIGEST, 11, (110, H("cstar")), keep=False)
    assert (a.cp_size, a.cp_epoch, a.cp_root, a.pq_confirm_after) == (110, 11, H("cstar"), -1)
    assert stage_trial(a, 2, H("v2")).trial_version == 2
