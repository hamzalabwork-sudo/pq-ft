"""Patch-compliance circuit: an honest proof verifies and every negative case is rejected (small trees)."""
import json
import os
from pathlib import Path

import pytest

from experiments import zk_compliance as zc

pytestmark = pytest.mark.snark


def _tools_available() -> bool:
    return (Path(zc.CIRCOM).exists() and (zc.ZK / "node_modules" / "snarkjs").exists() and zc.PTAU.exists())


@pytest.mark.skipif(not _tools_available(), reason="needs circom, zk/node_modules and the ptau file")
def test_compliance_circuit_small(tmp_path, monkeypatch):
    monkeypatch.setattr(zc, "BUILD", tmp_path)
    name = "compliance_test"
    zc.compile_main(name, 'include "%s";\ncomponent main {public [logRoot, devRoot, revRoot, vMin, epoch]} = '
                          'Compliance(12, 12, 16, 32);' % (zc.ZK / "circuits" / "compliance.circom").as_posix())
    zc.setup(name)
    out = tmp_path / "bench.json"
    zc.sh("node", "scripts/bench.mjs", str(tmp_path), name, "12", "12", "16", "1", str(out))
    b = json.loads(out.read_text())
    assert b["publicSignals"] == 6
    assert len(b["negatives"]) == 6
    assert all(t["rejected"] for t in b["negatives"]), b["negatives"]
