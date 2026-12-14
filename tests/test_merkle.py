import hashlib

from hypothesis import given, settings, strategies as st

from lbi.crypto.hashing import EMPTY_ROOT, leaf_hash, node_hash
from lbi.merkle.tree import MerkleTree, verify_consistency, verify_inclusion
from lbi.merkle import sparse as S


def naive_mth(items: list[bytes]) -> bytes:
    """RFC 9162 MTH, written directly from the definition."""
    n = len(items)
    if n == 0:
        return EMPTY_ROOT
    if n == 1:
        return leaf_hash(items[0])
    k = 1
    while k * 2 < n:
        k *= 2
    return node_hash(naive_mth(items[:k]), naive_mth(items[k:]))


# Leaves used by the Certificate Transparency reference test suites
CT_LEAVES = [bytes.fromhex(h) for h in
             ["", "00", "10", "2021", "3031", "40414243", "5051525354555657",
              "606162636465666768696a6b6c6d6e6f"]]


def test_matches_naive_definition_and_known_answers():
    t = MerkleTree()
    assert t.root() == EMPTY_ROOT == hashlib.sha256(b"").digest()
    for i, leaf in enumerate(CT_LEAVES):
        t.append(leaf)
        assert t.root() == naive_mth(CT_LEAVES[: i + 1])
    # widely used CT test value for the 8-leaf tree (cross-checked against naive_mth)
    assert t.root(1).hex() == "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d"
    assert t.root(8).hex() == "5dc9da79a70659a9ad559cb701ded9a2ab9d823aad2f4960cfe370eff4604328"


def build(n):
    items = [i.to_bytes(4, "big") for i in range(n)]
    t = MerkleTree()
    for x in items:
        t.append(x)
    return t, items


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 300), st.data())
def test_inclusion_all_sizes(n, data):
    t, items = build(n)
    size = data.draw(st.integers(1, n))
    i = data.draw(st.integers(0, size - 1))
    root = t.root(size)
    assert root == naive_mth(items[:size])
    proof = t.inclusion_proof(i, size)
    assert verify_inclusion(items[i], i, size, proof, root)
    assert not verify_inclusion(items[i] + b"x", i, size, proof, root)
    if size > 1:
        assert not verify_inclusion(items[i], (i + 1) % size, size, proof, root)
    if proof:
        bad = list(proof)
        bad[0] = bytes([bad[0][0] ^ 1]) + bad[0][1:]
        assert not verify_inclusion(items[i], i, size, bad, root)
        assert not verify_inclusion(items[i], i, size, proof[:-1], root)


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 300), st.data())
def test_consistency_all_sizes(n, data):
    t, items = build(n)
    old = data.draw(st.integers(0, n))
    proof = t.consistency_proof(old, n)
    assert verify_consistency(old, n, t.root(old), t.root(n), proof)
    if 0 < old < n:
        # a different old history must not be provably consistent
        fake_old = naive_mth(items[: old - 1] + [b"forged"])
        assert not verify_consistency(old, n, fake_old, t.root(n), proof)
        assert not verify_consistency(old, n, t.root(old), t.root(n), proof[:-1])


def test_every_size_up_to_300_exhaustively():
    """Every tree size 1..300: the root matches the RFC 9162 definition, every inclusion proof verifies,
    and every consistency proof from every smaller size verifies (the property tests above add mutations)."""
    t, items = build(300)
    for size in range(1, 301):
        root = t.root(size)
        assert root == naive_mth(items[:size])
        for i in range(size):
            assert verify_inclusion(items[i], i, size, t.inclusion_proof(i, size), root)
        for old in range(0, size + 1):
            assert verify_consistency(old, size, t.root(old), root, t.consistency_proof(old, size))


def test_consistency_proof_sizes_are_logarithmic():
    t, _ = build(1 << 12)
    assert len(t.consistency_proof(1000, 4096)) <= 2 * 12
    assert len(t.inclusion_proof(1234)) == 12


# --- sparse Merkle tree --------------------------------------------------------
def test_sparse_membership_and_non_membership():
    smt = S.SparseMerkleTree(depth=64)
    keys = [S.key_of(b"fw-%d" % i, 64) for i in range(50)]
    for k in keys[:25]:
        smt.set(k, b"revoked")
    root = smt.root
    for k in keys[:25]:
        p = smt.prove(k)
        assert S.verify_membership(k, b"revoked", p, root, 64)
        assert not S.verify_non_membership(k, p, root, 64)
    for k in keys[25:]:
        p = smt.prove(k)
        assert S.verify_non_membership(k, p, root, 64)
        assert not S.verify_membership(k, b"revoked", p, root, 64)


def test_sparse_delete_restores_root_and_proofs_compress():
    smt = S.SparseMerkleTree(depth=256)
    empty = smt.root
    k = S.key_of(b"x")
    smt.set(k, b"v")
    assert smt.root != empty
    p = smt.prove(S.key_of(b"y"))
    assert len(p.siblings) == 1 and p.wire_size() == 32 + 32
    smt.set(k, None)
    assert smt.root == empty and smt.nodes == {}


def test_sparse_tampered_proof_rejected():
    smt = S.SparseMerkleTree(depth=64)
    for i in range(20):
        smt.set(S.key_of(b"%d" % i, 64), b"r")
    k = S.key_of(b"absent", 64)
    p = smt.prove(k)
    bad = S.SparseProof(p.bitmap, (bytes(32),) + p.siblings[1:])
    assert not S.verify_non_membership(k, bad, smt.root, 64)
    assert not S.verify_non_membership(k, S.SparseProof(p.bitmap, p.siblings + (bytes(32),)), smt.root, 64)


def test_consistency_proof_length_bound():
    """Worst case used in experiments/complexity.py: ceil(log2 n)+1 hashes."""
    import math
    from lbi.merkle.tree import MerkleTree
    t = MerkleTree()
    for i in range(1024):
        t.append(b"%d" % i)
    for n in range(2, 1025):
        for m in range(1, n):
            assert len(t.consistency_proof(m, n)) <= math.ceil(math.log2(n)) + 1


def test_sparse_skipping_verifier_and_insertion_chain():
    from lbi.crypto.hashing import metered
    smt = S.SparseMerkleTree(256)
    keys = [S.key_of(b"r%d" % i) for i in range(1000)]
    for k in keys:
        smt.set(k, b"revoked")
    target = S.key_of(b"not revoked")
    p = smt.prove(target)
    with metered() as m:
        assert S.verify_non_membership(target, p, smt.root)
    # ~log2(1000) node hashes of 2 blocks each, far below 256 levels
    assert m.blocks <= 2 * 2 * 12, m.blocks
    assert not S.verify_non_membership(keys[3], smt.prove(keys[3]), smt.root)
    # add-only insertion chain
    t = S.SparseMerkleTree(64)
    old = t.root
    ops = []
    for i in range(5):
        k = S.key_of(b"x%d" % i, 64)
        ops.append((k, t.prove(k)))
        t.set(k, S.REVOKED)
    assert S.verify_insertions(old, t.root, ops, 64)
    assert not S.verify_insertions(old, t.root, ops[:-1], 64)
    assert not S.verify_insertions(t.root, old, [], 64)
