"""Witness signatures over the ZK-roots statement that a smart contract can check (secp256k1, EIP-712).

The off-chain path stays as it is: a witness signs ``ZkRoots.message()`` with its stateless (ML-DSA)
``zk_key`` and a verifier calls log.verifier.accept_zk_roots. Verifying ML-DSA in the EVM is
impractical, so for an on-chain verifier (eth/src/WitnessedComplianceAttestor.sol) each witness also
holds a secp256k1 key and signs the same statement fields as EIP-712 typed data:

    domain  EIP712Domain(string name, string version) = ("lbi-zkroots", "1")
    ZkRoots(Checkpoint checkpoint, Trees trees, Enrolment enrolment, Policy policy)
    Checkpoint(string origin, uint64 size, bytes32 root, uint64 epoch)
    Trees(uint8 logDepth, uint64 manifests, uint256 manifestRoot, uint64 revoked, uint256 revocationRoot)
    Enrolment(string fleet, uint64 epoch, uint8 depth, uint64 devices, bool binding, uint256 deviceRoot)
    Policy(string authority, uint64 epoch, uint8 depth, uint64 classes, uint256 root)

These are all the fields of the statement (the per-class policy variant), so the two signatures cover
the same content. A witness makes the secp256k1 signature only after the W10 checks pass
(``eth_cosign_zk_roots`` calls Witness.cosign_zk_roots first). The extension is classical anyway
(Groth16 over BN254), so a classical signature on its roots adds no new quantum weakness to the
on-chain path; the ML-DSA signatures remain the post-quantum record of what the witnesses signed.

The EIP-712 domain has no chainId or verifyingContract: the statement is a public fact about the log,
not an authorisation, so a signature may be reused on any deployment.

Signatures are 65 bytes r || s || v with v in {27, 28} and low s (the contract rejects high s).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from eth_abi import encode
from eth_keys import keys
from eth_utils import keccak

from ..log.zkroots import ZkCosignature, ZkRoots

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
DOMAIN = {"name": "lbi-zkroots", "version": "1"}
TYPES = {
    "Checkpoint": [("origin", "string"), ("size", "uint64"), ("root", "bytes32"), ("epoch", "uint64")],
    "Trees": [("logDepth", "uint8"), ("manifests", "uint64"), ("manifestRoot", "uint256"), ("revoked", "uint64"),
              ("revocationRoot", "uint256")],
    "Enrolment": [("fleet", "string"), ("epoch", "uint64"), ("depth", "uint8"), ("devices", "uint64"),
                  ("binding", "bool"), ("deviceRoot", "uint256")],
    "Policy": [("authority", "string"), ("epoch", "uint64"), ("depth", "uint8"), ("classes", "uint64"),
               ("root", "uint256")],
    "ZkRoots": [("checkpoint", "Checkpoint"), ("trees", "Trees"), ("enrolment", "Enrolment"), ("policy", "Policy")],
}


def _type_string(name: str) -> str:
    return f"{name}(" + ",".join(f"{t} {n}" for n, t in TYPES[name]) + ")"


def _encode_type(name: str) -> str:
    refs = sorted({t for _, t in TYPES[name] if t in TYPES})
    return _type_string(name) + "".join(_type_string(r) for r in refs)


def _hash_struct(name: str, values: dict) -> bytes:
    types, vals = ["bytes32"], [keccak(text=_encode_type(name))]
    for field, t in TYPES[name]:
        v = values[field]
        if t in TYPES:
            types.append("bytes32")
            vals.append(_hash_struct(t, v))
        elif t == "string":
            types.append("bytes32")
            vals.append(keccak(text=v))
        else:
            types.append(t)
            vals.append(v)
    return keccak(encode(types, vals))


def domain_separator() -> bytes:
    return keccak(encode(["bytes32", "bytes32", "bytes32"],
                         [keccak(text="EIP712Domain(string name,string version)"), keccak(text=DOMAIN["name"]),
                          keccak(text=DOMAIN["version"])]))


def message(stmt: ZkRoots) -> dict:
    """The statement as EIP-712 message values (needs an enrolment and a policy in force)."""
    e, p = stmt.enrolment, stmt.policy
    if e is None or p is None:
        raise ValueError("the on-chain statement needs an enrolment and a per-class policy in force")
    if len(stmt.root) != 32:
        raise ValueError("checkpoint root must be 32 bytes")
    return {
        "checkpoint": {"origin": stmt.origin, "size": stmt.size, "root": stmt.root, "epoch": stmt.epoch},
        "trees": {"logDepth": stmt.log_depth, "manifests": stmt.manifests, "manifestRoot": stmt.manifest_root,
                  "revoked": stmt.revoked, "revocationRoot": stmt.revocation_root},
        "enrolment": {"fleet": e.fleet, "epoch": e.epoch, "depth": e.depth, "devices": e.devices,
                      "binding": e.binding, "deviceRoot": e.device_root},
        "policy": {"authority": p.authority, "epoch": p.epoch, "depth": p.depth, "classes": p.classes,
                   "root": p.root},
    }


def typed_data(stmt: ZkRoots) -> dict:
    """Full EIP-712 typed data (eth_account.messages.encode_typed_data(full_message=...))."""
    t = {n: [{"name": a, "type": b} for a, b in f] for n, f in TYPES.items()}
    t["EIP712Domain"] = [{"name": "name", "type": "string"}, {"name": "version", "type": "string"}]
    return {"types": t, "primaryType": "ZkRoots", "domain": dict(DOMAIN), "message": message(stmt)}


def zk_roots_digest(stmt: ZkRoots) -> bytes:
    return keccak(b"\x19\x01" + domain_separator() + _hash_struct("ZkRoots", message(stmt)))


def contract_args(stmt: ZkRoots) -> tuple:
    """The ZkRoots struct as the nested tuple that web3 passes to submitRoots / digest."""
    m = message(stmt)
    return tuple(tuple(m[s][f] for f, _ in TYPES[name]) for s, name in
                 [("checkpoint", "Checkpoint"), ("trees", "Trees"), ("enrolment", "Enrolment"), ("policy", "Policy")])


# --- witness keys and signatures ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EthKey:
    sk: bytes  # 32-byte secp256k1 private key

    @classmethod
    def from_seed(cls, seed: bytes) -> "EthKey":
        x = int.from_bytes(hashlib.sha256(b"lbi-zk-eth-key/v1\n" + seed).digest(), "big") % (SECP256K1_N - 1) + 1
        return cls(x.to_bytes(32, "big"))

    @property
    def address(self) -> str:
        return keys.PrivateKey(self.sk).public_key.to_checksum_address()


@dataclass(frozen=True)
class EthCosignature:
    witness: str
    address: str
    sig: bytes  # 65 bytes r || s || v


def eth_sign(key: EthKey, digest: bytes) -> bytes:
    sig = keys.PrivateKey(key.sk).sign_msg_hash(digest)
    r, s, v = sig.r, sig.s, sig.v
    if s > SECP256K1_N // 2:  # low-s form, as the contract requires
        s, v = SECP256K1_N - s, v ^ 1
    return r.to_bytes(32, "big") + s.to_bytes(32, "big") + bytes([v + 27])


def eth_recover(digest: bytes, sig: bytes) -> str | None:
    if len(sig) != 65 or sig[64] not in (27, 28):
        return None
    s = int.from_bytes(sig[32:64], "big")
    if s > SECP256K1_N // 2:
        return None
    try:
        pub = keys.Signature(vrs=(sig[64] - 27, int.from_bytes(sig[:32], "big"), s)).recover_public_key_from_msg_hash(digest)
    except Exception:  # invalid signature values
        return None
    return pub.to_checksum_address()


def eth_cosign_zk_roots(witness, key: EthKey, stmt: ZkRoots,
                        entries: list[bytes]) -> tuple[ZkCosignature | None, EthCosignature | None, str]:
    """W10 for both verifiers: the witness's ML-DSA cosignature (Witness.cosign_zk_roots, which checks
    the checkpoint and recomputes the roots) and, only if that succeeds, its secp256k1 EIP-712 signature."""
    cs, why = witness.cosign_zk_roots(stmt, entries)
    if cs is None:
        return None, None, why
    return cs, EthCosignature(witness.name, key.address, eth_sign(key, zk_roots_digest(stmt))), why


def accept_zk_roots_eth(stmt: ZkRoots, sigs: list[bytes], registered: set[str], k: int) -> tuple[bool, str]:
    """What the contract's submitRoots checks, in Python: >= k signatures, all from distinct registered
    addresses (any bad, unregistered or repeated signer rejects the submission)."""
    if len(sigs) < k:
        return False, "fewer than k signatures"
    d, seen = zk_roots_digest(stmt), set()
    for s in sigs:
        a = eth_recover(d, s)
        if a is None or a not in registered:
            return False, "unregistered signer"
        if a in seen:
            return False, "duplicate signer"
        seen.add(a)
    return True, "accepted"
