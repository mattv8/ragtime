"""Generate portable OpenSSH key pairs."""

import base64
import hashlib
from typing import cast

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def compute_openssh_sha256_fingerprint(public_key: str) -> str:
    blob = base64.b64decode(public_key.split()[1], validate=True)
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")


def generate_ed25519_keypair(comment: str, passphrase: str | None = None) -> tuple[str, str]:
    clean_comment = " ".join(comment.split())[:256] or "ragtime"
    key = Ed25519PrivateKey.generate()
    encryption = serialization.BestAvailableEncryption(passphrase.encode("utf-8")) if passphrase else serialization.NoEncryption()
    private = key.private_bytes(
        cast(serialization.Encoding, serialization.Encoding.PEM), cast(serialization.PrivateFormat, serialization.PrivateFormat.OpenSSH), encryption
    ).decode("ascii")
    public = (
        key.public_key()
        .public_bytes(cast(serialization.Encoding, serialization.Encoding.OpenSSH), cast(serialization.PublicFormat, serialization.PublicFormat.OpenSSH))
        .decode("ascii")
    )
    return private, f"{public} {clean_comment}\n"
