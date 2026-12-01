"""Reference version of the device's hashing rule, for checking the firmware on the bench.

Rule: first 16 hex characters of SHA-256(salt bytes + UID bytes). Run with a test salt only, never the real one:
    python 08_device/tools/hash_check.py --salt 000102030405060708090a0b0c0d0e0f --uid 04A1B2C3
Tap a test tag with the same UID on a device configured with the same test salt. Both lines must match.
"""
import argparse
import hashlib


def tag_hash(salt_hex: str, uid_hex: str) -> str:
    return hashlib.sha256(bytes.fromhex(salt_hex) + bytes.fromhex(uid_hex)).hexdigest()[:16]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", required=True)
    ap.add_argument("--uid", required=True)
    a = ap.parse_args()
    print(tag_hash(a.salt, a.uid))
