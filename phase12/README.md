# Phase 12 — Tamper-evident security audit reports

The Security lab, Backdoor lab and Model integrity lab export signed JSON reports. A fresh P-256 ECDSA signing key is generated locally in the browser on first export; the private key is non-extractable and is not stored across page reloads. The public key fingerprint is SHA-256 over its SPKI encoding. The signature covers the schema, algorithm, report type, local timestamp, key, fingerprint and entire JSON payload, serialized with recursively sorted object keys. The format is versioned and no third-party signing service is used.

## Verify

1. Run a lab and download its report. Save the displayed signer fingerprint independently, via a trusted channel.
2. Open **Verify a signed report** in the Security lab, choose the report, and enter the trusted fingerprint.
3. A valid signature plus matching fingerprint verifies the signed content against that reference key. An altered report fails verification. A replacement report with a different key may be mathematically valid but fails the trusted-key comparison.

The optional fingerprint is essential for detecting complete report/key replacement. Without it, the verifier can only establish consistency with the included public key. JSON whitespace and object-key ordering do not change the signed meaning. Classic experiment CSV and classic audit JSON remain unsigned.

## Test

Run `node --test tests/signed-audit.test.cjs`. Tests cover valid reports from each lab, formatting and key ordering, changed metrics and record IDs, changed metadata and signature, invalid input, and replacement-key detection. Run `node --test tests/*.test.cjs` for the rest of the lab.

## Limitations

This is report integrity, not a certificate of erasure, trustworthy computation, identity, authorization, or a trusted timestamp. The key is ephemeral and self-generated; a compromised browser or signer can issue misleading reports. A production system needs independently provisioned signing keys, trusted key distribution and revocation, protected signing code, and externally anchored logs to establish ordering, freshness and completeness. Individual reports are not a hash-chained history and can be replayed or omitted. Signatures don't encrypt report data. No personal datasets should be used.
