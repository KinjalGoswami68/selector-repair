"""Network setup for HTTPS from Python on this laptop (needed for M5, the Wayback collector).

Avast re-signs HTTPS traffic with its own root certificate. Windows trusts it, but Python's
bundled certificate list (certifi) does not, so `requests` failed with CERTIFICATE_VERIFY_FAILED.
truststore (approved by the owner, 4 Dec 2026) makes Python's ssl module check certificates against
the Windows certificate store instead. Verification stays ON; it is never disabled.
"""

from __future__ import annotations

_done = False


def use_system_certificates() -> None:
    """Call once at the start of any script that makes HTTPS requests. Safe to call twice."""
    global _done
    if not _done:
        import truststore
        truststore.inject_into_ssl()
        _done = True
