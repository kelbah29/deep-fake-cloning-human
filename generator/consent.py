"""Consent gate shared by every generation module in this package.

Every clone/generate call in `generator/` must pass through `require_consent`
before touching a model. There is no bypass flag — the caller must set
`consent_attested=True` explicitly at the call site, meaning whoever operates
this tool is asserting they have the legal right/consent to use the reference
voice or likeness they are supplying. See ../README.md for the policy this
enforces.
"""


class ConsentError(RuntimeError):
    """Raised when a generation request lacks an explicit consent attestation."""


def require_consent(consent_attested: bool, subject_description: str) -> None:
    if not consent_attested:
        raise ConsentError(
            f"Refusing to clone '{subject_description}': set consent_attested=True "
            "to confirm you have the legal right/consent to use this reference "
            "voice or likeness. This tool is for authorized red-team demos and "
            "security research only — see generator/README.md."
        )
