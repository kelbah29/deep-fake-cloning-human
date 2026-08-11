import pytest

from generator.consent import ConsentError, require_consent


def test_raises_when_not_attested():
    with pytest.raises(ConsentError, match="synthetic test subject"):
        require_consent(False, "synthetic test subject")


def test_passes_silently_when_attested():
    require_consent(True, "synthetic test subject")
