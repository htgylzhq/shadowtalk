import pytest


@pytest.fixture(autouse=True)
def energy_vad(monkeypatch):
    """Use the energy VAD even where torch is installed.

    Silero would be downloaded, and it does not hear the synthetic tones in
    these tests as speech, so a test waiting for the endpoint never returns.
    """
    monkeypatch.setenv("SHADOWTALK_VAD", "energy")
