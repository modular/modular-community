from rune_media_av import (
    DEFAULT_RECORD_CHANNELS,
    DEFAULT_RECORD_SAMPLE_RATE,
    MAX_RECORD_SAMPLE_RATE,
    MIN_RECORD_SAMPLE_RATE,
)


def main() raises:
    if DEFAULT_RECORD_SAMPLE_RATE < MIN_RECORD_SAMPLE_RATE:
        raise Error("default sample rate below minimum")
    if DEFAULT_RECORD_SAMPLE_RATE > MAX_RECORD_SAMPLE_RATE:
        raise Error("default sample rate above maximum")
    print("rune_media_av ok:", DEFAULT_RECORD_SAMPLE_RATE, "Hz,", DEFAULT_RECORD_CHANNELS, "ch")
