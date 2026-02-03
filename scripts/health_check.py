"""Health check script for SalTTS."""

import sys
from saltts.inference.engine import SalTTSEngine


def check_components():
    """Check all components."""
    print("SalTTS Health Check")
    print("=" * 50)

    try:
        # Initialize engine
        print("✓ Initializing engine...")
        engine = SalTTSEngine(device="cpu")

        # Test synthesis
        print("✓ Testing synthesis...")
        audio_output = engine.synthesize("Hello, this is a test.")

        # Check latency
        print(f"✓ Latency: {audio_output.latency_ms:.2f}ms")

        # Check audio
        if audio_output.waveform is not None:
            print(f"✓ Audio generated: {len(audio_output.waveform)} samples")
        else:
            print("✗ Audio generation failed")
            return False

        print("\n" + "=" * 50)
        print("All checks passed!")
        return True

    except Exception as e:
        print(f"\n✗ Health check failed: {e}")
        return False


def main():
    """Run health check."""
    success = check_components()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
