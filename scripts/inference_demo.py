"""Inference demo script for SalTTS."""

import argparse
from saltts.inference.engine import SalTTSEngine


def main():
    """Run inference demo."""
    parser = argparse.ArgumentParser(description="SalTTS Inference Demo")
    parser.add_argument("--text", type=str, required=True, help="Input text")
    parser.add_argument("--emotion", type=str, default="neutral", help="Emotion")
    parser.add_argument("--speaker-id", type=int, default=0, help="Speaker ID")
    parser.add_argument("--output", type=str, default="output.wav", help="Output path")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--generator-type", type=str, default="flow", help="Generator A type")
    args = parser.parse_args()

    # Initialize engine
    print("Initializing SalTTS engine...")
    engine = SalTTSEngine(device=args.device, generator_a_type=args.generator_type)

    # Synthesize
    print(f"Synthesizing: {args.text}")
    audio_output = engine.synthesize(
        text=args.text,
        emotion=args.emotion,
        speaker_id=args.speaker_id,
    )

    # Save
    engine.save_audio(audio_output, args.output)
    print(f"Latency: {audio_output.latency_ms:.2f}ms")
    print(f"Generator: {audio_output.generator_type}")


if __name__ == "__main__":
    main()
