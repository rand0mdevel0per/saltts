"""Model export script for SalTTS."""

import argparse
import torch
from saltts.inference.engine import SalTTSEngine


def export_model(engine, output_path, format="torchscript"):
    """Export model for deployment."""
    print(f"Exporting model to {format}...")

    if format == "torchscript":
        # Export to TorchScript
        scripted_model = torch.jit.script(engine.generator_a)
        torch.jit.save(scripted_model, output_path)
        print(f"Model exported to {output_path}")

    elif format == "onnx":
        # Export to ONNX
        dummy_input = torch.randn(1, 100, 256).to(engine.device)
        dummy_conditioning = torch.randn(1, 256).to(engine.device)

        torch.onnx.export(
            engine.generator_a,
            (dummy_input, dummy_conditioning),
            output_path,
            input_names=["prosody", "conditioning"],
            output_names=["mel"],
            dynamic_axes={
                "prosody": {0: "batch", 1: "time"},
                "mel": {0: "batch", 2: "time"},
            },
        )
        print(f"Model exported to {output_path}")

    else:
        print(f"Unknown export format: {format}")


def main():
    """Export model."""
    parser = argparse.ArgumentParser(description="SalTTS Model Export")
    parser.add_argument("--output", type=str, required=True, help="Output path")
    parser.add_argument("--format", type=str, default="torchscript", help="Export format")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    args = parser.parse_args()

    # Initialize engine
    print("Initializing SalTTS engine...")
    engine = SalTTSEngine(device=args.device)

    # Export
    export_model(engine, args.output, args.format)


if __name__ == "__main__":
    main()
