"""
NanoCodec Audio Dataset Processing Pipeline

Main entry point for the multi-GPU audio encoding pipeline.
Processes audio datasets using NVIDIA NeMo NanoCodec for efficient compression.

Usage:
    python main.py [--config path/to/config.yaml]
"""

import sys
import argparse
import torch
from pathlib import Path

from utils.config_loader import ConfigLoader
from utils.pipeline import AudioProcessingPipeline
from utils.logger import setup_main_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="NanoCodec Audio Dataset Processing Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file (default: config.yaml)"
    )
    return parser.parse_args()


def print_banner():
    """Print pipeline banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║         NanoCodec Audio Dataset Processing Pipeline          ║
    ║              Multi-GPU Batch Audio Encoding                  ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def check_environment():
    """Check environment and dependencies."""
    print("\n🔍 Checking environment...")
    print(f"   Python: {sys.version.split()[0]}")
    print(f"   PyTorch: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"      - GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("   ❌ ERROR: No CUDA devices found!")
        print("   This pipeline requires GPU support.")
        return False

    return True


def main():
    """Main entry point."""
    # Print banner
    print_banner()

    # Parse arguments
    args = parse_args()

    # Check environment
    if not check_environment():
        sys.exit(1)

    try:
        # Load configuration
        print(f"\n📋 Loading configuration from: {args.config}")
        config = ConfigLoader.load(args.config)

        # Validate configuration
        print("   Validating configuration...")
        ConfigLoader.validate(config)
        print("   ✓ Configuration valid")

        # Create output directory
        ConfigLoader.create_output_dir(config)

        # Setup main logger
        logger = setup_main_logger(config.process_settings.out_dir)

        # Create and run pipeline
        pipeline = AudioProcessingPipeline(config)
        pipeline.run()

        # Success message
        print("\n" + "=" * 60)
        print("🎉 Pipeline finished successfully!")
        print("=" * 60)

        return 0

    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("⚠️  Pipeline interrupted by user")
        print("=" * 60)
        return 130  # Standard exit code for SIGINT

    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("   Please check that the file exists and the path is correct.")
        return 1

    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        print("   Please check your config.yaml file.")
        return 1

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
