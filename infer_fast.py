"""Throughput-oriented inference for CUDA cards with 8 GB or more VRAM."""
from isolift.inference import main

if __name__ == "__main__":
    main(fast=True)
