"""Stream weights one layer at a time for 4 GB CUDA cards or run on CPU."""
from isolift.inference import main

if __name__ == "__main__":
    main(fast=False)
