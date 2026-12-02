"""Print the PyTorch CUDA runtime and logical-device memory, without training."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilities.fullq_uq import print_cuda_report


if __name__ == '__main__':
    print_cuda_report()
