"""Compatibility wrapper for the pre-1.1.1 example command. Prefer raymrt run."""
import sys
from raymrt.cli import main

if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
