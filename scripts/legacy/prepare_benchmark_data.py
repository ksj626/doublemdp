"""Compatibility entry point for registered benchmark preparation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from doublemdp.benchmarks.preparation import *

if __name__ == '__main__':
    main()
