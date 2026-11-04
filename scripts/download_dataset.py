"""Compatibility command for the reusable dataset downloader."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from doublemdp.experiments.download import download, main

if __name__ == '__main__':
    main()
