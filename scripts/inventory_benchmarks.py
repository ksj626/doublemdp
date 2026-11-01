#!/usr/bin/env python3
"""Rebuild source-derived benchmark coverage and source-hash locks."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from doublemdp.benchmarks.inventory import ROOT,build_inventory,source_manifest

if __name__=="__main__":
    data=build_inventory()
    (ROOT/"configs/coverage_inventory.json").write_text(json.dumps(data,indent=2)+"\n")
    (ROOT/"configs/sources_benchmarks.json").write_text(json.dumps(source_manifest(),indent=2)+"\n")
    print(json.dumps({"rows":len(data["rows"]),"counts":{k:{key:value for key,value in v.items() if not isinstance(value,list)} for k,v in data["counts"].items()}},indent=2))
