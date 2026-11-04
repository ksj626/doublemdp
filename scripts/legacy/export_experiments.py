#!/usr/bin/env python3
"""Generate auditable provisional CSV tables from resolved plans and actual runs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from doublemdp.experiments.exports import export_experiments

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--outputs',type=Path,default=Path('/home/dmsdmswns/doublemdp_outputs'))
parser.add_argument('--out',type=Path,default=Path('/home/dmsdmswns/doublemdp_outputs/expansion/exports'))
parser.add_argument('--actual-only',action='store_true')
parser.add_argument('--profile',choices=['native_reproduction','established_or_new_port','controlled_comparison'],default='native_reproduction')
args=parser.parse_args()
summary=export_experiments(args.outputs,args.out,include_plans=not args.actual_only,profile=args.profile)
print(json.dumps(summary,indent=2))
