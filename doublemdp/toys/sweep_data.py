"""Freeze independent scarcity, overlap, and path-length controls before learning."""
import argparse
import json
from pathlib import Path
from .datasets import navigation_data
from ..data import save_dataset,file_sha256


def generate(output,seeds,dimensions=(2,3),base_paths=100):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);records=[]
    settings=[dict(axis='scarcity',trajectories=n,overlap_steps=6,stages=3) for n in (5,20,base_paths)]
    settings += [dict(axis='overlap',trajectories=base_paths,overlap_steps=n,stages=3) for n in (0,3,12)]
    settings += [dict(axis='path_length',trajectories=base_paths,overlap_steps=6,stages=n) for n in (2,5)]
    for dimension in dimensions:
        for setting in settings:
            for seed in seeds:
                fields={k:v for k,v in setting.items() if k!='axis'}
                name=f"navigation{dimension}d_{setting['axis']}_n{fields['trajectories']}_overlap{fields['overlap_steps']}_stages{fields['stages']}_seed{seed}"
                path=output/(name+'.npz')
                if path.exists():
                    metadata=json.loads(path.with_suffix('.json').read_text())
                    if file_sha256(path)!=metadata['file_sha256']:raise ValueError(f'Changed frozen data: {path}')
                else:
                    arrays,metadata=navigation_data(dimension=dimension,condition='stitching_supported',seed=seed,**fields)
                    metadata.update(sweep_axis=setting['axis'],dataset_split='fixed_training',evaluation_seed=20261102)
                    metadata=save_dataset(path,arrays,metadata)
                records.append(dict(path=str(path.resolve()),**metadata))
                (output/'manifest.json').write_text(json.dumps(dict(status='data_generated_training_pending',independent_dataset_seeds=seeds,records=records),indent=2)+'\n')
                print(name,metadata['count'],flush=True)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(20261102,20261107)))
    args=parser.parse_args();generate(args.output,args.seeds)


if __name__=='__main__':main()
