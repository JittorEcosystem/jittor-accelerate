"""Measure the CPU three-step training task with complete tensor materialization."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from runtime import external_output, initialize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
from offline_training import execute


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',choices=['jittor','torch'],required=True);p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=128);p.add_argument('--warmup',type=int,default=2);p.add_argument('--iterations',type=int,default=5);p.add_argument('--output',required=True);a=p.parse_args()
    if min(a.batch,a.width,a.iterations)<1 or a.warmup<0:p.error('invalid dimensions or iteration counts')
    out=external_output(a.output)
    initialized=initialize(a.backend)
    for _ in range(a.warmup):execute(a.backend,a.batch,a.width,initialized)
    samples=[]
    for _ in range(a.iterations):
        start=time.perf_counter();result=execute(a.backend,a.batch,a.width,initialized);samples.append(time.perf_counter()-start)
    result.pop('steps');result.update(kind='benchmark',seconds=samples,median_seconds=statistics.median(samples),warmup=a.warmup,iterations=a.iterations)
    out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
