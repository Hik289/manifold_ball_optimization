"""Tiny GPU job queue: run shell commands with at most K concurrent jobs per GPU; skip finished outputs.

usage: python experiments/jobqueue.py jobs.txt K [GPU ...]
  each line of jobs.txt: <out.json> <command ...>
  a job is skipped when <out.json> already holds "done": true; its log is written to <out>.log
  GPUs default to the comma-separated list in $GPUS, or to GPU 0."""
import json
import os
import subprocess
import sys
import time

jobs = [l.strip().split(' ', 1) for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
K = int(sys.argv[2])
gpus = [int(g) for g in sys.argv[3:]] or [int(g) for g in os.environ.get('GPUS', '0').split(',')]
running = {g: [] for g in gpus}


def done(out):
    try:
        return json.load(open(out)).get('done', False)
    except Exception:
        return False


pending = [j for j in jobs if not done(j[0])]
print(f'{len(pending)} pending of {len(jobs)}', flush=True)
while pending or any(running.values()):
    for g in gpus:
        running[g] = [p for p in running[g] if p.poll() is None]
        while pending and len(running[g]) < K:
            out, cmd = pending.pop(0)
            os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
            log = os.path.splitext(out)[0] + '.log'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS='1')
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=open(log, 'a'), stderr=subprocess.STDOUT)
            running[g].append(p)
            print(time.strftime('%H:%M:%S'), 'start', g, out, flush=True)
    time.sleep(20)
print('ALL DONE', flush=True)
