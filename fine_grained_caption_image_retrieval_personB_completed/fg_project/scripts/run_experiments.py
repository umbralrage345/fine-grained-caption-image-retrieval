"""Run G, L2 and L1 sequentially on the real Person A data.

Use a small --limit first. Remove the limits for the final 1000-image test.
"""
import argparse, subprocess, sys

p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=25); p.add_argument('--train-limit',type=int); p.add_argument('--val-limit',type=int); p.add_argument('--test-limit',type=int); p.add_argument('--device',default='cuda' if __import__('torch').cuda.is_available() else 'cpu'); p.add_argument('--batch-size',type=int,default=128)
a=p.parse_args()
for model in ('g','l2','l1'):
    cmd=[sys.executable,'train.py','--model',model,'--epochs',str(a.epochs),'--batch-size',str(a.batch_size),'--device',a.device]
    for flag,val in (('--train-limit',a.train_limit),('--val-limit',a.val_limit),('--test-limit',a.test_limit)):
        if val is not None: cmd += [flag,str(val)]
    print('\nRUNNING:', ' '.join(cmd), flush=True)
    rc=subprocess.call(cmd)
    if rc: raise SystemExit(rc)
print('\nCompleted G, L2 and L1. Check results/results.csv and results/ranks/.')
