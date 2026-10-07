"""Validate the real Person A Flickr30k outputs before expensive training."""
import argparse, json, os
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',default='data')
    p.add_argument('--feature-dir',default='features')
    a=p.parse_args()
    ok=True
    for split in ('train','val','test'):
        rp=f'{a.feature_dir}/{split}_regions.npy'; cp=f'{a.data_dir}/{split}_captions.npy'; mp=f'{a.data_dir}/{split}_masks.npy'
        for f in (rp,cp,mp):
            if not os.path.exists(f): print('MISSING',f); ok=False
        if not all(os.path.exists(f) for f in (rp,cp,mp)): continue
        r=np.load(rp,mmap_mode='r'); c=np.load(cp,mmap_mode='r'); m=np.load(mp,mmap_mode='r')
        print(f'{split}: regions={r.shape} {r.dtype}; captions={c.shape}; masks={m.shape}')
        if r.ndim!=3 or r.shape[1:]!=(49,2048): ok=False; print('  ERROR: expected (N,49,2048)')
        if c.shape[0]!=5*r.shape[0] or m.shape!=c.shape: ok=False; print('  ERROR: expected exactly 5 captions/image and matching masks')
        if np.asarray(r[:min(20,len(r))],dtype=np.float32).shape[0] and np.isnan(np.asarray(r[:min(20,len(r))],dtype=np.float32)).any(): ok=False; print('  ERROR: NaN in feature sample')
    vp=f'{a.data_dir}/vocab.json'
    if not os.path.exists(vp): print('MISSING',vp); ok=False
    else:
        vocab=json.load(open(vp)); print('vocab size:',len(vocab),'pad:',vocab.get('<pad>'),'unk:',vocab.get('<unk>'))
    gp=f'{a.data_dir}/glove_matrix.npy'
    if not os.path.exists(gp): print('WARNING missing',gp,'— model will use random embeddings')
    else:
        g=np.load(gp,mmap_mode='r'); print('glove:',g.shape,g.dtype)
        if g.ndim!=2 or g.shape[1]!=300: ok=False
    print('VALID' if ok else 'INVALID')
    raise SystemExit(0 if ok else 1)
if __name__=='__main__': main()
