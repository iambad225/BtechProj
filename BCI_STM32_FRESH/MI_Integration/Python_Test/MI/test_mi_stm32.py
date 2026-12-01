"""Numerical parity only, using generated feature vectors (not old EEG CSV)."""
import argparse,json
from pathlib import Path
import numpy as np
from mi_stm32_link import MILink
from mi_train import MODELS

def main():
    p=argparse.ArgumentParser(); p.add_argument('port',nargs='?',default='COM9'); p.add_argument('--run',type=Path); a=p.parse_args()
    run=a.run or MODELS/(MODELS/'latest.txt').read_text().strip()
    meta=json.loads((run/'manifest.json').read_text()); d=np.load(run/'parity_vectors.npz',allow_pickle=False)
    link=MILink(a.port,meta['model_id']).open(); delta=[]; agree=[]
    try:
        for x,pc in zip(d['features'],d['probabilities']):
            k,pr=link.predict(x); delta.append(float(np.max(abs(pc-pr)))); agree.append(k==pc.argmax())
    finally: link.close()
    print(f'Feature vectors: {len(delta)}; max probability delta: {max(delta):.8g}; class agreement: {sum(agree)}/{len(agree)}')
    passed=max(delta)<=.005 and all(agree); print('PARITY PASS' if passed else 'PARITY FAIL'); raise SystemExit(0 if passed else 1)
if __name__=='__main__': main()
