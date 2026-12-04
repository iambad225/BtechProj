"""Timed synthetic-stream trial smoke test on actual STM32 (PWM must be disabled).
Requires matching real MI model already deployed. Never demonstrates EEG accuracy.
A synthetic window may classify Rest or below threshold, so ErrP path is conditional.
"""
import argparse,time,json
import numpy as np
from stm32_link import STM32Link
from synthetic_eeg import generate
from mi_train import MODELS
p=argparse.ArgumentParser();p.add_argument('--port',default='COM9');a=p.parse_args()
run=MODELS/(MODELS/'latest.txt').read_text().strip();expected=json.loads((run/'manifest.json').read_text())['model_id']
x=generate(8000,12)
with STM32Link(a.port) as m:
    assert not m.version(),'PWM must be OFF';m.reset();assert m.mi_id()==expected,'Wrong MI model flashed'
    def stream(n,clench=False):
        end=m.index+n;t=time.monotonic();start=m.index
        while m.index<end:
            target=min(m.index+10,end);due=t+(target-start)/250;time.sleep(max(0,due-time.monotonic()))
            m.stream(x[m.index:target]);s=m.gate(True,clench)
        return s
    try:
        assert stream(750)['STATE']==0;assert stream(125,True)['STATE']==1;assert stream(550)['STATE']==3
        for trial in range(2):
            g=m.index;m.go(g);stream(500);s=m.mi(control=True);print('MI',trial+1,s)
            if s['ACCEPT']:
                assert s['STATE']==5;event=s['MOVE'];stream(200);p=m.event(event);assert p['STATE']==6;print('ErrP',p)
            else:assert s['STATE']==6;print('No motion (Rest or low confidence); no ErrP trial')
            assert stream(340)['STATE']==3,'Rest did not return to Ready'
        assert stream(125,True)['STATE']==0;print('PASS: 2 automatic trials after one simulated clench; stop on second clench. Conditional ErrP only.')
    finally:m.gate(False,False)
