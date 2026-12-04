"""Synthetic EEG parity through real USB CDC; no Cyton or servo required."""
import argparse,time
import numpy as np
from stm32_link import STM32Link
from synthetic_eeg import generate
from model_features import CausalFilter,feature_from_filtered_epoch,pc_probability
from mi_features import StreamFilter
p=argparse.ArgumentParser();p.add_argument('--port',default='COM9');p.add_argument('--mi-joblib');p.add_argument('--latest-mi',action='store_true');a=p.parse_args()
if a.latest_mi:
    import json
    from mi_train import MODELS
    run=MODELS/(MODELS/'latest.txt').read_text().strip();a.mi_joblib=str(run/(json.loads((run/'manifest.json').read_text())['best_mcu']+'.joblib'))
x=generate(1500);y=CausalFilter().process(x);ym=StreamFilter().process(x)
with STM32Link(a.port) as m:
    assert not m.version(), "Disable PWM before diagnostics"
    m.reset();m.gate(False,False);max_f=max_p=max_y=0.;n=0
    t0=time.perf_counter()
    for end in (500,750,1000,1250,1500):
        m.stream(x[m.index:end]);g=end-200
        for idx in (end-250,end-1):
            for is_mi,ref in ((False,y),(True,ym)):
                max_y=max(max_y,float(np.max(abs(m.filtered(idx,is_mi)-ref[idx]))))
        s=m.event(g);f=m.features();ref=feature_from_filtered_epoch(y[g-50:g+200]);pr=pc_probability(ref)
        df=float(np.max(abs(f-ref)));dp=abs(s['PPM']/1e6-pr);max_f=max(max_f,df);max_p=max(max_p,dp)
        assert s['PRED']==int(pr>=.5) and s['DIR']==0
        assert m.predict(ref)[0]==int(pr>=.5)
        n+=1;print(f'Epoch {n}: label={s["PRED"]}, feature delta={df:.7g}, probability delta={dp:.7g}, MCU ErrP time={s["MS"]} ms')
    print('USB samples:',m.status()['STAT'],'; elapsed:',round(time.perf_counter()-t0,2),'s')
    print('Max filter/feature/probability differences:',max_y,max_f,max_p)
    assert max_y<1e-4 and max_f<1e-3 and max_p<.005
    if a.mi_joblib:
        import joblib,hashlib
        from pathlib import Path
        assert m.mi_id()==hashlib.sha256(Path(a.mi_joblib).read_bytes()).hexdigest()[:16],'Wrong MI model flashed'
        model=joblib.load(a.mi_joblib);ref=model['transform'].window(ym[-500:]);s=m.mi();f=m.mi_features();q=model['classifier'].predict_proba(ref[None])[0]
        dq=max(abs(np.array([s['P0'],s['P1'],s['P2']])/1e6-q));df=max(abs(f-ref))
        print('MI feature delta',df,'probability delta',dq,'MS',s['MS']);assert df<.01 and dq<.01 and s['MI']==int(q.argmax())
    else:
        try:m.mi()
        except RuntimeError as e:assert 'MI_UNTRAINED' in str(e);print('MI untrained guard: PASS')
        else:print('MI is trained; supply matching --mi-joblib to validate')
    m.gate(False,False);print('PASS: numerical and transport tests (not clinical accuracy or real-time guarantee)')
