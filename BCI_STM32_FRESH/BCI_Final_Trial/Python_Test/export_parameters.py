from pathlib import Path
import argparse
import numpy as np
from scipy.signal import butter, sosfilt_zi
HERE=Path(__file__).resolve().parent
INC=HERE.parent/'Core'/'Inc'
def arr(name,a):
    a=np.asarray(a,dtype=float).ravel()
    if not np.isfinite(a).all(): raise ValueError(name+' contains nonfinite values')
    return 'static const double '+name+'['+str(len(a))+'] = {\n'+',\n'.join(', '.join(format(v,'.17g') for v in a[i:i+6]) for i in range(0,len(a),6))+'\n};\n'
def generate_errp():
    with np.load(HERE/'errp_model.npz',allow_pickle=False) as z:
        assert [z[k].shape for k in ('W','P','iref','weights','bias')]==[(8,4),(8,250),(12,12),(78,),()]
        s='#ifndef ERRP_PARAMETERS_H\n#define ERRP_PARAMETERS_H\n'
        for n,k in [('ep_w','W'),('ep_p','P'),('ep_iref','iref')]: s+=arr(n,z[k])
        # Copy weights from same NPZ; not dependent on previous header version.
        def cf(v):
            t=format(float(np.float32(v)),'.9g'); return t+('' if '.' in t or 'e' in t else '.0')+'f'
        (INC/'errp_weights.h').write_text('#ifndef ERRP_WEIGHTS_H\n#define ERRP_WEIGHTS_H\n#define ERRP_FEATURES 78\nstatic const float errp_coef[78]={'+','.join(cf(v) for v in z['weights'])+'};\nstatic const float errp_bias='+cf(z['bias'])+';\n#endif\n')
    for prefix,band in [('ep',(1,10)),('mi',(8,30))]:
        sos=butter(4,band,fs=250,btype='bandpass',output='sos'); s+=arr(prefix+'_sos',sos)+arr(prefix+'_zi',sosfilt_zi(sos))
    (INC/'errp_parameters.h').write_text(s+'#endif\n')
def generate_mi(path):
    import joblib
    import shutil
    from mi_export import export_model
    from mi_features import CHANNELS
    path=Path(path).resolve(); m=joblib.load(path) # trusted local training output ONLY
    if m['format']!='mi-model-v1' or tuple(m['channels'])!=CHANNELS or (m['fs'],m['win'],m['step'])!=(250,500,125): raise ValueError('MI model mismatch')
    t=m['transform']; assert t.iref.shape==(8,8) and t.scaler.mean_.shape==(54,)
    export_model(m['classifier'],path,HERE.parent/'Core'/'Src'/'mi_model.c')
    (INC/'mi_parameters.h').write_text('#ifndef MI_PARAMETERS_H\n#define MI_PARAMETERS_H\n#define MI_READY 1\n'+arr('mi_iref',t.iref)+arr('mi_mean',t.scaler.mean_)+arr('mi_scale',t.scaler.scale_)+'#endif\n')
    print('MI parameters and matching classifier exported. Reinstall and rebuild firmware.')
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--mi-joblib'); args=a.parse_args(); generate_errp()
    if args.mi_joblib: generate_mi(args.mi_joblib)
    print('Parameters exported to',INC)
