"""Compile/run portable C core with GCC (host, not ARM). No hardware required."""
from pathlib import Path
import ctypes as C, subprocess,tempfile,shutil
import numpy as np
from synthetic_eeg import generate
from model_features import CausalFilter,feature_from_filtered_epoch,pc_probability
from mi_features import StreamFilter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
F=C.POINTER(C.c_float)
def ptr(a):return a.ctypes.data_as(F)
def run():
    gcc=shutil.which('gcc')
    if not gcc:raise SystemExit('GCC needed for host test (not required for hardware tests)')
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/('bci.dll' if __import__('os').name=='nt' else 'bci.so')
        subprocess.run([gcc,'-shared','-fPIC','-O2','-Wall','-Wextra','-I',str(ROOT/'Core/Inc'),*[str(ROOT/'Core/Src'/f) for f in ('eeg_math.c','eeg_pipeline.c','errp_inference.c','mi_model.c','bci_controller.c')],'-lm','-o',str(lib)],check=True)
        b=C.CDLL(str(lib));b.eeg_push.argtypes=[C.c_uint32,F];b.eeg_filtered.argtypes=[C.c_uint32,C.c_int,F];b.eeg_errp.argtypes=[C.c_uint32,F,F,C.POINTER(C.c_int)];b.eeg_mi.argtypes=[F,F,C.POINTER(C.c_int)]
        max_y=max_miy=max_f=max_p=0.;n=0
        for seed in range(12):
            x=generate(1600,seed);y=CausalFilter().process(x);ym=StreamFilter().process(x);b.eeg_reset()
            for i,row in enumerate(x):
                assert b.eeg_push(i,ptr(row))==0
                if i%23==0:
                    o=np.zeros(8,np.float32);assert b.eeg_filtered(i,0,ptr(o))==0;max_y=max(max_y,float(np.max(abs(o-y[i]))));assert b.eeg_filtered(i,1,ptr(o))==0;max_miy=max(max_miy,float(np.max(abs(o-ym[i]))))
                if i in (399,699,999,1299,1599):
                    g=i+1-200;f=np.zeros(78,np.float32);prob=C.c_float();label=C.c_int();assert b.eeg_errp(g,ptr(f),C.byref(prob),C.byref(label))==0
                    ref=feature_from_filtered_epoch(y[g-50:g+200]);p=pc_probability(ref);max_f=max(max_f,float(np.max(abs(f-ref))));max_p=max(max_p,abs(prob.value-p));assert label.value==int(p>=.5);n+=1
            assert b.eeg_push(1601,ptr(x[0]))<0;assert b.eeg_errp(1400,ptr(f),C.byref(prob),C.byref(label))<0
        print(f'ErrP host parity: {n}/{n} class agreement; max filter delta {max_y:.8g} uV; MI filter delta {max_miy:.8g} uV; max feature delta {max_f:.8g}; max probability delta {max_p:.8g}')
        assert max_y<1e-4 and max_miy<1e-4 and max_f<1e-3 and max_p<.005
        # Controller test is in test_trials.py, separate from numerical parity.
        if '#define MI_READY 0' in (ROOT/'Core/Inc/mi_parameters.h').read_text():
            f=np.zeros(54,np.float32);q=np.zeros(3,np.float32);k=C.c_int();assert b.eeg_mi(ptr(f),ptr(q),C.byref(k))==-3;print('MI untrained guard: PASS')
if __name__=='__main__':run()
