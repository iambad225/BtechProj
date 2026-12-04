"""Deterministic test of the actual C controller. No actual motor/EEG used."""
import ctypes as C, subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent.parent
with tempfile.TemporaryDirectory() as tmp:
    lib=Path(tmp)/'controller.so'
    subprocess.run(['gcc','-shared','-fPIC','-O2','-Wall','-Wextra','-Werror','-I',str(root/'Core/Inc'),str(root/'Core/Src/bci_controller.c'),'-o',str(lib)],check=True)
    b=C.CDLL(str(lib));b.bci_accept_mi.argtypes=[C.c_uint32,C.c_uint32,C.c_int,C.c_float];b.bci_feedback.argtypes=[C.c_uint32,C.c_uint32,C.c_uint32,C.c_int,C.c_float]
    b.bci_go.argtypes=[C.c_uint32,C.c_uint32,C.c_uint32]
    def check(state,dir=None):
        assert b.bci_state()==state,(state,b.bci_state())
        if dir is not None:assert b.bci_direction()==dir,(dir,b.bci_direction())
    t=3000;n=750
    def beat(ms,clench=0,valid=1):
        global t,n
        # Step time in 4ms increments; no accelerated artificial arming.
        assert ms%4==0
        for _ in range(ms//4):
            t+=4;n+=1;b.bci_samples(t,n)
            if t%100==0:b.bci_gate(t,n,valid,clench)
        b.bci_gate(t,n,valid,clench)
    b.bci_reset();b.bci_samples(t,n);b.bci_gate(t,n,1,1);check(0,0)
    beat(100);check(0);beat(100,1);check(1);beat(100);check(2)
    # release occurred at end of clench; may have occurred early in beat.
    beat(1800);check(2);assert b.bci_go(t,n,n)==0
    beat(200);check(3);assert b.bci_go(t,n,n)==1;g=n;check(4)
    beat(1996);assert b.bci_accept_mi(t,n,1,.95)==-1;check(4,0)
    beat(4);assert n==g+500;assert b.bci_accept_mi(t,n,1,.95)==1;check(5,1);e=n
    assert b.bci_accept_mi(t,n,2,.95)==-1 # MI ignored during feedback
    beat(800);assert b.bci_feedback(t,n,e,0,.1)==1;check(6,1)
    beat(1248);check(6,1);beat(4);check(3,1) # no new clench
    assert b.bci_go(t,n,n)==1;beat(2000);assert b.bci_accept_mi(t,n,2,.95)==1;check(5,2);e=n
    beat(800);assert b.bci_feedback(t,n,e,1,.95)==1;check(6,1) # veto restores left, not neutral
    beat(1252);check(3,1);assert b.bci_go(t,n,n)==1;beat(2000);assert b.bci_accept_mi(t,n,0,.99)==0;check(6,1) # Rest: no new movement
    beat(1252);check(3,1);assert b.bci_go(t,n,n)==1;beat(2000);assert b.bci_accept_mi(t,n,2,.4)==0;check(6,1)
    beat(1252);check(3,1);beat(100,1);check(0,0) # second clench stops
    beat(100);beat(100,1);beat(100);beat(2000);check(3);b.bci_poll(t+501);check(0,0) # stale data/gate
    # New session, invalid EXG during feedback, then bad event timing.
    t+=600;n+=150;b.bci_samples(t,n);b.bci_gate(t,n,1,0);beat(100,1);beat(100);beat(2000);check(3)
    assert b.bci_go(t,n,n)==1;beat(2000);assert b.bci_accept_mi(t,n,1,.95)==1;check(5,1)
    b.bci_gate(t,n,0,0);check(0,0)
    beat(100);beat(100,1);beat(100);beat(2000);check(3);assert b.bci_go(t,n,n)==1;beat(2000);assert b.bci_accept_mi(t,n,1,.95)==1;e=n
    beat(800);assert b.bci_feedback(t,n,e-1,0,.1)==0;check(0,0)
    print('PASS: one clench, settle, exact 500 samples, MI exclusion, keep, veto to previous pose, repeated trials, 313-sample rest, Rest/low confidence, second-clench stop, stale gate/EEG, invalid gate, bad event timing')
