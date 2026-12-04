import tempfile, shutil, sys, subprocess, ctypes as C
from pathlib import Path
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
root=Path(__file__).resolve().parent.parent
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'pkg';shutil.copytree(root,p);sys.path.insert(0,str(p/'Python_Test'))
 from mi_features import StreamFilter,MITransform,describe_many,CHANNELS
 from export_parameters import generate_mi
 from synthetic_eeg import generate
 from test_host import ptr,F
 xs=[]; ys=[]
 for i in range(36):
  x=generate(1000,i);t=np.arange(len(x))/250;lab=i%3;x[:,3]+=3*lab*np.sin(2*np.pi*12*t);x[:,5]+=3*(2-lab)*np.sin(2*np.pi*19*t);xs.append(StreamFilter().process(x)[-500:]);ys.append(lab)
 cov,band=describe_many(xs);tr=MITransform().fit(cov,band);m=LogisticRegression().fit(tr.transform(cov,band),ys);jp=p/'dummy.joblib';joblib.dump({'format':'mi-model-v1','channels':CHANNELS,'fs':250,'win':500,'step':125,'classifier':m,'transform':tr},jp);generate_mi(jp)
 lib=p/'m.so';subprocess.run(['gcc','-shared','-fPIC','-O2','-I',str(p/'Core/Inc'),*[str(p/'Core/Src'/f) for f in ('eeg_math.c','eeg_pipeline.c','errp_inference.c','mi_model.c')],'-lm','-o',str(lib)],check=True)
 b=C.CDLL(str(lib));b.mi_features.argtypes=[F,F];b.mi_predict.argtypes=[F,F];ferr=perr=0;agree=0
 for x in xs:
  x=np.ascontiguousarray(x,dtype='float32');o=np.zeros(54,np.float32);q=np.zeros(3,np.float32);assert b.mi_features(ptr(x),ptr(o))==0;ref=tr.window(x);pr=m.predict_proba(ref[None])[0];k=b.mi_predict(ptr(o),ptr(q));ferr=max(ferr,float(max(abs(ref-o))));perr=max(perr,float(max(abs(pr-q))));agree+=int(k==pr.argmax())
 print('MI host feature/classifier parity (temporary synthetic logistic model, not delivered):',agree,'/36, max feature delta',ferr,'max probability delta',perr);assert agree==36 and ferr<.01 and perr<.01
 # Verify that late requests still use the exact cue-aligned 500 samples.
 from test_host import F
 b.eeg_push.argtypes=[C.c_uint32,F];b.eeg_mi_at.argtypes=[C.c_uint32,F,F,C.POINTER(C.c_int)]
 x=generate(820,50);ym=StreamFilter().process(x);b.eeg_reset()
 for i,row in enumerate(x):assert b.eeg_push(i,ptr(row))==0
 o=np.zeros(54,np.float32);q=np.zeros(3,np.float32);k=C.c_int();assert b.eeg_mi_at(800,ptr(o),ptr(q),C.byref(k))==0
 ref=tr.window(ym[300:800]);assert np.max(abs(ref-o))<.01
 print('Exact MI Go-window extraction with 20 later samples: PASS')
 # Fixture classifier only for deterministic protocol state transitions; not deployed.
 (p/'Core/Src/mi_model.c').write_text('''#include "mi_model.h"
 int fixture_label=1;
 int mi_predict(const float x[MI_FEATURES],float q[3]){(void)x;for(int j=0;j<3;j++)q[j]=j==fixture_label?0.96f:0.02f;return fixture_label;}
 const char *mi_model_id(void){return "TEST_ONLY";}''')
 import struct
 lib=p/'trial.so';subprocess.run(['gcc','-shared','-fPIC','-O2','-Wall','-I',str(p/'Core/Inc'),'-I',str(p/'Tests/USB_Stub'),*[str(f) for f in (p/'Core/Src').glob('*.c')],str(p/'Tests/USB_Stub/stub.c'),'-lm','-o',str(lib)],check=True)
 b=C.CDLL(str(lib));b.errp_cdc_feed.argtypes=[C.c_char_p,C.c_uint32];ln=C.c_uint.in_dll(b,'reply_len');r=(C.c_ubyte*4096).in_dll(b,'reply');fixture=C.c_int.in_dll(b,'fixture_label')
 def req(msg):
  ln.value=0
  for j in range(0,len(msg),13):
   part=msg[j:j+13];b.errp_cdc_feed(part,len(part));b.errp_cdc_poll()
  return bytes(r[:ln.value])
 def fields(msg):
  res=req(msg).decode().strip();assert not res.startswith('ERR:'),res
  return {k:int(v) for k,v in (a.split(':',1) for a in res.split(','))}
 x=generate(6000,3);index=0
 def step(n,clench=0,valid=1):
  global index
  for j in range(n):
   b.stub_advance(4);req(b'EEG0'+struct.pack('<I',index)+x[index].tobytes());index+=1
   if j%25==0:fields(b'GATE'+bytes([valid,clench]))
  return fields(b'GATE'+bytes([valid,clench]))
 assert req(b'VER0')==b'VER:TRIAL3,PWM:0\r\n';assert req(b'RST0')==b'OK:RESET\r\n'
 assert step(750)['STATE']==0;assert step(25,1)['STATE']==1;assert step(25)['STATE']==2;assert step(500)['STATE']==3
 for i in (1,2):
  fixture.value=i;g=index;assert fields(b'GO00'+struct.pack('<I',g))['STATE']==4
  assert req(b'MIRN').startswith(b'ERR:MI_NOT_DUE');step(500);s=fields(b'MIRN');assert s['ACCEPT']==1 and s['DIR']==i and s['STATE']==5
  e=s['MOVE'];assert req(b'MIRN').startswith(b'ERR:MI_NOT_DUE');step(200);pred=fields(b'EVNT'+struct.pack('<I',e));assert pred['STATE']==6
  assert step(313)['STATE']==3
 fixture.value=0;g=index;assert fields(b'GO00'+struct.pack('<I',g))['STATE']==4;step(500);s=fields(b'MIRN');assert s['ACCEPT']==0 and s['STATE']==6
 assert step(313)['STATE']==3;assert step(25,1)['STATE']==0
 print('PASS: fragmented USB timed trial integration, 2 complete MI/ErrP cycles on one clench, 1 Rest trial, second-clench stop (fixture classifier only)')
