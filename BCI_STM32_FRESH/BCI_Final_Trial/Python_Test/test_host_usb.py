"""Compile actual protocol against simulated HAL/USB; not an ARM/USB hardware test."""
import ctypes as C,struct,tempfile,subprocess
from pathlib import Path
import numpy as np
from synthetic_eeg import generate
from model_features import CausalFilter,feature_from_filtered_epoch,pc_probability
root=Path(__file__).resolve().parent.parent
with tempfile.TemporaryDirectory() as d:
 lib=Path(d)/'usb_stub.so'
 subprocess.run(['gcc','-shared','-fPIC','-O2','-Wall','-Wextra','-I',str(root/'Core/Inc'),'-I',str(root/'Tests/USB_Stub'),*[str(f) for f in (root/'Core/Src').glob('*.c')],str(root/'Tests/USB_Stub/stub.c'),'-lm','-o',str(lib)],check=True)
 b=C.CDLL(str(lib));b.errp_cdc_feed.argtypes=[C.c_char_p,C.c_uint32];n=C.c_uint.in_dll(b,'reply_len');r=(C.c_ubyte*4096).in_dll(b,'reply')
 def req(msg):
  n.value=0
  for i in range(0,len(msg),13):
   x=msg[i:i+13];b.errp_cdc_feed(x,len(x));b.errp_cdc_poll()
  return bytes(r[:n.value])
 assert req(b'RST0')==b'OK:RESET\r\n'
 x=generate(550)
 for i in range(0,len(x),32):
  batch=x[i:i+32];s=req(b''.join(b'EEG0'+struct.pack('<I',i+j)+v.tobytes() for j,v in enumerate(batch))+b'STAT');assert s.startswith(f'STAT:{i+len(batch)},FAULT:0'.encode()),s
 s=req(b'EVNT'+struct.pack('<I',350));f=req(b'FTRS');ref=feature_from_filtered_epoch(CausalFilter().process(x)[300:550]);assert f[:4]==b'FEAT';assert max(abs(np.frombuffer(f[4:],'<f4')-ref))<1e-3;assert s.startswith(f'PRED:{int(pc_probability(ref)>=.5)}'.encode())
 if '#define MI_READY 0' in (root/'Core/Inc/mi_parameters.h').read_text():assert req(b'MID0')==b'MID:UNTRAINED\r\n';assert req(b'MIPR')==b'ERR:MI_UNTRAINED\r\n'
 assert req(b'ERPP'+ref.astype('<f4').tobytes()).startswith(b'PRED:');assert req(b'EEG0'+struct.pack('<I',551)+x[0].tobytes()+b'STAT').startswith(b'STAT:550,FAULT:1');print('USB parser host-stub test PASS: fragmented packets, 550 EEG samples, status, event, legacy, gap guard')
