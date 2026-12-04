"""MI requests share USB CDC with ErrP but use a disjoint framed protocol."""
import struct
import numpy as np
from mi_features import N_FEATURES
class MILink:
    def __init__(self,port,model_id): self.port=port; self.model_id=model_id; self.ser=None; self.seq=0
    def open(self):
        import serial
        self.ser=serial.Serial(self.port,115200,timeout=1.5,write_timeout=1.5)
        try:
            self.ser.reset_input_buffer(); self.ser.write(b'MIQ1')
            line=self.ser.readline().decode('ascii',errors='replace').strip()
            if line!=f'MIINFO:{self.model_id},N:{N_FEATURES}': raise RuntimeError(f'Model/firmware mismatch: {line or "no MI response"}; flash the matching exported model')
        except Exception: self.close(); raise
        return self
    def predict(self,x):
        x=np.asarray(x,dtype='<f4').reshape(-1)
        if len(x)!=N_FEATURES or not np.isfinite(x).all(): raise ValueError('Invalid MI features')
        self.seq=(self.seq+1)&0xffffffff
        self.ser.write(b'MIP1'+struct.pack('<I',self.seq)+x.tobytes())
        line=self.ser.readline().decode('ascii',errors='replace').strip()
        if line.startswith('ERR:'): raise RuntimeError(line)
        try:
            d=dict(v.split(':',1) for v in line.split(',')); k=int(d['C']); p=np.array([int(d[f'P{i}'])/1e6 for i in range(3)])
            if int(d['MI'])!=self.seq or k not in (0,1,2) or not np.all((p>=0)&(p<=1)) or abs(p.sum()-1)>1e-4: raise ValueError()
        except Exception as e: raise RuntimeError(f'Invalid or missing MI response: {line!r}') from e
        return k,p
    def close(self):
        if self.ser is not None: self.ser.close(); self.ser=None
