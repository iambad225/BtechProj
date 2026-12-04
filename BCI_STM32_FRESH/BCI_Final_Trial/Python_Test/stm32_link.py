"""TRIAL3 fixed-frame USB transport; compatible with old ERPP request."""
import struct
import numpy as np
import serial
class STM32Link:
    def __init__(self,port): self.port=port;self.ser=None;self.index=0
    def open(self):
        self.ser=serial.Serial(self.port,115200,timeout=4,write_timeout=4)
        self.ser.reset_input_buffer();return self
    def close(self):
        if self.ser is not None:self.ser.close();self.ser=None
    def __enter__(self):return self.open()
    def __exit__(self,*_):self.close()
    def _line(self):
        raw=self.ser.readline()
        if not raw.endswith(b'\n'):raise TimeoutError('Incomplete STM32 reply; reset board before retrying')
        line=raw.decode('ascii').strip()
        if line.startswith('ERR:'):raise RuntimeError(line)
        return line
    def _fields(self,prefix):
        line=self._line()
        if not line.startswith(prefix+':'):raise RuntimeError('Unexpected reply '+line)
        return {k:int(v) for k,v in (item.split(':',1) for item in line.split(','))}
    def version(self):
        self.ser.write(b'VER0');s=self._line()
        if s not in ('VER:TRIAL3,PWM:0','VER:TRIAL3,PWM:1'):raise RuntimeError('Wrong firmware: '+s)
        return s.endswith('1')
    def go(self,index):
        self.ser.write(b'GO00'+struct.pack('<I',index));s=self._fields('STAT')
        if s['FAULT'] or s['STAT']!=self.index or s['STATE']!=4:raise RuntimeError('Go rejected: '+str(s))
        return s
    def reset(self):
        self.ser.write(b'RST0')
        if self._line()!='OK:RESET':raise RuntimeError('Reset failed')
        self.index=0
    def status(self):
        self.ser.write(b'STAT');s=self._fields('STAT')
        if s['FAULT'] or s['STAT']!=self.index:raise RuntimeError(f'Stream loss: host {self.index}, MCU {s}')
        return s
    def stream(self,x):
        x=np.asarray(x,dtype='<f4')
        if x.ndim!=2 or x.shape[1]!=8 or not np.isfinite(x).all():raise ValueError('Expected finite N x 8 samples in uV')
        for i in range(0,len(x),32):
            batch=x[i:i+32];end=self.index+len(batch)
            if end>=2**32:raise OverflowError('Reset stream before index wrap')
            msg=b''.join(b'EEG0'+struct.pack('<I',self.index+j)+v.tobytes() for j,v in enumerate(batch))
            self.ser.write(msg);self.index=end;self.status()
    def event(self,index):
        self.ser.write(b'EVNT'+struct.pack('<I',index));return self._fields('PRED')
    def predict(self,features):
        x=np.asarray(features,dtype='<f4').reshape(-1)
        if x.shape!=(78,) or not np.isfinite(x).all():raise ValueError('Need 78 finite features')
        self.ser.write(b'ERPP'+x.tobytes());s=self._fields('PRED');return s['PRED'],s['PPM']/1e6
    def _binary(self,msg,tag,n):
        self.ser.write(msg);head=self.ser.read(4)
        if head==b'ERR:':raise RuntimeError(head.decode()+self.ser.readline().decode().strip())
        if head!=tag:raise RuntimeError(f'Unexpected binary header {head!r}')
        data=self.ser.read(4*n)
        if len(data)!=4*n:raise TimeoutError('Incomplete binary reply')
        return np.frombuffer(data,dtype='<f4').copy()
    def filtered(self,index,mi=False):return self._binary(b'FILT'+struct.pack('<IB',index,int(mi)),b'FLTR',8)
    def features(self):return self._binary(b'FTRS',b'FEAT',78)
    def mi(self,control=False):
        self.ser.write(b'MIRN' if control else b'MIPR');return self._fields('MI')
    def mi_id(self):
        self.ser.write(b'MID0');s=self._line()
        if not s.startswith('MID:'):raise RuntimeError(s)
        return s[4:]
    def mi_features(self):return self._binary(b'MIFR',b'MIFT',54)
    def gate(self,valid,clench):
        self.ser.write(b'GATE'+bytes([int(bool(valid)),int(bool(clench))]));s=self._fields('STAT')
        if s['FAULT'] or s['STAT']!=self.index:raise RuntimeError('Gate stream fault')
        return s
