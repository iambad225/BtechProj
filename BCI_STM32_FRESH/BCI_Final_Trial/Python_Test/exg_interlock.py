"""Read envelope from a SEPARATE, electrically isolated/wireless EMG receiver.
No direct body-connected wiring to USB equipment. Receiver contract (ASCII):
EXG,<monotonic sequence>,<nonnegative envelope>,<quality 0 or 1>\n
Units must be consistent with locally calibrated thresholds. Invalid/stale => locked.
The receiver/transmitter and electrical isolation are not supplied by this script.
"""
import time,math
class EXGReceiver:
    def __init__(self,port,high,low):
        import serial
        if not math.isfinite(high) or not math.isfinite(low) or not 0<=low<high:raise ValueError('Require 0 <= low < high')
        self.ser=serial.Serial(port,115200,timeout=0);self.high=high;self.low=low
        self.buf=b'';self.last=None;self.seq=None;self.active=False;self.valid=False
    def read(self):
        data=self.ser.read(self.ser.in_waiting)
        self.buf+=data
        if len(self.buf)>4096:self.buf=b'';self.valid=False
        while b'\n' in self.buf:
            line,self.buf=self.buf.split(b'\n',1)
            try:
                tag,seq,env,quality=line.decode('ascii').strip().split(',');seq=int(seq);env=float(env)
                if tag!='EXG' or quality!='1' or not math.isfinite(env) or env<0:raise ValueError()
                if self.seq is not None and seq<=self.seq:raise ValueError('Repeated/out-of-order packet')
                self.seq=seq;self.last=time.monotonic();self.valid=True
                if env>=self.high:self.active=True
                elif env<=self.low:self.active=False
            except (ValueError,UnicodeError):self.valid=False
        valid=self.valid and self.last is not None and time.monotonic()-self.last<0.30
        return bool(valid),bool(self.active and valid)
    def close(self):self.ser.close()

class EXGUDP:
    def __init__(self,ip,high,low,port=4210):
        import socket
        if not math.isfinite(high) or not math.isfinite(low) or not 0<=low<high:raise ValueError('Require 0 <= low < high')
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);self.sock.bind(('0.0.0.0',port));self.sock.setblocking(False)
        self.ip=ip;self.high=high;self.low=low;self.seq=None;self.last=None;self.env=0.;self.active=False;self.valid=False
    def read(self):
        for _ in range(100):
            try: data,addr=self.sock.recvfrom(256)
            except BlockingIOError:break
            if addr[0]!=self.ip:continue
            try:
                tag,seq,env,q=data.decode('ascii').strip().split(',');seq=int(seq);env=float(env)
                if tag!='EXG' or q!='1' or not math.isfinite(env) or env<0:raise ValueError()
                if self.seq is not None and seq<=self.seq:raise ValueError()
                self.seq=seq;self.last=time.monotonic();self.env=env;self.valid=True
                if env>=self.high:self.active=True
                elif env<=self.low:self.active=False
            except (ValueError,UnicodeError):self.valid=False
        valid=self.valid and self.last is not None and time.monotonic()-self.last<.30
        return bool(valid),bool(self.active and valid)
    def close(self):self.sock.close()
