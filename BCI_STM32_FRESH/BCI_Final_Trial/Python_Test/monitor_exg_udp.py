"""Bench-only envelope monitor; no control messages sent to STM32."""
import argparse,socket,time
p=argparse.ArgumentParser();p.add_argument('--ip',required=True);p.add_argument('--port',type=int,default=4210);a=p.parse_args()
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.bind(('0.0.0.0',a.port));s.settimeout(1)
try:
    while True:
        try:
            b,addr=s.recvfrom(256)
            if addr[0]==a.ip:print(b.decode('ascii',errors='replace').strip(),flush=True)
        except socket.timeout:print('No fresh packet',flush=True)
except KeyboardInterrupt:pass
finally:s.close()
