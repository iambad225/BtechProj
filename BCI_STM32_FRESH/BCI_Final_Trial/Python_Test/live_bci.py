"""TRIAL3 master GUI. Laptop forwards EEG, renders cues, timestamps events.
All EEG inference and gated keep/veto decisions are performed by STM32.
GUI timestamps estimate sample alignment; physical onset is NOT measured.
"""
import argparse,csv,queue,threading,time,random,hashlib,json
from pathlib import Path
from datetime import datetime
from collections import deque
import numpy as np
import tkinter as tk
from tkinter import ttk
from stm32_link import STM32Link
from exg_interlock import EXGUDP,EXGReceiver
from mi_quality import channel_status
from mi_features import CHANNELS
FS=250
STATES=('LOCKED','CLENCH','SETTLE','READY','MI WINDOW','ERRP WINDOW','REST')
DIR=('·','←','→'); NAMES=('Rest / neutral','Left','Right')
HERE=Path(__file__).resolve().parent
class Worker(threading.Thread):
    def __init__(self,args,events,messages,stop):
        super().__init__(daemon=True);self.a=args;self.events=events;self.messages=messages;self.stop=stop
    def send(self,*x):self.messages.put(x)
    def run(self):
        a=self.a;board=link=exg=None;prepared=started=False;log=None
        trial=0;active=None;go=None;pending=None;waiting=None;state=0;sim=False;target=-1
        token=0;clock=deque();raw=np.empty((0,8),np.float32);healthy=False;ready_at=0;seq=None;last_gate=last_ui=0.;last_rx=time.monotonic()
        def sample_at(t):
            if not clock:raise RuntimeError('No EEG sample clock')
            return int(round((t-min(v for _,v in clock))*FS))
        def record(outcome,**fields):
            nonlocal active
            row=dict(active or {},outcome=outcome,**fields);row.pop("move_index",None);writer.writerow(row);log.flush();self.send('result',row);active=None
        def clear(reason):
            nonlocal active,go,pending,waiting
            if active is not None:record(reason)
            active=go=pending=waiting=None
        try:
            from brainflow.board_shim import BoardShim,BoardIds,BrainFlowInputParams
            b=BoardIds.CYTON_BOARD.value;cfg=BrainFlowInputParams();cfg.serial_port=a.cyton
            if BoardShim.get_sampling_rate(b)!=FS:raise RuntimeError('Expected 250 Hz Cyton')
            rows=BoardShim.get_eeg_channels(b);seqrow=BoardShim.get_package_num_channel(b)
            if len(rows)!=8:raise RuntimeError('Expected 8 channels')
            link=STM32Link(a.stm).open();pwm=link.version();link.reset();link.gate(False,False)
            if pwm!=a.physical:raise RuntimeError('Firmware PWM flag and --physical do not match; use PWM=0 for virtual tests')
            if a.mode=='combined':
                mid=link.mi_id()
                if mid=='UNTRAINED':raise RuntimeError('Train/export MI, reinstall, rebuild and flash first')
                if a.mi_joblib:expected=hashlib.sha256(Path(a.mi_joblib).read_bytes()).hexdigest()[:16]
                else:
                    base=HERE/'models';run=base/(base/'latest.txt').read_text().strip();expected=json.loads((run/'manifest.json').read_text())['model_id']
                if mid!=expected:raise RuntimeError(f'MI model mismatch: flashed {mid}, expected {expected}')
            if a.exg_ip:exg=EXGUDP(a.exg_ip,a.high,a.low,a.udp_port)
            elif a.exg_serial:exg=EXGReceiver(a.exg_serial,a.high,a.low)
            logpath=HERE/('trial_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv');log=logpath.open('w',newline='')
            writer=csv.DictWriter(log,fieldnames=['trial','target','go_sample','mi_end','mi','mi_confidence','mi_ms','previous','command','event_sample','event_source','errp','p_error','errp_ms','final','outcome']);writer.writeheader();log.flush()
            board=BoardShim(b,cfg);board.prepare_session();prepared=True;board.start_stream(45000);started=True;last_rx=time.monotonic()
            self.send('status','Connected. Wait for 750 samples, then relax/clench/release once. Log: '+logpath.name)
            while not self.stop.is_set():
                now=time.monotonic()
                while True:
                    try:msg=self.events.get_nowait()
                    except queue.Empty:break
                    if msg[0]=='sim':sim=bool(msg[1]);continue
                    if msg[0]=='stop':
                        sim=False;link.gate(False,False);state=0;clear('manual_stop');self.send('locked');continue
                    if msg[0]=='standalone':
                        if a.mode!='errp' or pending is not None:continue
                        trial+=1;_,t,tgt,d=msg;active={'trial':trial,'target':tgt,'command':d};g=sample_at(t);active.update(event_sample=g,event_source='GUI_estimate');pending=g;continue
                    if msg[0]=='shown' and waiting and msg[1]==waiting[0]:
                        _,_,kind,t=msg
                        if kind!=waiting[1]:raise RuntimeError('Unexpected cue acknowledgement')
                        waiting=None;g=sample_at(t)
                        if kind=='go':
                            g=max(ready_at,g);link.go(g);state=4;go=g;active.update(go_sample=g,mi_end=g+500);self.send('phase',4)
                        else:
                            g=max(active['move_index'],g);pending=g;active.pop('move_index');active.update(event_sample=g,event_source='GUI_estimate');self.send('phase',5)
                block=board.get_board_data()
                if block.size and block.shape[1]:
                    arrival=time.perf_counter();x=np.asarray(block[rows,:].T,dtype=np.float32)
                    for v in np.rint(block[seqrow,:]).astype(int)&255:
                        if seq is not None and v!=(seq+1)%256:raise RuntimeError(f'Cyton packet gap: {seq} -> {v}; reconnect')
                        seq=v
                    if not np.isfinite(x).all():raise RuntimeError('Nonfinite EEG')
                    if len(x)>250:raise RuntimeError('EEG backlog >1 s; benchmark processing and USB')
                    clock.append((arrival,arrival-(link.index+len(x)-1)/FS))
                    while clock and clock[0][0]<arrival-5:clock.popleft()
                    raw=np.vstack((raw,x))[-250:];link.stream(x);last_rx=time.monotonic()
                    if len(raw)>=250:
                        flags=channel_status(raw);healthy=all(f=='ok' for f in flags)
                elif now-last_rx>1.:raise RuntimeError('Cyton stream stalled')
                now=time.monotonic()
                if now-last_gate>=.10:
                    valid,clench=exg.read() if exg else (bool(a.simulate_exg),sim)
                    if a.mode=='errp':valid=clench=False
                    s=link.gate(valid and healthy and now-last_rx<.5,clench);last_gate=now
                    new=s['STATE'];self.send('gate',new,s['DIR'],valid and healthy,clench)
                    if len(raw)>=250:self.send('quality',' '.join(f'{n}:{f}' for n,f in zip(CHANNELS,flags)))
                    if a.mode=='combined':
                        if new==0 and state!=0:
                            clear('interlock_or_timeout');self.send('locked')
                        if new==3 and state!=3:ready_at=link.index
                        state=new
                if waiting and now-waiting[2]>1.5:raise RuntimeError('GUI cue acknowledgement timeout')
                if a.mode=='combined' and state==3 and waiting is None and active is None:
                    trial+=1;target=-1 if a.free_choice else random.choice((1,2));active={'trial':trial,'target':target};token+=1;waiting=(token,'go',now);self.send('cue',token,target)
                if a.mode=='combined' and state==4 and go is not None and link.index>=go+500:
                    before=link.status()['DIR'];s=link.mi(control=True);reply_time=time.perf_counter();state=s['STATE'];go=None
                    k=s['MI'];active.update(mi=k,mi_confidence=s[f'P{k}']/1e6,mi_ms=s['MS'],previous=before,command=s['DIR']);self.send('mi',s)
                    if s['ACCEPT']:
                        if state!=5:raise RuntimeError('Invalid accepted MI state')
                        active['move_index']=s['MOVE'];token+=1
                        if a.physical:
                            # Estimate command-time sample from USB reply; true shaft onset requires a sensor.
                            pending=max(s['MOVE'],sample_at(reply_time));active.pop('move_index');active.update(event_sample=pending,event_source='command_proxy');self.send('observe')
                        else:
                            waiting=(token,'feedback',time.monotonic());self.send('feedback',token,s['DIR'])
                    elif state==6:record('no_motion',final=s['DIR'])
                    else:raise RuntimeError('MI trial ended unexpectedly')
                if pending is not None and link.index>=pending+200:
                    s=link.event(pending);pending=None
                    if a.mode=='combined' and s['STATE']!=6:raise RuntimeError('ErrP decision not accepted by controller')
                    state=s['STATE'];active.update(errp=s['PRED'],p_error=s['PPM']/1e6,errp_ms=s['MS']);record('veto' if s['PRED'] else 'keep',final=s['DIR']);self.send('decision',s,a.mode)
                if now-last_ui>.25:self.send('samples',link.index);last_ui=now
                time.sleep(.008)
        except Exception as e:
            self.send('status','STOPPED: '+str(e))
            if active and log:
                try:clear('aborted_fault')
                except Exception:pass
        finally:
            if active and log:
                try:clear('disconnected')
                except Exception:pass
            if link:
                try:link.gate(False,False)
                except Exception:pass
                link.close()
            if exg:exg.close()
            if started:
                try:board.stop_stream()
                except Exception:pass
            if prepared:
                try:board.release_session()
                except Exception:pass
            if log:log.close()
            self.send('done')
class App:
    def __init__(self,root,a):
        self.root=root;self.a=a;self.q=queue.Queue();self.e=queue.Queue();self.stop=threading.Event();self.worker=None;self.ready=False;self.target=0;self.busy=False
        root.title('BCI FINAL | '+a.mode.upper()+(' | PHYSICAL' if a.physical else ' | VIRTUAL'));root.geometry('840x590');root.minsize(650,480)
        self.status=tk.StringVar(value='Disconnected');self.count=tk.StringVar(value='EEG samples: 0');self.gate=tk.StringVar(value='LOCKED');self.result=tk.StringVar(value='No prediction');self.cue=tk.StringVar(value='Connect to start');self.position=tk.StringVar(value='Position: neutral');self.quality=tk.StringVar(value='EEG quality: warming up')
        bar=ttk.Frame(root,padding=10);bar.pack(fill='x')
        for name,fn in [('Connect',self.connect),('Stop session',self.stop_session),('Disconnect',self.disconnect)]:ttk.Button(bar,text=name,command=fn).pack(side='left',padx=4)
        if a.mode=='errp':ttk.Button(bar,text='New target',command=self.new_target).pack(side='left')
        for v in (self.status,self.count,self.gate,self.position,self.quality):ttk.Label(root,textvariable=v,wraplength=800,padding=4).pack(anchor='w')
        self.panel=tk.Label(root,textvariable=self.cue,font=('Segoe UI Symbol',38,'bold'),bg='#152338',fg='white',height=3,wraplength=760);self.panel.pack(fill='both',expand=True,padx=14,pady=8)
        ttk.Label(root,textvariable=self.result,wraplength=790,padding=8).pack(anchor='w')
        if a.mode=='errp':
            ttk.Label(root,text='Choose target, press matching arrow key; 30% intentionally wrong display outcomes.',padding=8,wraplength=780).pack();root.bind('<Left>',lambda _:self.key(1));root.bind('<Right>',lambda _:self.key(2))
        elif a.simulate_exg:
            btn=ttk.Button(root,text='SIMULATED CLENCH — hold 0.5 s then release');btn.pack(pady=6);btn.bind('<ButtonPress-1>',lambda _:self.e.put(('sim',True)));btn.bind('<ButtonRelease-1>',lambda _:self.e.put(('sim',False)))
        ttk.Label(root,text='One clench starts loop. Second clench or Stop locks it. Relax during feedback/rest.',padding=5,wraplength=790).pack()
        root.after(20,self.poll);root.protocol('WM_DELETE_WINDOW',self.close)
    def connect(self):
        if self.worker and self.worker.is_alive():return
        self.e=queue.Queue();self.q=queue.Queue();self.stop=threading.Event();self.ready=self.busy=False;self.target=0;self.worker=Worker(self.a,self.e,self.q,self.stop);self.worker.start();self.status.set('Connecting...');self.cue.set('LOCKED')
    def stop_session(self):self.e.put(('stop',));self.target=0;self.busy=False;self.cue.set('LOCKED')
    def disconnect(self):self.ready=False;self.stop.set()
    def new_target(self):
        if self.ready and not self.busy:self.target=random.choice((1,2));self.cue.set('TARGET '+DIR[self.target])
    def key(self,k):
        if not self.ready or self.busy or k!=self.target:return
        self.busy=True;d=3-k if random.random()<.30 else k;self.cue.set(DIR[d]);self.root.update_idletasks();self.e.put(('standalone',time.perf_counter(),k,d));self.target=0
    def display(self,token,kind,text):
        self.cue.set(text);self.root.update_idletasks()
        if kind=='go':self.root.bell()
        self.e.put(('shown',token,kind,time.perf_counter()))
    def poll(self):
        for _ in range(100):
            try:m=self.q.get_nowait()
            except queue.Empty:break
            kind=m[0]
            if kind=='status':self.status.set(m[1])
            elif kind=='quality':self.quality.set('EEG quality: '+m[1])
            elif kind=='samples':self.ready=m[1]>=750;self.count.set(f'EEG samples received by STM32: {m[1]:,}')
            elif kind=='gate':
                _,s,d,v,c=m;self.gate.set(f'{STATES[s]} | EXG {"SIM" if self.a.simulate_exg else "receiver"}: {"valid" if v else "invalid"} | clench={int(c)}');self.position.set('Position: '+NAMES[d])
                if self.a.mode=='combined' and s in (0,1,2,6):self.cue.set({0:'LOCKED — relax, then clench',1:'Release clench',2:'Settling — relax',6:'REST — relax'}[s])
            elif kind=='cue':self.display(m[1],'go','GO — '+(DIR[m[2]] if m[2] in (1,2) else 'choose direction'))
            elif kind=='feedback':self.display(m[1],'feedback',DIR[m[2]])
            elif kind=='observe':self.cue.set('Observe actuator')
            elif kind=='mi':
                s=m[1];k=s["MI"];confidence=s[f"P{k}"]/1e6;self.result.set(f'MI: {NAMES[k]} | p={confidence:.2f} | MCU {s["MS"]} ms')
            elif kind=='decision':
                s,mode=m[1:];self.result.set(f'ErrP: {"VETO / return" if s["PRED"] else "KEEP"} | p(error)={s["PPM"]/1e6:.3f} | MCU {s["MS"]} ms');self.busy=False;self.cue.set('REST — relax' if mode=='combined' else 'Choose next target');self.position.set('Position: '+NAMES[s['DIR']])
            elif kind=='result' and m[1].get('outcome')=='no_motion':self.cue.set('REST — no movement')
            elif kind=='locked':self.cue.set('LOCKED');self.busy=False
            elif kind=='done':self.ready=self.busy=False;self.cue.set('DISCONNECTED / LOCKED')
        self.root.after(20,self.poll)
    def close(self):
        self.stop.set()
        if self.worker and self.worker.is_alive():self.root.after(50,self.close)
        else:self.root.destroy()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['errp','combined'],default='combined');p.add_argument('--cyton',default='COM7');p.add_argument('--stm',default='COM9');p.add_argument('--exg-ip');p.add_argument('--exg-serial');p.add_argument('--udp-port',type=int,default=4210);p.add_argument('--high',type=float);p.add_argument('--low',type=float);p.add_argument('--simulate-exg',action='store_true');p.add_argument('--mi-joblib');p.add_argument('--physical',action='store_true');p.add_argument('--free-choice',action='store_true');a=p.parse_args()
    if sum(bool(x) for x in (a.exg_ip,a.exg_serial,a.simulate_exg))>1:p.error('Choose one EXG source')
    if a.mode=='combined' and not (a.exg_ip or a.exg_serial or a.simulate_exg):p.error('Choose an EXG source or --simulate-exg')
    if (a.exg_ip or a.exg_serial) and (a.high is None or a.low is None or not 0<=a.low<a.high):p.error('Calibrated --low and --high required')
    if a.physical and (a.mode!='combined' or a.simulate_exg):p.error('Physical output requires combined mode and reviewed real EXG source; keep PWM=0 for simulation')
    root=tk.Tk();App(root,a);root.mainloop()
