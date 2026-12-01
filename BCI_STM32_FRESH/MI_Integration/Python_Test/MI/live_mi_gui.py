"""Standalone live MI calibration and inference GUI; no CSV or ErrP model required."""
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk,messagebox
import threading,queue,time,json,random,hashlib
import numpy as np
import joblib
from mi_features import FS,WIN,STEP,CHANNELS,CLASSES,StreamFilter
from mi_quality import channel_status
from mi_train import train,MODELS
from mi_stm32_link import MILink

HERE=Path(__file__).resolve().parent
PREP=2*FS; CUE=5*FS; DISCARD=FS

class App:
    def __init__(self,root):
        self.root=root; root.title('Live MI | Cyton → PC / STM32F407'); root.geometry('1000x730'); root.minsize(800,650)
        self.board=None; self.rows=None; self.mode='idle'; self.filt=StreamFilter(); self.total=0; self.last_rx=0
        self.raw=np.empty((0,8)); self.buf=np.empty((0,8)); self.next_at=WIN; self.generation=0
        self.run=None; self.report=None; self.bundle=None; self.q=queue.Queue(); self.jobs=queue.Queue(maxsize=1); self.busy=False
        self.cal_windows=[]; self.cal_y=[]; self.cal_groups=[]; self.cal_file=None; self.phase=''; self.nphase=0; self.trial_raw=[]; self.trial_filt=[]
        self.training=False; self.closing=False; self.link=None; self.worker_stop=False
        self.port=tk.StringVar(value='COM7'); self.mcu=tk.StringVar(value='COM9'); self.reps=tk.StringVar(value='12'); self.backend=tk.StringVar(value='PC'); self.model=tk.StringVar(); self.status=tk.StringVar(value='Disconnected'); self.samples=tk.StringVar(value='EEG samples: 0'); self.quality=tk.StringVar(value='Signal quality: —'); self.info=tk.StringVar(value='No trained model. Record calibration first.'); self.result=tk.StringVar(value='No prediction'); self.parity=tk.StringVar(value=''); self.cue=tk.StringVar(value='Connect Cyton to start'); self.progress=tk.StringVar(value=''); self.scores=[tk.DoubleVar(value=0) for _ in range(3)]
        top=ttk.Frame(root,padding=10); top.pack(fill='x')
        for label,var in [('Cyton port',self.port),('STM32 port',self.mcu),('Trials/class',self.reps)]:
            ttk.Label(top,text=label).pack(side='left'); ttk.Entry(top,textvariable=var,width=7).pack(side='left',padx=(4,12))
        ttk.Button(top,text='Connect Cyton',command=self.connect).pack(side='left',padx=4); ttk.Button(top,text='Disconnect',command=self.disconnect).pack(side='left',padx=4)
        ttk.Label(root,textvariable=self.status,padding=(10,2)).pack(anchor='w'); ttk.Label(root,textvariable=self.samples,padding=(10,2)).pack(anchor='w'); ttk.Label(root,textvariable=self.quality,padding=(10,2)).pack(anchor='w')
        controls=ttk.Frame(root,padding=10); controls.pack(fill='x')
        ttk.Button(controls,text='1. Record calibration',command=self.calibrate).pack(side='left',padx=3)
        ttk.Button(controls,text='2. Train / compare',command=self.start_train).pack(side='left',padx=3)
        ttk.Button(controls,text='Load latest models',command=self.load_latest).pack(side='left',padx=3)
        ttk.Button(controls,text='Stop',command=self.stop).pack(side='right',padx=3)
        ttk.Label(root,textvariable=self.progress,wraplength=950,padding=(10,3)).pack(anchor='w')
        self.panel=tk.Label(root,textvariable=self.cue,font=('Segoe UI',25,'bold'),bg='#152338',fg='white',height=3,wraplength=900); self.panel.pack(fill='x',padx=12,pady=5)
        live=ttk.Frame(root,padding=8); live.pack(fill='x'); ttk.Label(live,text='Inference:').pack(side='left')
        ttk.Combobox(live,textvariable=self.backend,values=('PC','STM32'),state='readonly',width=8).pack(side='left',padx=5)
        self.chooser=ttk.Combobox(live,textvariable=self.model,state='readonly',width=21); self.chooser.pack(side='left',padx=5)
        ttk.Button(live,text='3. Start live predictions',command=self.start_live).pack(side='left',padx=5)
        ttk.Label(root,textvariable=self.info,wraplength=950,padding=(10,2)).pack(anchor='w'); ttk.Label(root,textvariable=self.result,font=('Segoe UI',20,'bold'),padding=(10,2)).pack(anchor='w')
        for i,name in enumerate(CLASSES):
            r=ttk.Frame(root,padding=(10,1)); r.pack(fill='x'); ttk.Label(r,text=name,width=13).pack(side='left'); ttk.Progressbar(r,variable=self.scores[i],maximum=1).pack(side='left',fill='x',expand=True); lab=ttk.Label(r,width=9); lab.pack(side='left'); self.scores[i].trace_add('write',lambda *a,j=i,l=lab:l.configure(text=f'{self.scores[j].get():.1%}'))
        ttk.Label(root,textvariable=self.parity,padding=(10,2)).pack(anchor='w')
        frame=ttk.Frame(root,padding=8); frame.pack(fill='both',expand=True)
        cols=('model','balanced','accuracy','f1','trial','mcu'); self.table=ttk.Treeview(frame,columns=cols,show='headings',height=7)
        for c,title,w in zip(cols,('Model','Balanced acc.','Accuracy','Macro F1','Trial bal. acc.','C export'),(180,110,100,100,120,80)):
            self.table.heading(c,text=title); self.table.column(c,width=w,anchor='center')
        sb=ttk.Scrollbar(frame,orient='vertical',command=self.table.yview); self.table.configure(yscrollcommand=sb.set); self.table.pack(side='left',fill='both',expand=True); sb.pack(side='right',fill='y')
        root.protocol('WM_DELETE_WINDOW',self.close); threading.Thread(target=self.infer_worker,daemon=True).start(); root.after(30,self.tick)
        if (MODELS/'latest.txt').exists(): self.load_latest()
    def connect(self):
        if self.board is not None: return
        if self.training: return
        board=None
        try:
            from brainflow.board_shim import BoardShim,BrainFlowInputParams,BoardIds
            p=BrainFlowInputParams(); p.serial_port=self.port.get().strip(); bid=BoardIds.CYTON_BOARD.value
            if BoardShim.get_sampling_rate(bid)!=FS: raise RuntimeError('Expected 250 Hz Cyton')
            board=BoardShim(bid,p); self.rows=BoardShim.get_eeg_channels(bid)
            if len(self.rows)!=8: raise RuntimeError('Expected 8 EEG channels')
            board.prepare_session(); board.start_stream(45000); self.board=board
            self.filt=StreamFilter(); self.total=0; self.raw=np.empty((0,8)); self.buf=np.empty((0,8)); self.last_rx=time.monotonic(); self.status.set('Cyton streaming. Wait for stable signal.'); self.cue.set('Ready for calibration or live MI')
        except Exception as e:
            if board is not None:
                try: board.release_session()
                except Exception: pass
            messagebox.showerror('Cyton connection',str(e))
    def disconnect(self):
        self.stop(); b=self.board; self.board=None
        if b is not None:
            try: b.stop_stream()
            except Exception: pass
            try: b.release_session()
            except Exception: pass
        self.status.set('Disconnected'); self.cue.set('Connect Cyton to start')
    def stop(self):
        if self.mode=='cal': self.progress.set('Calibration stopped; incomplete run not saved.')
        self.mode='idle'; self.generation+=1; self.busy=False; self.result.set('No prediction'); self.parity.set(''); self.cue.set('Stopped')
        for s in self.scores:s.set(0)
        # Worker owns the serial port. It closes it when generation changes or on next request.
    def calibrate(self):
        if self.board is None or self.total<3*FS: return messagebox.showinfo('Calibration','Connect Cyton and collect at least 3 seconds first.')
        if self.training: return
        try: n=int(self.reps.get()); assert 6<=n<=100
        except Exception: return messagebox.showerror('Trials','Choose 6–100 trials per class; 12+ recommended.')
        self.stop(); self.mode='cal'; self.cal_windows=[]; self.cal_y=[]; self.cal_groups=[]; self.cal_file=None; self.schedule=[]; prev=None
        rng=random.Random()
        for _ in range(n):
            block=[0,1,2]; rng.shuffle(block)
            while block[0]==prev: rng.shuffle(block)
            self.schedule.extend(block); prev=block[-1]
        self.trial=0; self.rejected=0; self.begin_prep()
    def begin_prep(self):
        self.phase='prep'; self.nphase=0; self.cue.set('Get ready • Relax • Keep eyes open'); self.progress.set(f'Trial {self.trial+1}/{len(self.schedule)} | Rejected {self.rejected}'); self.root.update_idletasks()
    def begin_cue(self):
        self.phase='cue'; self.nphase=0; self.trial_raw=[]; self.trial_filt=[]; c=self.schedule[self.trial]
        self.cue.set(('REST — relax, no imagery','← LEFT — imagine moving left wrist','RIGHT → — imagine moving right wrist')[c]); self.root.update_idletasks()
    def finish_trial(self):
        raw=np.vstack(self.trial_raw)[:CUE]; filt=np.vstack(self.trial_filt)[:CUE]; flags=channel_status(raw)
        if len(raw)!=CUE or any(s in ('railed','flat','near') for s in flags) or not np.isfinite(raw).all(): self.rejected+=1
        else:
            for j in range(DISCARD,CUE-WIN+1,STEP):
                self.cal_windows.append(filt[j:j+WIN].astype(np.float32)); self.cal_y.append(self.schedule[self.trial]); self.cal_groups.append(self.trial)
        self.trial+=1
        if self.trial<len(self.schedule): self.begin_prep(); return
        self.mode='idle'; self.cue.set('Calibration complete'); counts=[len(set(g for y,g in zip(self.cal_y,self.cal_groups) if y==i)) for i in range(3)]
        if min(counts)<6: self.progress.set(f'Usable trials {counts}. Need ≥6 each. Recheck electrodes and repeat.'); return
        d=HERE/'calibration'; d.mkdir(exist_ok=True); self.cal_file=d/(datetime.now().strftime('mi_%Y%m%d_%H%M%S_%f')+'.npz')
        np.savez_compressed(self.cal_file,format='mi-cal-v1',windows=np.stack(self.cal_windows),labels=self.cal_y,groups=self.cal_groups,channels=CHANNELS,fs=FS,win=WIN,step=STEP)
        self.progress.set(f'Calibration saved: {self.cal_file.name} | usable Rest/Left/Right {counts}; rejected {self.rejected}. Click Train / compare.')
    def start_train(self):
        if self.training or self.mode=='cal': return
        if self.cal_file is None:
            files=sorted((HERE/'calibration').glob('mi_*.npz'))
            if not files:return messagebox.showinfo('Training','Record fresh calibration first.')
            self.cal_file=files[-1]
        self.stop(); self.training=True; self.cue.set('Training on fresh calibration…'); path=self.cal_file
        def work():
            try: run,report=train(path,lambda s:self.q.put(('progress',s))); self.q.put(('trained',run,report))
            except Exception as e: self.q.put(('train_error',str(e)))
        threading.Thread(target=work,daemon=True).start()
    def load_latest(self):
        if self.training or self.mode=='cal': return
        self.stop()
        try:
            self.run=MODELS/(MODELS/'latest.txt').read_text().strip(); self.report=json.loads((self.run/'manifest.json').read_text()); names=[r['name'] for r in self.report['ranking']]; self.chooser['values']=names; self.model.set(self.report['best_pc']); self.table.delete(*self.table.get_children())
            for r in self.report['ranking']: self.table.insert('', 'end',values=(r['name'],f"{r['balanced_accuracy']:.1%}",f"{r['accuracy']:.1%}",f"{r['macro_f1']:.3f}",f"{r['trial_balanced_accuracy']:.1%}",'Yes' if r['deployable'] else 'PC only'))
            self.info.set(f"Best PC: {self.report['best_pc']} | STM32 export: {self.report['best_mcu']} | Model ID: {self.report['model_id']}"); self.cue.set('Model ready • Select backend and start live')
        except Exception as e: self.report=None; messagebox.showerror('Models',str(e))
    def start_live(self):
        if self.training or self.mode=='cal': return
        if self.board is None or self.total<3*FS:return messagebox.showinfo('Live','Connect Cyton and collect at least 3 seconds.')
        if self.report is None:return messagebox.showinfo('Live','Record/train or load existing models first.')
        self.stop(); backend=self.backend.get(); name=self.report['best_mcu'] if backend=='STM32' else self.model.get(); self.model.set(name)
        try:
            model_path=self.run/f'{name}.joblib'
            if backend=='STM32' and hashlib.sha256(model_path.read_bytes()).hexdigest()[:16]!=self.report['model_id']: raise ValueError('Model file changed; export and flash the matching model')
            bundle=joblib.load(model_path)
            if bundle['format']!='mi-model-v1' or tuple(bundle['channels'])!=CHANNELS or bundle['fs']!=FS or bundle['win']!=WIN or bundle['step']!=STEP: raise ValueError('Incompatible model')
        except Exception as e:return messagebox.showerror('Load',str(e))
        self.bundle=bundle; self.live_backend=backend; self.live_port=self.mcu.get().strip(); self.live_id=self.report['model_id']; self.mode='live'; self.next_at=self.total+WIN; self.cue.set('LIVE MI • Imagine left/right wrist movement, or relax'); self.status.set(f'Live: {backend} / {name}')
    def infer_worker(self):
        link=None; key=None
        try:
            while not self.worker_stop:
                try: job=self.jobs.get(timeout=.2)
                except queue.Empty:
                    if link is not None and key[0]!=self.generation: link.close(); link=None; key=None
                    continue
                gen,bundle,backend,port,mid,epoch=job
                if gen!=self.generation: continue
                try:
                    x=bundle['transform'].window(epoch); pc=bundle['classifier'].predict_proba(x[None])[0]; k=int(pc.argmax()); delta=None; ms=None
                    if backend=='STM32':
                        if key!=(gen,port,mid) or link is None:
                            if link is not None: link.close()
                            link=MILink(port,mid).open(); key=(gen,port,mid)
                        start=time.perf_counter(); k,p=link.predict(x); ms=1000*(time.perf_counter()-start); delta=float(np.max(abs(pc-p)))
                    else:
                        if link is not None: link.close(); link=None; key=None
                        p=pc
                    self.q.put(('prediction',gen,k,p,delta,ms,backend))
                except Exception as e:
                    if link is not None: link.close(); link=None; key=None
                    self.q.put(('infer_error',gen,str(e)))
        finally:
            if link is not None: link.close()
    def receive(self):
        data=self.board.get_board_data()
        if not data.size:
            if time.monotonic()-self.last_rx>2 and self.mode in ('cal','live'):
                self.stop(); self.status.set('EEG stream stalled. Reconnect and retry.')
            return
        now=time.monotonic(); x=data[self.rows,:].T
        if now-self.last_rx>2 and self.total:
            if self.mode in ('cal','live'): self.stop(); self.status.set('Stream interrupted; restart trial/live.')
            self.filt=StreamFilter(); self.raw=np.empty((0,8)); self.buf=np.empty((0,8))
        self.last_rx=now; y=self.filt.process(x); self.total+=len(x); self.raw=np.vstack((self.raw,x))[-WIN:]; self.buf=np.vstack((self.buf,y))[-WIN:]; self.samples.set(f'EEG samples: {self.total:,} | {FS} Hz')
        flags=channel_status(self.raw) if len(self.raw)>=FS else []
        self.quality.set('Signal quality: '+('  '.join(f'{n}:{s}' for n,s in zip(CHANNELS,flags)) if flags else 'warming up'))
        if self.mode=='cal':
            if self.phase=='prep':
                self.nphase+=len(x)
                if self.nphase>=PREP:self.begin_cue()
            elif self.phase=='cue':
                # Consume only the samples belonging to this cue. Any overflow is discarded from training.
                take=min(CUE-self.nphase,len(x)); self.trial_raw.append(x[:take]); self.trial_filt.append(y[:take]); self.nphase+=take
                if self.nphase>=CUE:self.finish_trial()
        elif self.mode=='live' and self.total>=self.next_at and len(self.buf)==WIN:
            while self.next_at<=self.total:self.next_at+=STEP
            if not flags or any(s!='ok' for s in flags):
                self.result.set('Signal quality poor — no valid decision'); self.parity.set(''); self.generation+=1; self.busy=False
                for s in self.scores:s.set(0)
                return
            if not self.busy:
                try:self.jobs.put_nowait((self.generation,self.bundle,self.live_backend,self.live_port,self.live_id,self.buf.copy())); self.busy=True
                except queue.Full:pass
    def tick(self):
        if self.closing:return
        if self.board is not None:
            try:self.receive()
            except Exception as e:self.disconnect(); self.status.set(f'Acquisition error: {e}')
        while True:
            try: m=self.q.get_nowait()
            except queue.Empty:break
            if m[0]=='progress':self.progress.set(m[1])
            elif m[0]=='trained': self.training=False; self.load_latest(); self.progress.set(f'Models saved: {m[1]}')
            elif m[0]=='train_error': self.training=False; self.cue.set('Training failed'); messagebox.showerror('Training',m[1])
            elif m[0]=='prediction' and m[1]==self.generation and self.mode=='live':
                _,_,k,p,delta,ms,backend=m; self.busy=False; self.result.set(f'{backend}: {CLASSES[k]} ({p[k]:.1%})')
                for s,v in zip(self.scores,p):s.set(float(v))
                self.parity.set(f'PC–MCU max Δ: {delta:.3g} | USB + MCU round trip: {ms:.1f} ms' if delta is not None else 'PC inference only — no STM32 claim')
            elif m[0]=='infer_error' and m[1]==self.generation: self.stop(); self.status.set('Inference stopped'); messagebox.showerror('Inference',m[2])
        self.root.after(30,self.tick)
    def close(self):
        if self.training and not messagebox.askyesno('Training running','Exit? The incomplete training run may be lost.'):return
        self.closing=True; self.disconnect(); self.worker_stop=True; self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
