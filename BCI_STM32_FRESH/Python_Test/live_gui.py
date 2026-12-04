"""Standalone ErrP live demo: Cyton COM7 -> PC features -> STM32 native USB CDC.
Button presses create approximate event timestamps: demo only, NOT rigorous
real-time stimulus synchronization or a clinical accuracy measurement.
"""
from __future__ import annotations
import argparse
import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque
import time
import numpy as np
from model_features import CausalFilter, feature_from_filtered_epoch, pc_probability
from stm32_link import STM32Link

FS = 250
class App:
    def __init__(self, root, cyton_port, stm32_port):
        self.root = root
        self.root.title('Standalone Cyton -> STM32 ErrP')
        self.cyton_port, self.stm32_port = cyton_port, stm32_port
        self.status = tk.StringVar(value='Disconnected: click Start')
        self.result = tk.StringVar(value='No event yet')
        self.sample_status = tk.StringVar(value='0 samples')
        ttk.Label(root, text='OpenBCI ErrP: Correct vs Error', font=('Arial',16,'bold')).pack(padx=15,pady=10)
        ttk.Label(root, text=f'Cyton={cyton_port}  |  STM32 native CDC={stm32_port}').pack()
        ttk.Label(root, textvariable=self.status, wraplength=680).pack(pady=8)
        ttk.Label(root, textvariable=self.sample_status).pack()
        ttk.Label(root, textvariable=self.result, font=('Arial',14)).pack(pady=15)
        buttons = ttk.Frame(root); buttons.pack(pady=8)
        ttk.Button(buttons, text='Start devices', command=self.start).grid(row=0,column=0,padx=6)
        ttk.Button(buttons, text='STOP', command=self.stop).grid(row=0,column=1,padx=6)
        ttk.Button(buttons, text='Show correct feedback', command=lambda:self.event('CORRECT')).grid(row=1,column=0,padx=6,pady=8)
        ttk.Button(buttons, text='Show incorrect feedback', command=lambda:self.event('ERROR')).grid(row=1,column=1,padx=6,pady=8)
        ttk.Label(root, text='Demo event timing is approximate. Test without electrodes first.\nNo motors or UGV actuation.', foreground='gray').pack(pady=10)
        self.board = None; self.link = None; self.running = False
        self.samples = deque(maxlen=2500)
        self.total = 0; self.pending = []
        self.filt = CausalFilter()
        self.root.protocol('WM_DELETE_WINDOW',self.close)
    def start(self):
        if self.running: return
        try:
            from brainflow.board_shim import BoardShim, BoardIds, BrainFlowInputParams
            p = BrainFlowInputParams(); p.serial_port = self.cyton_port
            self.boardid = BoardIds.CYTON_BOARD.value
            self.eegrows = BoardShim.get_eeg_channels(self.boardid)
            if len(self.eegrows) != 8: raise ValueError('Expected 8 EEG channels')
            self.link = STM32Link(self.stm32_port).open()
            self.board = BoardShim(self.boardid,p)
            self.board.prepare_session(); self.board.start_stream()
            self.filt = CausalFilter()
            self.samples.clear(); self.total = 0; self.pending.clear()
            self.running = True; self.status.set('Streaming EEG. Trigger feedback event after 2s of data.')
            self.root.after(40,self.tick)
        except Exception as e:
            self.stop()
            messagebox.showerror('Connection failed',str(e))
    def stop(self):
        self.running = False
        if self.board is not None:
            try: self.board.stop_stream(); self.board.release_session()
            except Exception: pass
        self.board = None
        if self.link is not None:
            self.link.close(); self.link = None
        self.status.set('Stopped')
    def event(self, name):
        if not self.running or self.total < 100:
            self.status.set('Start Cyton stream and collect at least 0.4 s first')
            return
        # Time of GUI button press approximated to next received Cyton sample.
        self.pending.append((self.total, name))
        self.result.set(f'{name} shown: collecting -0.2 to +0.8 s EEG epoch...')
    def tick(self):
        if not self.running:return
        try:
            raw = self.board.get_board_data()
            if raw.size:
                batch = raw[self.eegrows,:].T
                clean = self.filt.process(batch)
                self.samples.extend(clean)
                self.total += len(clean)
                self.sample_status.set(f'{self.total} EEG samples received | latest chunk {len(clean)}')
            ready = [x for x in self.pending if self.total >= x[0]+200]
            self.pending = [x for x in self.pending if x not in ready]
            for at, name in ready:
                first = at-50
                begin = self.total-len(self.samples)
                if first < begin:
                    self.result.set('Lost window: ring buffer overflow')
                    continue
                sig = np.asarray(self.samples)
                a = first-begin
                epoch = sig[a:a+250]
                if epoch.shape != (250,8):
                    self.result.set(f'Incomplete epoch {epoch.shape}')
                    continue
                feat = feature_from_filtered_epoch(epoch)
                pc = pc_probability(feat)
                label, mcu = self.link.predict(feat)
                delta = abs(pc-mcu)
                if delta > 0.005:
                    raise RuntimeError(f'Model mismatch: Python={pc:.6f} MCU={mcu:.6f}')
                self.result.set(f'Feedback shown: {name} | STM32: {"ERROR" if label else "CORRECT"} | P(error)={mcu:.3f} | parity OK')
        except Exception as e:
            self.stop()
            messagebox.showerror('Stopped on error',str(e))
            return
        self.root.after(40,self.tick)
    def close(self):
        self.stop(); self.root.destroy()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cyton', default='COM7')
    ap.add_argument('--stm32', required=True, help='New native USB CDC COM port, NOT COM8')
    args=ap.parse_args()
    root=tk.Tk(); root.geometry('750x285')
    App(root,args.cyton,args.stm32)
    root.mainloop()
