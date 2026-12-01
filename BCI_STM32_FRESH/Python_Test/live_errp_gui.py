"""Standalone event-locked ErrP experiment: OpenBCI Cyton -> PC features -> STM32 USB CDC.

Run beside model_features.py, stm32_link.py, errp_model.npz.
This is an initial integration experiment, not a clinically valid or timing-calibrated test.
"""
from __future__ import annotations

import csv
import queue
import random
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import messagebox, ttk

from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
from model_features import CausalFilter, feature_from_filtered_epoch, pc_probability
from stm32_link import STM32Link

FS = 250
N_CHANNELS = 8
EPOCH_START = -0.2
EPOCH_SAMPLES = 250
OUTCOME_INTERVAL_MS = 3200
OUTCOME_VISIBLE_MS = 1000
ERROR_PROBABILITY = 0.30
HERE = Path(__file__).resolve().parent


class AcquisitionWorker(threading.Thread):
    def __init__(self, cyton_port, stm_port, event_queue, gui_queue, stop_flag):
        super().__init__(daemon=True)
        self.cyton_port = cyton_port
        self.stm_port = stm_port
        self.event_queue = event_queue
        self.gui_queue = gui_queue
        self.stop_flag = stop_flag

    def report(self, kind, *args):
        self.gui_queue.put((kind, *args))

    def run(self):
        params = BrainFlowInputParams()
        params.serial_port = self.cyton_port
        board = BoardShim(BoardIds.CYTON_BOARD.value, params)
        stm = STM32Link(self.stm_port)
        prepared = False
        streaming = False
        try:
            self.report('status', f'Connecting Cyton {self.cyton_port} ...')
            board.prepare_session()
            prepared = True
            board.start_stream(45000)
            streaming = True
            self.report('status', f'Connecting STM32 {self.stm_port} ...')
            stm.open()
            self.report('connected')

            eeg_rows = BoardShim.get_eeg_channels(BoardIds.CYTON_BOARD.value)
            ts_row = BoardShim.get_timestamp_channel(BoardIds.CYTON_BOARD.value)
            if len(eeg_rows) != N_CHANNELS:
                raise RuntimeError(f'Expected 8 Cyton EEG channels, got {len(eeg_rows)}')
            eeg_rows = eeg_rows[:N_CHANNELS]
            filt = CausalFilter(FS)
            filtered = deque(maxlen=FS * 12)
            timestamps = deque(maxlen=FS * 12)
            pending = []  # (trial_number, event_timestamp, true_label)
            received = 0
            last_status = time.monotonic()

            while not self.stop_flag.is_set():
                while True:
                    try:
                        event = self.event_queue.get_nowait()
                    except queue.Empty:
                        break
                    pending.append(event)

                block = board.get_board_data()
                if block.size and block.shape[1] > 0:
                    x = np.asarray(block[eeg_rows, :].T, dtype=float)
                    ts = np.asarray(block[ts_row, :], dtype=float)
                    # Work directly in uV: BrainFlow Cyton EEG channels are in microvolts.
                    if not np.all(np.isfinite(x)):
                        self.report('status', 'Warning: nonfinite EEG samples discarded')
                        continue
                    y = filt.process(x)
                    filtered.extend(y)
                    timestamps.extend(ts)
                    received += len(x)

                if pending and timestamps:
                    t = np.asarray(timestamps, dtype=float)
                    sig = np.asarray(filtered, dtype=float)
                    still_pending = []
                    for trial, t_event, truth in pending:
                        start_t = t_event + EPOCH_START
                        # Wait for 800 ms of post-event EEG plus small stream-latency margin.
                        if t[-1] < t_event + 0.8 + 0.03:
                            if time.time() - t_event > 6.0:
                                self.report('trial_error', trial, 'Timed out waiting for post-event samples')
                            else:
                                still_pending.append((trial, t_event, truth))
                            continue
                        i = int(np.searchsorted(t, start_t))
                        # Reject dropped/misaligned epochs, rather than reporting a false result.
                        if i < 0 or i + EPOCH_SAMPLES > len(t):
                            self.report('trial_error', trial, 'Epoch not in acquisition buffer')
                            continue
                        sample_times = t[i:i + EPOCH_SAMPLES]
                        if abs(sample_times[0] - start_t) > 0.025:
                            self.report('trial_error', trial, 'Event/sample clock mismatch (>25ms)')
                            continue
                        if not (0.970 <= sample_times[-1] - sample_times[0] <= 1.020):
                            self.report('trial_error', trial, 'Non-contiguous EEG timestamps')
                            continue
                        try:
                            features = feature_from_filtered_epoch(sig[i:i + EPOCH_SAMPLES])
                            predicted, p_mcu = stm.predict(features)
                            p_pc = pc_probability(features)
                            self.report('prediction', trial, truth, predicted, p_mcu, p_pc,
                                        round(abs(p_mcu - p_pc), 8))
                        except Exception as exc:
                            self.report('trial_error', trial, str(exc))
                    pending = still_pending

                if time.monotonic() - last_status > 2.0:
                    self.report('samples', received)
                    last_status = time.monotonic()
                time.sleep(0.015)
        except Exception as exc:
            self.report('fatal', str(exc))
        finally:
            try:
                stm.close()
            except Exception:
                pass
            if streaming:
                try:
                    board.stop_stream()
                except Exception:
                    pass
            if prepared:
                try:
                    board.release_session()
                except Exception:
                    pass
            self.report('disconnected')


class LiveErrPGUI:
    def __init__(self, root):
        self.root = root
        root.title('Live ErrP | Cyton -> STM32F407')
        root.geometry('850x680')
        self.cyton_port = tk.StringVar(value='COM7')
        self.stm_port = tk.StringVar(value='COM9')
        self.state_text = tk.StringVar(value='Disconnected')
        self.latest_text = tk.StringVar(value='No prediction yet')
        self.sample_text = tk.StringVar(value='EEG samples: 0')
        self.count_text = tk.StringVar(value='0 trials completed')
        self.target = None
        self.trials_running = False
        self.connected = False
        self.trial = 0
        self.finished = 0
        self.correct = 0
        self.log_rows = []
        self.worker = None
        self.stop_flag = None
        self.event_queue = queue.Queue()
        self.gui_queue = queue.Queue()
        self.after_ids = set()
        self.closed = False
        self._layout()
        root.after(60, self._poll)
        root.protocol('WM_DELETE_WINDOW', self._close)

    def _layout(self):
        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill='both', expand=True)
        top = ttk.Frame(outer)
        top.pack(fill='x')
        ttk.Label(top, text='Cyton port').pack(side='left')
        ttk.Entry(top, width=8, textvariable=self.cyton_port).pack(side='left', padx=(6, 18))
        ttk.Label(top, text='STM32 CDC port').pack(side='left')
        ttk.Entry(top, width=8, textvariable=self.stm_port).pack(side='left', padx=6)
        self.connect_btn = ttk.Button(top, text='Connect', command=self._connect)
        self.connect_btn.pack(side='left', padx=(12, 6))
        self.disconnect_btn = ttk.Button(top, text='Disconnect', command=self._disconnect, state='disabled')
        self.disconnect_btn.pack(side='left')
        ttk.Label(outer, textvariable=self.state_text).pack(anchor='w', pady=(10, 0))
        ttk.Label(outer, textvariable=self.sample_text).pack(anchor='w')

        exp = ttk.LabelFrame(outer, text='Arrow outcome task (observe the target and actual arrow)', padding=15)
        exp.pack(fill='x', pady=12)
        self.instruction = ttk.Label(exp, text='Start trials after Cyton and STM32 connect.', font=('Segoe UI', 12))
        self.instruction.pack(pady=8)
        self.arrow = tk.Label(exp, text='—', font=('Segoe UI Symbol', 76, 'bold'), bg='#151d2c', fg='white', width=8, height=2)
        self.arrow.pack(pady=10)
        self.experiment_btn = ttk.Button(exp, text='Start trials', command=self._start_trials, state='disabled')
        self.experiment_btn.pack(side='left', expand=True, padx=8)
        ttk.Button(exp, text='Stop trials', command=self._stop_trials).pack(side='left', expand=True, padx=8)

        ttk.Label(outer, textvariable=self.latest_text, font=('Segoe UI', 15, 'bold')).pack(anchor='w', pady=(5, 4))
        ttk.Label(outer, textvariable=self.count_text).pack(anchor='w', pady=(0, 8))
        ttk.Label(outer, text='Labels shown below assume 0=correct, 1=error. Verify model class order before interpreting accuracy.', wraplength=800).pack(anchor='w')
        columns = ('trial', 'true', 'predicted', 'p_error', 'pc_delta')
        self.table = ttk.Treeview(outer, columns=columns, show='headings', height=9)
        for key, title, width in [('trial', '#', 50), ('true', 'Outcome', 120), ('predicted', 'STM32 class', 130), ('p_error', 'STM32 P(class 1)', 160), ('pc_delta', '|PC−MCU|', 120)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor='center')
        self.table.pack(fill='both', expand=True, pady=12)
        ttk.Button(outer, text='Save prediction log (CSV)', command=self._save_csv).pack(anchor='e')

    def _connect(self):
        if self.worker and self.worker.is_alive():
            return
        self.event_queue = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker = AcquisitionWorker(self.cyton_port.get().strip(), self.stm_port.get().strip(),
                                        self.event_queue, self.gui_queue, self.stop_flag)
        self.worker.start()
        self.connect_btn.config(state='disabled')
        self.state_text.set('Connecting...')

    def _disconnect(self):
        self._stop_trials()
        if self.stop_flag:
            self.stop_flag.set()
        self.state_text.set('Disconnecting...')

    def _schedule(self, ms, callback):
        aid = None
        def wrapped():
            self.after_ids.discard(aid)
            if self.trials_running and not self.closed:
                callback()
        aid = self.root.after(ms, wrapped)
        self.after_ids.add(aid)

    def _start_trials(self):
        if not self.connected or self.trials_running:
            return
        self.trials_running = True
        self.experiment_btn.config(state='disabled')
        self.instruction.config(text='Watch the TARGET arrow, then compare with the OUTCOME.')
        self._next_target()

    def _next_target(self):
        self.target = random.choice(['←', '→'])
        self.arrow.config(text=self.target, fg='#53b7ff')
        self.instruction.config(text='TARGET direction')
        self._schedule(1300, self._show_outcome)

    def _show_outcome(self):
        wrong = random.random() < ERROR_PROBABILITY
        outcome = ('→' if self.target == '←' else '←') if wrong else self.target
        self.arrow.config(text=outcome, fg='white')
        self.instruction.config(text='OUTCOME — observe whether it matches the target')
        # Timestamp immediately after updating Tk widget properties. This is an
        # approximate onset, not a hardware photodiode/synchronized marker.
        event_time = time.time()
        self.trial += 1
        self.event_queue.put((self.trial, event_time, 'error' if wrong else 'correct'))
        self._schedule(OUTCOME_VISIBLE_MS, self._blank)
        self._schedule(OUTCOME_INTERVAL_MS, self._next_target)

    def _blank(self):
        self.arrow.config(text='·', fg='white')
        self.instruction.config(text='Get ready for the next target')

    def _stop_trials(self):
        self.trials_running = False
        for aid in tuple(self.after_ids):
            try:
                self.root.after_cancel(aid)
            except tk.TclError:
                pass
        self.after_ids.clear()
        self.arrow.config(text='—', fg='white')
        self.instruction.config(text='Trials stopped. Existing pending results may still arrive.')
        if self.connected:
            self.experiment_btn.config(state='normal')

    def _poll(self):
        if self.closed:
            return
        for _ in range(80):
            try:
                message = self.gui_queue.get_nowait()
            except queue.Empty:
                break
            kind, *args = message
            if kind == 'status':
                self.state_text.set(args[0])
            elif kind == 'connected':
                self.connected = True
                self.state_text.set('Connected — EEG streaming to Python; STM32 ready')
                self.experiment_btn.config(state='normal')
                self.disconnect_btn.config(state='normal')
            elif kind == 'disconnected':
                self.connected = False
                self._stop_trials()
                self.connect_btn.config(state='normal')
                self.disconnect_btn.config(state='disabled')
                self.experiment_btn.config(state='disabled')
                self.state_text.set('Disconnected')
            elif kind == 'fatal':
                messagebox.showerror('Acquisition/STM32 error', args[0])
            elif kind == 'samples':
                self.sample_text.set(f'EEG samples: {args[0]:,}')
            elif kind == 'trial_error':
                trial, reason = args
                self.latest_text.set(f'Trial {trial}: skipped ({reason})')
                self.log_rows.append([trial, 'skipped', '', '', '', reason])
            elif kind == 'prediction':
                trial, truth, pred, p_mcu, p_pc, delta = args
                # Numeric class 1 is used for PPM in existing STM32 firmware.
                pred_name = 'error' if pred == 1 else 'correct'
                self.finished += 1
                self.correct += int(pred_name == truth)
                self.latest_text.set(f'Trial {trial}: STM32 class {pred} ({pred_name}), P(class 1)={p_mcu:.3f}')
                self.count_text.set(f'{self.finished} classified | provisional accuracy: {100 * self.correct / self.finished:.1f}%')
                self.table.insert('', 'end', values=(trial, truth, f'{pred}: {pred_name}', f'{p_mcu:.4f}', f'{delta:.2g}'))
                self.table.yview_moveto(1)
                self.log_rows.append([trial, truth, pred, p_mcu, p_pc, delta])
        self.root.after(60, self._poll)

    def _save_csv(self):
        if not self.log_rows:
            messagebox.showinfo('No results', 'No trial results to save yet.')
            return
        filename = HERE / f'live_errp_results_{datetime.now():%Y%m%d_%H%M%S}.csv'
        with filename.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['trial', 'ground_truth', 'mcu_class', 'mcu_probability_class1', 'pc_probability_class1', 'abs_delta_or_note'])
            writer.writerows(self.log_rows)
        messagebox.showinfo('Saved', f'Saved to:\n{filename}')

    def _close(self):
        self.closed = True
        self._stop_trials()
        if self.stop_flag:
            self.stop_flag.set()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    LiveErrPGUI(root)
    root.mainloop()
