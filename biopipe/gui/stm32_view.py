"""Live tab -> "MI + ErrP (STM32)": the MI + ErrP loop run by the STM32 (BCI_STM32_FRESH/BCI_Pipeline).

The PC only forwards the raw EEG and shows what the board decides. The board filters, runs both
decoders on its FPU, drives the 28BYJ-48 stepper (left = clockwise) and starts / stops on a wrist
clench (EMG) - or on SPACE when no EMG is connected. The PC's one job inside the loop is timing:
when the board reports a move, the PC draws it and sends back the stream index of that moment
(the feedback onset the ErrP epoch is locked to).

Without a board, "virtual STM32" runs the same firmware C code on the PC (Host/build_host.py).
"""
from __future__ import annotations

import copy
import csv
import queue
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

import numpy as np

import storage.models as models
import storage.recordings as recordings
from core import stm32_link as L
from storage import stm32_export as X
from storage.schema import now_iso, stamp_from_iso

RUNS = Path(__file__).resolve().parents[1] / "data" / "stm32_runs"
VIRTUAL = ("virtual STM32 (f32, as the board)", "virtual STM32 (f64)")
EMG_INPUTS = (f"Wi-Fi digitiser -> PC -> board (UDP {L.EMG_UDP_PORT})", "isolated digitiser on the board's UART")


class STM32View(ttk.Frame):
    def __init__(self, master, tab):
        super().__init__(master)
        self.tab, self.engine = tab, tab.engine
        self.link = None
        self.armed = False
        self.mcu_state = "LOCKED"
        self._mi_models, self._errp_models = [], []
        self._pair = None
        self._trials, self._by_seq, self._last_mi = [], {}, None
        self._deadline = None
        self._view = ("center", False, None, "")
        self._angle = 0.0
        self._env = 0.0
        self._csv = None
        self._fwd = None                    # Wi-Fi EMG -> board forwarder while armed
        self._build()
        top = self.winfo_toplevel()
        top.bind_all("<KeyPress-space>", self._space, add="+")
        top.bind_all("<KeyPress-Left>", lambda e: self._arrow(e, L.MANUAL_LEFT), add="+")
        top.bind_all("<KeyPress-Right>", lambda e: self._arrow(e, L.MANUAL_RIGHT), add="+")

    # ---------------- layout ----------------
    def _build(self):
        self.columnconfigure(1, weight=1); self.rowconfigure(0, weight=1)
        left = ttk.Frame(self); left.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        left.rowconfigure(20, weight=1)
        r = 0
        ttk.Label(left, text="The STM32 runs the whole loop: band-pass filters, the MI and ErrP "
                             "decoders (on its FPU), the stepper (left = clockwise) and the "
                             "wrist-clench start / stop. The PC forwards the raw EEG and shows the "
                             "board's decisions.", foreground="#555", wraplength=340,
                  justify="left").grid(row=r, column=0, columnspan=3, sticky="w", pady=(0, 6))
        r += 1
        ttk.Label(left, text="Board").grid(row=r, column=0, sticky="e", padx=4)
        self.port = ttk.Combobox(left, state="readonly", width=34)
        self.port.grid(row=r, column=1, sticky="w")
        ttk.Button(left, text="↻", width=3, command=self._ports).grid(row=r, column=2, sticky="w")
        r += 1
        self.conn_btn = ttk.Button(left, text="Connect", command=self._toggle_connect)
        self.conn_btn.grid(row=r, column=0, sticky="w", pady=2)
        self.ver = ttk.Label(left, text="not connected", foreground="#a00")
        self.ver.grid(row=r, column=1, columnspan=2, sticky="w")
        r += 1
        ttk.Label(left, text="MI model").grid(row=r, column=0, sticky="e", padx=4)
        self.mi = ttk.Combobox(left, state="readonly", width=34)
        self.mi.grid(row=r, column=1, columnspan=2, sticky="w")
        r += 1
        ttk.Label(left, text="ErrP model").grid(row=r, column=0, sticky="e", padx=4)
        self.errp = ttk.Combobox(left, state="readonly", width=34)
        self.errp.grid(row=r, column=1, columnspan=2, sticky="w", pady=2)
        r += 1
        self.mod_lbl = ttk.Label(left, text="", foreground="#555", wraplength=340)
        self.mod_lbl.grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        # start / stop source: the wrist clench, or SPACE when no EMG is connected
        self.v_src = tk.StringVar(value="space")
        sf = ttk.LabelFrame(left, text="Start / stop", padding=4)
        sf.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(6, 2))
        ttk.Radiobutton(sf, text="SPACE bar", value="space", variable=self.v_src,
                        command=self._src_changed).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(sf, text="EMG wrist clench (1 = start, 2 = stop)", value="emg",
                        variable=self.v_src, command=self._src_changed).grid(row=0, column=1, sticky="w", padx=8)
        self.emg_box = ttk.Frame(sf); self.emg_box.grid(row=1, column=0, columnspan=2, sticky="w")
        self.emg_on = self._spinbox(self.emg_box, "on", 0, 0, 1.0, 100000, 1.0, 50.0, w=7)
        self.emg_off = self._spinbox(self.emg_box, "off", 0, 2, 0.5, 100000, 1.0, 25.0, w=7)
        self.emg_min = self._spinbox(self.emg_box, "min ms", 1, 0, 20, 1000, 10, 80, w=7)
        self.emg_dbl = self._spinbox(self.emg_box, "double ms", 1, 2, 200, 2000, 50, 600, w=7)
        self.emg_fs = self._spinbox(self.emg_box, "EMG Hz", 2, 0, 100, 2000, 50, 500, w=7)
        self.emg_bar = tk.Canvas(self.emg_box, width=150, height=14, bg="#222", highlightthickness=0)
        self.emg_bar.grid(row=2, column=2, columnspan=2, sticky="w", padx=4)
        ttk.Label(self.emg_box, text="EMG input").grid(row=3, column=0, sticky="e", padx=(4, 2))
        self.emg_in = ttk.Combobox(self.emg_box, state="readonly", width=30, values=EMG_INPUTS)
        self.emg_in.set(EMG_INPUTS[0]); self.emg_in.grid(row=3, column=1, columnspan=3, sticky="w", pady=1)
        ttk.Label(sf, text="SPACE always stops. EMG mode: a dead EMG link stops the loop.",
                  foreground="#777").grid(row=2, column=0, columnspan=2, sticky="w")
        r += 1
        self.v_mode = tk.StringVar(value="mi")
        mf = ttk.LabelFrame(left, text="Moves decided by", padding=4)
        mf.grid(row=r, column=0, columnspan=3, sticky="ew", pady=2)
        ttk.Radiobutton(mf, text="MI (imagined hand)", value="mi", variable=self.v_mode).grid(
            row=0, column=0, sticky="w")
        ttk.Radiobutton(mf, text="← / → keys (fallback)", value="manual",
                        variable=self.v_mode).grid(row=0, column=1, columnspan=3, sticky="w", padx=8)
        # off: the only wrong moves are the MI decoder's own mistakes, which the veto corrects.
        # on: the board also turns this share of decisions the wrong way on purpose (known errors)
        self.v_flip = tk.BooleanVar(value=False)
        ttk.Checkbutton(mf, text="add deliberate wrong moves", variable=self.v_flip,
                        command=self._flip_changed).grid(row=1, column=0, sticky="w")
        self.flip = self._spinbox(mf, "% of moves", 1, 1, 5, 50, 5, 30, w=5)
        self.v_rec = tk.BooleanVar(value=True)
        ttk.Checkbutton(mf, text="record (key mode: labelled ErrP data)", variable=self.v_rec).grid(
            row=2, column=0, columnspan=4, sticky="w")
        r += 1
        g = ttk.Frame(left); g.grid(row=r, column=0, columnspan=3, sticky="w", pady=2)
        self.mi_s = self._spinbox(g, "MI time (s)", 0, 0, 2.0, 10.0, 0.5, 3.0)
        self.hold_s = self._spinbox(g, "Hold (s)", 0, 2, 0.5, 5.0, 0.5, 1.5)
        self.veto = self._spinbox(g, "Veto P(err) ≥", 1, 0, 0.05, 0.95, 0.05, 0.5)
        # gap between the feedback and the ErrP window start (as in the PC loop)
        self.delay = self._spinbox(g, "ErrP delay (s)", 1, 2, 0.0, 1.0, 0.05, 0.0)
        self.step = self._spinbox(g, "Step (°)", 2, 0, 5, 180, 5, 30)
        self.sps = self._spinbox(g, "Speed (steps/s)", 2, 2, 250, 1200, 50, 700)
        self.v_inv = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="reverse motor", variable=self.v_inv).grid(row=3, column=0, columnspan=2, sticky="w")
        self.v_onset = tk.StringVar(value="screen")
        of = ttk.Frame(g); of.grid(row=3, column=2, columnspan=2, sticky="w")
        ttk.Label(of, text="ErrP locked to").grid(row=0, column=0)
        ttk.Combobox(of, state="readonly", width=7, values=("screen", "motor"),
                     textvariable=self.v_onset).grid(row=0, column=1, padx=3)
        r += 1
        self.arm_btn = ttk.Button(left, text="▶ Arm", command=self._toggle_arm)
        self.arm_btn.grid(row=r, column=0, sticky="w", pady=6)
        self.status = ttk.Label(left, text="", foreground="#555", wraplength=250)
        self.status.grid(row=r, column=1, columnspan=2, sticky="w")
        r += 1
        self.quality = ttk.Label(left, text="", foreground="#c0392b", wraplength=340, font=("", 9, "bold"))
        self.quality.grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        self.stats = ttk.Label(left, text="", font=("Consolas", 9), justify="left")
        self.stats.grid(row=r, column=0, columnspan=3, sticky="w", pady=(4, 2))
        r += 1
        ttk.Label(left, text="Board log", foreground="#555").grid(row=r, column=0, columnspan=3, sticky="w")
        self.log = tk.Listbox(left, height=9, width=56, font=("Consolas", 9), exportselection=False)
        self.log.grid(row=20, column=0, columnspan=3, sticky="nsew")

        box = ttk.LabelFrame(self, text="", padding=2)
        box.grid(row=0, column=1, sticky="nsew")
        box.columnconfigure(0, weight=1); box.rowconfigure(0, weight=1)
        self.cv = tk.Canvas(box, bg="#111", highlightthickness=0)
        self.cv.grid(row=0, column=0, sticky="nsew")
        self.cv.bind("<Configure>", lambda e: self._redraw())
        self.cv.bind("<Button-1>", lambda e: self.cv.focus_set())
        self.timer = tk.Label(self.cv, text="", fg="#666", bg="#111", font=("", 11), bd=0)
        self.timer.place(relx=0.985, rely=0.02, anchor="ne")
        self._ports(); self.refresh(); self._src_changed(); self._flip_changed()

    def _spinbox(self, parent, label, row, col, lo, hi, inc, default, w=6):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="e", padx=(4, 2))
        sb = ttk.Spinbox(parent, from_=lo, to=hi, increment=inc, width=w)
        sb.set(default); sb.grid(row=row, column=col + 1, sticky="w", pady=1)
        sb._range = (lo, hi, default)
        return sb

    @staticmethod
    def _val(sb):
        lo, hi, d = sb._range
        try:
            return min(hi, max(lo, float(sb.get())))
        except (ValueError, tk.TclError):
            return d

    def _flip_changed(self):
        self.flip.configure(state="normal" if self.v_flip.get() else "disabled")

    def _flip_pct(self):
        return int(self._val(self.flip)) if self.v_flip.get() else 0

    def _src_changed(self):
        for w in self.emg_box.winfo_children():
            try:
                on = self.v_src.get() == "emg"
                w.configure(state=("readonly" if w is self.emg_in else "normal") if on else "disabled")
            except tk.TclError:
                pass

    def _ports(self):
        vals = list(VIRTUAL) + [f"{d}  {desc}" for d, desc in L.SerialTransport.ports()]
        cur = self.port.get()
        self.port["values"] = vals
        self.port.set(cur if cur in vals else vals[0])

    def refresh(self):
        allm = models.list_models("eeg")
        self._mi_models = [e for e in allm if (e["meta"].paradigm or "") == "mi"]
        self._errp_models = [e for e in allm if (e["meta"].paradigm or "") == "errp"]
        for cb, lst in ((self.mi, self._mi_models), (self.errp, self._errp_models)):
            names = [e["folder"].name for e in lst]
            cur = cb.get()
            cb["values"] = names
            cb.set(cur if cur in names else (names[0] if names else ""))

    # ---------------- connection ----------------
    def _toggle_connect(self):
        if self.link:
            self.disconnect("disconnected"); return
        sel = self.port.get()
        try:
            if sel in VIRTUAL:
                tr = L.HostTransport("f64" if "f64" in sel else "f32", real_clock=True)
            else:
                tr = L.SerialTransport(sel.split()[0])
            link = L.STM32Link(tr)
            link.start()
            v = link.version()
        except Exception as ex:
            messagebox.showerror("STM32", f"Could not connect: {ex}")
            try:
                link.close()
            except Exception:
                pass
            return
        if v.get("fw") != "PIPE1":
            link.close()
            messagebox.showerror("STM32", f"Unexpected firmware {v}"); return
        self.link = link
        self.ver.config(text=f"{v.get('fw')} · {v.get('board')} · {v.get('math')}", foreground="#0a7")
        self.conn_btn.config(text="Disconnect")
        self._show_ids()

    def disconnect(self, why=""):
        if self.armed:
            self.disarm(why)
        if self.link:
            try:
                self.link.close()
            except Exception:
                pass
        self.link = None
        self.ver.config(text="not connected", foreground="#a00")
        self.conn_btn.config(text="Connect")

    def _show_ids(self):
        try:
            ids = self.link.model_ids()
        except Exception as ex:
            self.mod_lbl.config(text=f"model IDs: {ex}"); return {}
        self.mod_lbl.config(text=f"on the board: MI {ids.get('mi')} · ErrP {ids.get('errp')}")
        return ids

    # ---------------- arm / disarm ----------------
    def _toggle_arm(self):
        if self.armed:
            self.disarm("stopped"); return
        if not self.link:
            messagebox.showinfo("STM32", "Connect a board (or the virtual STM32) first."); return
        if self.engine.mode not in ("idle", "monitor", "live"):
            messagebox.showinfo("Busy", "A recording or another loop is running — stop it first."); return
        manual = self.v_mode.get() == "manual"
        names = {e["folder"].name: e for e in self._mi_models + self._errp_models}
        e_mi, e_er = names.get(self.mi.get()), names.get(self.errp.get())
        if e_er is None or (e_mi is None and not manual):
            messagebox.showinfo("Models", "Pick an ErrP model (and an MI model for MI mode)."); return
        try:
            er_model, er_meta = models.load_model(e_er["folder"])
            mi_model, mi_meta = models.load_model(e_mi["folder"]) if e_mi else (None, None)
            pair = X.export_pair(mi_model, mi_meta, e_mi["folder"] if e_mi else None,
                                 er_model, er_meta, e_er["folder"])
        except Exception as ex:
            messagebox.showerror("Model", str(ex)); return
        cols = self.tab._model_cols(er_meta, e_er["folder"].name)
        if cols is None:
            return
        try:
            ids = self.link.model_ids()
            for key, kind in (("mi", L.KIND_MI), ("errp", L.KIND_ERRP)):
                if key in pair and ids.get(key) != pair[key]["id"]:
                    self.status.config(text=f"uploading the {key.upper()} model…"); self.update_idletasks()
                    self.link.upload_model(kind, pair[key]["blob"], pair[key]["id"])
            self._show_ids()
            emg = self.v_src.get() == "emg"
            udp = self.emg_in.get() == EMG_INPUTS[0]       # Wi-Fi packets arrive in 50 ms bursts
            self.link.configure(dict(
                manual=1 if manual else 0, invert=1 if self.v_inv.get() else 0,
                flip_pct=self._flip_pct(), settle_ms=2000,
                mi_ms=int(max(2.0, self._val(self.mi_s)) * 1000), hold_ms=int(self._val(self.hold_s) * 1000),
                event_timeout_ms=1500, step_deg_x10=int(round(self._val(self.step) * 10)),
                stepper_sps=int(self._val(self.sps)), steps_per_rev=4096,
                emg_enable=1 if emg else 0, emg_stream=1 if emg else 0,
                veto=float(self._val(self.veto)), mi_min_p=0.0,
                emg_on=float(self._val(self.emg_on)), emg_off=float(self._val(self.emg_off)),
                emg_min_on_ms=int(self._val(self.emg_min)), emg_double_ms=int(self._val(self.emg_dbl)),
                emg_fs=int(self._val(self.emg_fs)), emg_stale_ms=600 if udp else 300))
            if emg and udp:
                self._fwd = L.EMGForwarder(self.link)
            self.link.reset()                        # sample index 0 = the first forwarded sample
            self.engine.start()
            self.engine.start_stm(self.link, cols, record=manual and self.v_rec.get())
        except Exception as ex:
            if self._fwd:
                self._fwd.close(); self._fwd = None
            messagebox.showerror("STM32", str(ex)); return
        self._pair, self._manual, self._emg = pair, manual, emg
        self._trials, self._by_seq, self._last_mi = [], {}, None
        self._steps_rev = 4096
        self._angle = 0.0
        self.log.delete(0, tk.END); self.stats.config(text="")
        while not self.link.events.empty():
            self.link.events.get_nowait()
        self._open_csv()
        self.armed = True
        self.arm_btn.config(text="■ Disarm")
        for w in (self.mi, self.errp, self.port, self.conn_btn):
            w.config(state="disabled")
        how = "clench once to start, twice to stop" if emg else "SPACE = start / stop"
        self.status.config(text=f"Armed — {how}.", foreground="#0a0")
        self._draw("center", msg=how)
        self.cv.focus_set()                          # focus_set, never focus_force

    def disarm(self, why):
        self.armed = False
        self._deadline = None
        if self.link:
            try:
                self.link.run(False)
            except Exception:
                pass
        if self._fwd:
            self._fwd.close(); self._fwd = None
        rec = self.engine.stm_finish() if self.engine.mode == "stm" else None
        if rec is not None:
            self._save_recording(rec)
        if self._csv:
            self._csv[0].close(); self._csv = None
        self.arm_btn.config(text="▶ Arm")
        for w, st in ((self.mi, "readonly"), (self.errp, "readonly"), (self.port, "readonly"),
                      (self.conn_btn, "normal")):
            w.config(state=st)
        self.status.config(text=why, foreground="#555"); self.timer.config(text="")
        self._draw("center")

    # ---------------- keys ----------------
    @staticmethod
    def _typing(event):
        try:
            return event.widget.winfo_class() in ("TEntry", "Entry", "TSpinbox", "Spinbox",
                                                  "TCombobox", "Text")
        except Exception:
            return False

    def _space(self, event):
        if not self.armed or self._typing(event):
            return
        if self.mcu_state != "LOCKED":
            self.link.run(False)                     # a stop always works
        elif self._emg:
            self.status.config(text="EMG mode: clench once to start (SPACE only stops).",
                               foreground="#b9770e")
        else:
            self.link.run(True)
        return "break"

    def _arrow(self, event, direction):
        if not self.armed or not self._manual or self._typing(event) or self.mcu_state != "MANUAL":
            return
        self.link.manual(direction)
        return "break"

    # ---------------- board reports ----------------
    def tick(self):
        """Called from the EEG tab's 60 ms tick while the view is shown."""
        if self.link is None:
            return
        try:
            while self.link is not None:
                tag, d, t = self.link.events.get_nowait()
                self._on_event(tag, d, t)
        except queue.Empty:
            pass
        if self.armed:
            if self._deadline is not None and self.mcu_state == "MI":
                rem = self._deadline - time.perf_counter()
                self.timer.config(text=f"{rem:0.0f}" if rem > 0.05 else "")
            else:
                self.timer.config(text="")
            with self.engine._lock:
                q = list(self.engine.quality)
            dead = [n for n, s in zip(self.tab.cfg.electrode_names, q) if s in ("railed", "flat")]
            dtxt, dwarn = self.tab._delay_info(self.engine.latency_stats())
            self.quality.config(text=(f"No signal (railed/flat): {', '.join(dead)} — fix contact."
                                      if dead else (dwarn or "")))
        if self._emg_shown():
            self._draw_emg()

    def _emg_shown(self):
        return self.armed and self._emg

    def _say(self, text):
        self.log.insert(tk.END, text)
        if self.log.size() > 500:
            self.log.delete(0, 100)
        self.log.see(tk.END)

    def _on_event(self, tag, d, t):
        if tag == "LINK":
            self.disconnect(f"link lost: {d.get('error')}"); return
        if tag == "STATE":
            self.mcu_state = d.get("s", "?")
            if self.mcu_state == "MI":
                self._deadline = time.perf_counter() + int(d.get("ms", 0)) / 1000.0
                self._draw("center")
                self.status.config(text=f"cycle {len(self._trials) + 1}: imagine your hand…", foreground="#0a0")
            elif self.mcu_state == "MANUAL":
                self._draw("center", msg="press  ←  or  →")
                self.status.config(text="press ← or →", foreground="#0a0")
            elif self.mcu_state == "SETTLE":
                self._draw("center", msg="get ready…")
            return
        if tag == "START":
            self._say(f"START ({d.get('src')})"); return
        if tag == "STOP":
            self._say(f"STOP ({d.get('src')})")
            self.mcu_state = "LOCKED"; self._deadline = None
            how = "clench once to start" if self._emg else "SPACE to start"
            self.status.config(text=f"stopped ({d.get('src')}) — {how}", foreground="#555")
            self._draw("center", msg=how); return
        if tag == "CLENCH":
            self._say(f"clench: {d.get('type')}{'' if d.get('used') == '1' else ' (ignored)'}"); return
        if tag == "EMG":
            self._env = int(d.get("env", 0)) / 1000.0; return
        if tag == "MI":
            self._last_mi = d; return
        if tag == "MOVE":
            self._on_move(d); return
        if tag == "ERRP":
            self._on_verdict(d); return
        if tag in ("ERR", "stm_error"):
            self._say("! " + ", ".join(f"{k}={v}" if v else k for k, v in d.items())); return

    def _on_move(self, d):
        side = "left" if d.get("dir") == "L" else "right"
        self._draw(side)
        self.cv.update_idletasks()                # paint the move, then timestamp its onset
        ts = time.perf_counter()
        seq, move_idx = int(d["seq"]), int(d["idx"])
        delay = self._val(self.delay)
        fs = self.tab.cfg.sample_rate
        if self.v_onset.get() == "motor":         # the motor starts turning at the board's own index
            ev = move_idx + int(round(delay * fs))
        else:
            k = self.engine.stm_index_at(ts)
            ev = (k if k is not None else move_idx) + int(round(delay * fs))
        self.link.event(seq, ev)
        mi = self._last_mi or {}
        tr = {"seq": seq, "t": round(ts, 3), "mode": "keys" if self._manual else "mi", "side": side,
              "intended": {"L": "left", "R": "right"}.get(d.get("intended"), ""),
              "flip": int(d.get("flip", 0)), "p_left": L.ppm(mi.get("pl", 0)) if not self._manual else None,
              "p_right": L.ppm(mi.get("pr", 0)) if not self._manual else None,
              "mi_us": int(mi.get("us", 0)) if not self._manual else None, "move_idx": move_idx,
              "ev_idx": ev, "onset": self.v_onset.get(), "delay_s": delay, "p_err": None,
              "verdict": None, "errp_us": None, "pos": int(d.get("to", 0))}
        self._trials.append(tr); self._by_seq[seq] = tr; self._last_mi = None
        self._angle = tr["pos"] / self._steps_rev * 360.0
        what = (f"key {tr['intended']}" if self._manual
                else f"MI {tr['intended']} {max(tr['p_left'], tr['p_right']) * 100:.0f}%")
        if tr["flip"]:
            what += f" → moved {side} (deliberate error)"
        self.status.config(text=f"#{seq}: {what} — ErrP scoring…", foreground="#0a0")

    def _on_verdict(self, d):
        tr = self._by_seq.get(int(d.get("seq", -1)))
        if tr is None:
            return
        v = d.get("verdict", "none")
        tr.update(p_err=L.ppm(d["p"]) if v != "none" else None, verdict=v,
                  errp_us=int(d.get("us", 0)), pos=int(d.get("pos", 0)))
        self._angle = tr["pos"] / self._steps_rev * 360.0
        text = {"keep": ("CORRECT", "#2ecc40"), "veto": ("VETO", "#e74c3c"), "none": ("no verdict", "#888")}[v]
        self._draw(tr["side"] if v == "keep" else "center", executed=(v == "keep"), verdict=text)
        p = "  -  " if tr["p_err"] is None else f"{tr['p_err']:.2f}"
        head = (f"key {tr['intended']:<5s}" if self._manual
                else f"MI {tr['intended']:<5s} {max(tr['p_left'], tr['p_right']) * 100:3.0f}%")
        head += f" →{tr['side'][:1].upper()}{'*' if tr['flip'] else ' '}"     # * = deliberate error
        self._say(f"#{tr['seq']:<3d} {head}  P(err) {p}  {dict(keep='kept', veto='VETO', none='no verdict')[v]}")
        self._write_csv(tr)
        self._stats()

    def _stats(self):
        done = [t for t in self._trials if t["verdict"]]
        if not done:
            return
        kept = sum(t["verdict"] == "keep" for t in done)
        veto = sum(t["verdict"] == "veto" for t in done)
        none = len(done) - kept - veto
        lines = [f"decisions {len(done)}   kept {kept}   vetoed {veto} ({veto / len(done):.0%})   none {none}"]
        if any(t["flip"] for t in done):
            fl = [t for t in done if t["verdict"] != "none" and t["flip"]]
            ok = [t for t in done if t["verdict"] != "none" and not t["flip"]]
            if fl and ok:
                lines.append(f"vetoed: deliberate errors {sum(t['verdict'] == 'veto' for t in fl)}/{len(fl)}"
                             f"   others {sum(t['verdict'] == 'veto' for t in ok)}/{len(ok)}")
        mus = [t["mi_us"] for t in done if t["mi_us"]]
        eus = [t["errp_us"] for t in done if t["errp_us"]]
        virt = self.port.get() in VIRTUAL
        if mus or eus:
            lines.append(f"decode time{' (PC, virtual)' if virt else ' on the MCU'}: "
                         f"MI {np.median(mus) / 1000 if mus else 0:.1f} ms · "
                         f"ErrP {np.median(eus) / 1000 if eus else 0:.1f} ms (median)")
        lines.append(f"motor {self._angle:+.0f}°")
        self.stats.config(text="\n".join(lines))

    # ---------------- per-cycle log and recording ----------------
    def _open_csv(self):
        RUNS.mkdir(parents=True, exist_ok=True)
        stamp = stamp_from_iso(now_iso())
        f = open(RUNS / f"stm32_{stamp}.csv", "w", newline="", encoding="utf-8")
        w = csv.writer(f)
        self._csv_cols = ["seq", "t", "mode", "side", "intended", "flip", "p_left", "p_right", "mi_us",
                          "move_idx", "ev_idx", "onset", "delay_s", "p_err", "verdict", "errp_us", "pos"]
        w.writerow(["# board=" + self.ver.cget("text"),
                    "mi=" + (self._pair.get("mi", {}).get("id", "none")),
                    "errp=" + self._pair["errp"]["id"], "veto=" + str(self._val(self.veto)),
                    "deliberate_errors_pct=" + str(self._flip_pct())])
        w.writerow(self._csv_cols)
        self._csv = (f, w)

    def _write_csv(self, tr):
        if self._csv:
            self._csv[1].writerow(["" if tr[c] is None else tr[c] for c in self._csv_cols])
            self._csv[0].flush()

    def _save_recording(self, rec):
        """Key mode: the raw session with each move labelled at its feedback onset - a deliberate
        wrong move = 'error', as pressed = 'correct' (the ErrP recording format; trains a same-day
        ErrP model, which needs "add deliberate wrong moves" on to contain any errors)."""
        labels = ["none"] * rec.shape[0]
        n = 0
        for t in self._trials:
            if t["mode"] == "keys" and 0 <= t["ev_idx"] < len(labels):
                labels[t["ev_idx"]] = "error" if t["flip"] else "correct"; n += 1
        if n < 4 or rec.shape[0] < self.tab.cfg.sample_rate * 5:
            self._say(f"recording not saved ({n} labelled moves)"); return
        cfg = copy.copy(self.tab.cfg)
        cfg.paradigm, cfg.labels = "errp", ["correct", "error"]
        folder = recordings.save_recording(cfg, rec, labels, description=(
            f"STM32 key mode, {self._flip_pct()}% deliberate errors, onset={self.v_onset.get()}"), training=True)
        self._say(f"saved {folder.name} ({n} labelled moves)")

    # ---------------- drawing ----------------
    def _draw(self, pos, executed=False, verdict=None, msg=""):
        self._view = (pos, executed, verdict, msg)
        cv = self.cv
        self.tab._cue_cursor(None, pos, cv=cv)
        _, w, h = self.tab._cue_dims(cv)
        if executed and pos in ("left", "right"):
            cy, s = h * 0.45, h * 0.11
            x = w * (0.22 if pos == "left" else 0.78)
            cv.create_rectangle(x - s, cy - s, x + s, cy + s, width=4, outline="#2ecc40")
        if verdict:
            cv.create_text(w / 2, h * 0.18, text=verdict[0], fill=verdict[1],
                           font=("", max(18, int(h * 0.09)), "bold"))
        if msg:
            cv.create_text(w / 2, h * 0.92, text=msg, fill="#777", font=("", max(10, int(h * 0.04))))
        # motor dial: the stepper's target angle (left = clockwise)
        r = h * 0.09
        cx, cy = w / 2, h * 0.72
        cv.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#555", width=2)
        a = np.radians(self._angle)
        cv.create_line(cx, cy, cx + r * 0.9 * np.sin(a), cy - r * 0.9 * np.cos(a), fill="#f1c40f", width=3)
        cv.create_text(cx, cy + r + 12, text=f"motor {self._angle:+.0f}°", fill="#888", font=("", 9))

    def _redraw(self):
        self._draw(*self._view)

    def _draw_emg(self):
        cv = self.emg_bar
        cv.delete("all")
        w, h = 150, 14
        top = max(self._val(self.emg_on) * 2, 1e-9)
        x = min(1.0, self._env / top) * w
        cv.create_rectangle(0, 0, x, h, fill="#2ecc40" if self._env > self._val(self.emg_on) else "#4a90d9", width=0)
        for thr, col in ((self._val(self.emg_on), "#e74c3c"), (self._val(self.emg_off), "#b9770e")):
            xt = min(1.0, thr / top) * w
            cv.create_line(xt, 0, xt, h, fill=col, width=2)
