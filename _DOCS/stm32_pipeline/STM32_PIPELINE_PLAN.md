# STM32 MI + ErrP pipeline: plan

Status 2026-12-04: **phases 3, 4 and the software of 5–7 are built** on branch `stm32-pipeline`. They are tested on the virtual STM32 with real recordings, not yet on a board (see "Built" below). The work builds on Nihar's `stm32-mi-errp` branch (commit `e487364`, `BCI_STM32_FRESH/BCI_Final_Trial`, "TRIAL3"). The firmware lives in `BCI_STM32_FRESH/BCI_Pipeline/`, and its README holds the final protocol, the CubeMX settings and the test results.

![Block diagram](stm32_architecture.png)

Diagram files: `stm32_architecture.svg` (vector: Word, PowerPoint, Inkscape), `.png` (3840 × 2160),
`.pdf` (for LaTeX `\includegraphics`). To change it, edit `make_architecture.py` and re-render
(`python make_architecture.py`, then the Chrome commands below).

PNG: `chrome --headless=new --force-device-scale-factor=2 --window-size=1920,1080 --screenshot=stm32_architecture.png stm32_architecture.svg`. PDF: `--print-to-pdf` of a page holding the SVG at 1920 × 1080 (`@page { size: 1920px 1080px; margin: 0 }`).

---

## Built (2026-12-04)

**Firmware ("PIPE1", `BCI_STM32_FRESH/BCI_Pipeline/Core`):**
- link, band-pass filters, MI and ErrP decoders, loop controller, EMG clench detector, 28BYJ-48 stepper;
- runtime model upload (`MODB` / `MODC` / `MODE` with CRC-32, replacing `MODL`);
- `install.py` adds the hooks to a CubeMX project;
- `EMG_Digitiser/EMG_Digitiser.ino` for a battery ESP32.

**PC:**
- `biopipe/storage/stm32_export.py`: model blobs, IDs, the filter header;
- `biopipe/core/stm32_link.py`: protocol, serial port, virtual STM32, Wi-Fi EMG forwarder;
- `biopipe/gui/stm32_view.py`: Live → *MI + ErrP on the STM32*. It has the SPACE / EMG start-stop toggle, MI or key mode, the motor dial, and an **add deliberate wrong moves** toggle. That toggle is off by default (user, 2026-12-04): the wrong moves come from MI's own inaccuracy and the veto corrects them. On, it turns 30 % of decisions the wrong way. Each session writes a per-cycle CSV (`data/stm32_runs/`). Key mode also records labelled ErrP data.

**Decisions taken (§9):**
1. Stepper: 28BYJ-48 + ULN2003, half-steps, 4096 per revolution.
2. EMG: Wi-Fi digitiser → PC → board (`EMGI`, isolated by having no wire). Alternatively, the isolated UART (option 1). Detection is on the STM32 either way.
3. Nihar's branch was merged into `stm32-pipeline`; PIPE1 is a new folder. Since 2026-12-04 his TRIAL3 folders are no longer tracked on `main` / `stm32-pipeline`: they stay on his branch `stm32-mi-errp`.
4. Models are uploaded at runtime; compiled-in defaults are optional.
5. Feedback onset: screen paint time (default) or the board's motor command, chosen in the GUI.
6. On STOP the motor stays where it is.

**FPU (§7.2):**
- The decoders run in float; the filters stay in double. Float filters gave errors of 10 % of the signal RMS at the 1 Hz edge and changed ErrP decisions.
- With double filters, the float and double decoders match biopipe to < 1e-3 with identical decisions: 540 ErrP events and 388 MI windows, all real.

**Tests (real data):**
- `Tests/test_parity_real.py`, `Tests/test_loop_real.py` (36 replayed cycles plus faults, key mode, EMG and stepper), `Tests/test_gui_virtual.py`.
- The EMG detector's timing is tested on real muscle bursts from the EEG recordings. The jaw clenches in `amogh-mi-jaw` are too weak for a threshold detector, at +0–19 % muscle-band power.

**Not yet:**
- CubeMX projects and bench tests on both boards;
- decode times on the MCU;
- wrist-EMG calibration;
- motion-onset measurement;
- the EMG-tab model replacing the thresholds.

---

## 1. Target system

| # | Part | What it does |
|---|---|---|
| 1 | Cyton → dongle → PC | 8-channel EEG (Fz FC5 FC6 C3 Cz C4 P3 P4, 250 Hz) reaches the PC through BrainFlow, as now |
| 2 | PC → STM32 | The PC forwards the raw EEG to the STM32 over USB (CDC virtual COM port) |
| 3 | STM32 classifiers | Both band-pass filters, the MI decoder and the ErrP decoder run on the STM32 (Cortex-M4F FPU) |
| 4 | STM32 EMG + motor | Detects 1 wrist clench (START) and 2 clenches (STOP) from a BioAmp EXG channel, and sends START / STOP to the GUI. Drives a stepper motor: MI left → clockwise, MI right → anticlockwise |
| 5 | GUI | A new **MI + ErrP (STM32)** view in the Live tab shows what the STM32 decided, like the current loop |

What runs where:
- **PC:** acquisition, timing, display, logging and all training.
- **STM32:** everything that decides, from filtering to motor control.

## 2. What Nihar's TRIAL3 already has

| Component | TRIAL3 (STM32F407 Discovery) | Change for this plan |
|---|---|---|
| EEG to the MCU | Raw µV over USB CDC, `EEG0` frames (index + 8 floats, 36 B per sample), batches of 32 samples with a `STAT` check. | Keep |
| Filters on the MCU | 4th-order Butterworth SOS, 1–10 Hz and 8–30 Hz, causal (same as biopipe), two 768-sample rings. Arithmetic in `double`. | Keep, and test a `float32` version (see §7.2) |
| ErrP on the MCU | Same maths as biopipe's `ErrPModel`: xDAWN W 8 × 4, prototypes 8 × 250, Ledoit–Wolf covariance 12 × 12, Jacobi eigen-solver, tangent space (78), logistic regression. Host parity 60/60. Parameters come from `Amogh_cursor_bal0.84`. | Keep the maths. Load new models (that model over-vetoes on today's data; see §8, phase 7) |
| MI on the MCU | His own model: 3 classes (rest / left / right), 54 features (36 tangent space + 16 log band powers + 2 C3/C4), trained by his `live_mi_gui.py`. No model shipped (`MI_READY 0`). | Add biopipe's left / right `MIModel`: tangent space (36) + logistic regression, the first 36 of his features |
| Loop control | PC-driven cued trials: the PC sends a GO cue index (`GO00`), asks for MI (`MIRN`), sends the feedback index (`EVNT`); the MCU state machine checks each step. MI confidence < 0.70 means rest. | Free-choice loop run by the STM32 itself (no cue), like the current biopipe loop |
| EMG | ESP32 (Wi-Fi) sends an RMS envelope to the PC, which sends `GATE` frames to the MCU. Release–clench–release starts the loop; a second clench stops it. | EXG read by the STM32 itself through an isolated link; single / double clench detected on the MCU |
| Actuator | Servo on PB4 / TIM3 (45° / 90° / 135°). PWM disabled; the SG90 overheated. | Stepper motor |
| GUI | Separate `live_bci.py` | A view inside biopipe |
| Board | F407 Discovery only (LED PD12, USB on CN5) | Also NUCLEO-F446ZE |

## 3. One cycle, step by step

0. **LOCKED.** The PC streams EEG and the STM32 filters it continuously. Nothing moves.
1. **START.** One wrist clench is detected → the STM32 sends `START` → **SETTLE** (default 2 s, set from the GUI).
   - The clench is a real movement. Its motor-cortex activity (and the beta rebound afterwards over C3 / C4) would leak into the first MI window. Its EMG can also bleed into the EEG.
2. **MI.** After *MI time* (default 3 s, never less than the 2 s window), the STM32 scores the newest 500 samples (8–30 Hz) → left / right and p.
   - The STM32 counts this in samples, so it needs no PC clock.
3. **MOVE.** The motor steps (left = CW, right = CCW). The STM32 sends `MOVE` (side, p, motor position). The GUI draws the cursor in that box.
4. **Event index.** The PC maps the feedback onset onto the EEG sample index with its stream clock and sends `EVNT index` back.
   - Feedback onset is the moment the cursor is painted, or the motor command for motor feedback.
   - When samples up to index + 200 (+ *ErrP delay*) have arrived, the STM32 cuts the −0.2…+0.8 s epoch from the 1–10 Hz ring and scores P(error).
5. **KEEP / VETO.** P(error) ≥ *veto threshold* → the motor steps back to where it was; otherwise the move stands. The STM32 sends `ERRP` (p, verdict, timings).
6. **HOLD** (default 1.5 s), then back to step 2.
   - Two clenches at any time → `STOP` → LOCKED.
   - Stale or broken EEG also → LOCKED (TRIAL3's watchdogs).

**Why the PC supplies the event index.** The STM32's sample counter lags the moment of acquisition by a varying amount (radio, dongle buffer, USB bursts). biopipe saw "samples received so far" be up to about 0.5 s off. Only the PC's stream clock knows when a sample was acquired, and the ErrP model was trained with that clock. TRIAL3 already works this way (`EVNT`).

## 4. Interfaces

### 4.1 USB protocol (extends TRIAL3)

| Direction | Frame | Payload / meaning | Status |
|---|---|---|---|
| PC → MCU | `EEG0` | sample index + 8 × float32 µV | TRIAL3 |
| PC → MCU | `STAT`, `RST0`, `VER0`, `MID0` | stream check, reset, firmware version, model IDs | TRIAL3 |
| PC → MCU | `EVNT` | feedback onset sample index for the pending move | TRIAL3 |
| PC → MCU | `CFG0` | MI time, settle, hold, veto threshold, ErrP delay, step angle, direction invert | new |
| PC → MCU | `MODL` | model parameters in chunks + SHA-256 ID (§4.2) | new |
| PC → MCU | `RUN0` | start / stop from the GUI (SPACE), for use before the EMG works | new |
| PC → MCU | `MANU` | fallback mode: arrow key = requested direction; the MCU turns a share the wrong way only if *add deliberate wrong moves* is on | new |
| MCU → PC | `STATE` | LOCKED / SETTLE / MI / MOVE / ERRP / HOLD, motor position | new (async) |
| MCU → PC | `START`, `STOP` | from the EMG detector (or `RUN0`) | new (async) |
| MCU → PC | `MI` | side, p, sample index, MCU time in µs | new (async) |
| MCU → PC | `ERRP` | P(error), KEEP / VETO, MCU time in µs | new (async) |
| MCU → PC | `EMG` | EMG samples or envelope, for the EMG GUI and its calibration | new |

TRIAL3 is strictly request → reply ("do not pipeline requests other than EEG0"). In this design the STM32 starts messages itself (`START`, `MI`, `ERRP`). So:
- the PC needs one reader thread that takes both replies and unsolicited messages;
- every message needs a type tag.

Agree this with Nihar before either side codes it.

### 4.2 Getting the models onto the STM32

- **Exporter** (new, in biopipe): reads a biopipe model folder and writes what the MCU needs.
  - MI: `iref` 8 × 8, logistic weights 36 + bias, class order.
  - ErrP: `W` 8 × 4, `P` 8 × 250, `iref` 12 × 12, weights 78 + bias, `tmax`.
  - Filters: SOS coefficients.
  - Model ID: SHA-256 prefix of the `.joblib`; the GUI refuses to run if the ID on the MCU doesn't match the selected model (as TRIAL3 does).
- **Two ways in:**
  - **C header + rebuild + flash.** This is how TRIAL3 does it.
  - **Upload over USB into RAM (`MODL`).** Recommended. Today's check showed the 5-week-old ErrP model fires on 42–61% of no-feedback epochs, so the ErrP model should be retrained on the same day. Rebuilding and flashing every session is slow and error-prone.
  - Size: about 10 KB as float32. It can optionally be stored in a flash sector to survive resets.
- **Parity check on real recordings:** replay real recordings (MI `amogh-mi-1`, the ErrP cursor sessions) through the MCU, or through the same C code compiled on the PC. Compare P with biopipe sample by sample. Targets: max |ΔP| < 1e-3 and the same decisions.

## 5. GUI: the MI + ErrP (STM32) view

Where: EEG tab → Live, a third view next to *Run models* and *MI + ErrP loop*. It reuses that loop's canvas, log and counts.

- **STM32 panel:**
  - COM port, Connect;
  - firmware version;
  - MI / ErrP model chosen (same lists as the loop), with the IDs on the MCU shown and checked;
  - Upload models.
- **Engine mode `stm`:** forwards each new chunk as `EEG0` frames from the engine thread. The stream clock and the quality check stay as now. A railed or flat channel → the GUI pauses forwarding and the MCU locks.
- **Link thread:** reads MCU messages into a queue; the Tk tick draws them.
  - Cursor and target boxes, motor position, state, countdown;
  - MI side + p, P(error), KEEP / VETO (verdict can be hidden, as now);
  - MCU time per decision.
- **Controls:**
  - SPACE = start / stop (`RUN0`) until the EMG works;
  - spinboxes for MI time, hold, veto threshold, ErrP delay, settle, step angle → `CFG0`.
- **Logging:**
  - a per-cycle CSV (side, p, indices, P(error), verdict, MCU µs);
  - optionally the session as a normal biopipe recording, with raw EEG and event labels, so it can be re-scored offline and trained on.
- **Fallback sub-mode (arrow keys):**
  - ← / → requests a move;
  - the MCU flips 30% of them, so the truth is known;
  - the ErrP part runs as usual.

  This is the brief's fallback if live MI fails. It also records labelled ErrP data with **motor** feedback (§8, phase 7).
- **New code:** `biopipe/core/stm32_link.py` (framing, reader thread, model upload), `biopipe/storage/stm32_export.py` (exporter), the view in `biopipe/gui/eeg_tab.py`. Also an optional **virtual STM32** (a Python stand-in speaking the same protocol and using the biopipe models), so the view can be tested and demonstrated without the board.

## 6. EMG start / stop

- **Input:** BioAmp EXG Pill, 1 channel, wrist flexors; sampled at 500–1000 Hz.
- **Electrical isolation is required.** The subject must not be wired to the USB-powered STM32, the laptop or the motor supply. Nihar's manual (Stage E) says the same. Options:
  1. **Recommended:** battery-powered EXG and a small battery-powered digitiser, connected to the STM32's UART through a digital isolator (e.g. ISO7721 / ADuM1201). Detection still runs on the STM32.
  2. An isolation amplifier into the STM32's ADC.
  3. Nihar's ESP32 Wi-Fi path (already written). Detection then happens on the PC and the STM32 only gets `GATE`.

  Get the chosen design reviewed by the supervisor before using it on a person.
- **Detector:**
  - band-pass, rectify, envelope, two thresholds (on / off) set by calibration;
  - a clench = envelope above *on* for at least 100 ms;
  - **double** = a second clench starting within about 0.6 s of the first release;
  - **single** = no second clench in that window. So START comes about 0.6 s after the release.
  - While LOCKED only a single clench counts; while running only a double clench counts.
- **"Models from the EMG GUI":** the EMG tab today records 4-channel Cyton EMG at 250 Hz, which is a different signal chain. So:
  - add an **STM32 EMG** source to the EMG tab (the MCU streams its EMG samples);
  - record rest / single / double clench with the real chain;
  - train there (Hudgins MAV, WL, ZC, SSC on one channel + LDA) and export like the EEG models.

  Start with calibrated thresholds; the model can replace them later.
- **Note:** a right-hand clench activates the left motor cortex (C3), hence SETTLE before the first MI window.

## 7. Firmware

### 7.1 Two boards, one code base

| | NUCLEO-F446ZE (Amogh) | STM32F407 Discovery (Nihar) |
|---|---|---|
| Core | Cortex-M4F, 180 MHz | Cortex-M4F, 168 MHz |
| Flash / SRAM | 512 KB / 128 KB | 1 MB / 192 KB (incl. 64 KB CCM) |
| Native USB (CDC) | USB OTG FS, user USB connector (CN13) | USB OTG FS, CN5 |
| Programmer | on-board ST-LINK | on-board ST-LINK (CN1) |
| LEDs | PB0, PB7, PB14 | PD12–PD15 |

- **Portable application code** with no HAL calls in the maths: link, EEG pipeline, maths, models, controller, EMG, stepper. A small board layer per board holds pins, LEDs, timers, USB and ADC/UART.
- **One CubeMX project per board.** F446ZE needs a new `.ioc`:
  - USB_OTG_FS device CDC; the clock tab must show 48 MHz for USB;
  - a timer for the STEP pulses;
  - a UART (or ADC + timer + DMA) for the EMG.
- **RAM:** TRIAL3's static buffers are about 83 KB (two rings 49 KB, MI epoch 16 KB, ErrP workspace 12 KB, USB receive FIFO 4 KB). This fits the F446's 128 KB, but check the linker map once the USB stack, the stack, the EMG buffers and about 10 KB of uploaded models are added. Nihar's code also toggles PD12 (Discovery LED), so that goes in the board layer.

### 7.2 Using the FPU

The M4F's FPU is **single precision**. TRIAL3 does the filters, covariance and Jacobi eigen-solver in `double`, which runs in software.
- Make `float32` versions: CMSIS-DSP `arm_biquad_cascade_df2T_f32` for the filters, and float covariance and Jacobi.
- Keep parity with biopipe on real recordings, and keep `double` where `float` fails. The 1 Hz edge of the ErrP filter is the place to watch.
- This comparison is also a result for paper 1.

### 7.3 Loop controller

- **States:** LOCKED, SETTLE, MI_WAIT, MOVING, ERRP_WAIT, HOLD.
- **Inputs:** EMG START / STOP, `RUN0`, `CFG0`, `EVNT`, sample count.
- **Watchdogs:** keep TRIAL3's (stale EEG, stream fault → LOCKED, motor stops).
- No cue and no confidence floor by default, matching the current biopipe loop. An optional MI confidence floor ("no move below p") stays available via `CFG0`.

### 7.4 Stepper

- **Driver:** STEP / DIR / EN (A4988, DRV8825 or TMC2209), or a 28BYJ-48 with a ULN2003 (4 coil pins). **To decide.**
- **Moves:**
  - one decision = a fixed angle (e.g. 30–45°), finished in under about 0.3 s, so the outcome is clear at once;
  - a pointer on the shaft;
  - steps generated by a timer interrupt, with a short acceleration ramp.
- **Direction:** left = CW, right = CCW, seen from the shaft end. Add a *direction invert* setting so the pointer moves the way the subject expects; the ErrP depends on the subject reading the move as right or wrong.
- **Veto:** the same steps back. Position is kept in steps and sent to the GUI. On STOP the motor stays where it is (or returns home: decide).
- **Power:** a separate motor supply. Ground is shared only on the side not connected to the body. Keep the motor and its cables away from the headset, because stepper coils radiate.

## 8. Phases

| Phase | Work | Done when (tested on real data) |
|---|---|---|
| 1 | Agree with Nihar on the protocol (§4.1), the folder layout and how his branch joins this one | Written down; branch plan agreed |
| 2 | F446ZE bring-up: CubeMX project, USB CDC, TRIAL3 code ported | Nihar's `test_hardware.py` passes on both boards |
| 3 | biopipe exporter + parity | Real MI and ErrP recordings replayed through the MCU: max \|ΔP\| < 1e-3, same decisions |
| 4 | GUI view with screen feedback and SPACE start / stop (no motor, no EMG); virtual STM32 for testing | Same behaviour as today's PC loop, decisions coming from the MCU |
| 5 | Stepper on the bench (no electrodes on anyone) | Moves, veto, position. Motion-onset delay measured (e.g. photogate or accelerometer; optionally an opto-isolated pulse into the Cyton's digital input for hardware sync) |
| 6 | EMG: isolated front-end, MCU detector, STM32 EMG source in the EMG tab, calibration | Single and double clench detected reliably; START / STOP reach the GUI |
| 7 | Fallback arrow-key mode on the motor with 30% flips; record labelled ErrP with motor feedback; retrain ErrP | An ErrP model trained on motor feedback, same day. This addresses both the cursor-to-motor change and the session-to-session shift |
| 8 | Full session: setup → ErrP calibration (phase 7 mode) → MI recording → train → upload → loop | The complete loop runs from a single clench to a double clench |

## 9. Open decisions

1. **Stepper and driver** (model, step angle per decision, supply).
2. **EMG isolation** (§6, option 1, 2 or 3).
3. **Nihar's firmware in this branch.** Merge `stm32-mi-errp` into this branch, or keep it separate and copy only the app code? Agree a folder layout, e.g.:
   - `firmware/app/`: portable code;
   - `firmware/boards/F446ZE/` and `firmware/boards/F407_DISCO/`: CubeIDE projects.
4. **Model loading:** runtime upload (recommended) or compile-time headers only.
5. **Feedback onset for ErrP:** screen paint time, motor command time, or measured motion onset.
6. **On STOP:** the motor stays where it is or returns home.

## 10. Later, not now: speed and accuracy on the STM32 (papers)

- **Timing per stage** with the DWT cycle counter (filter, covariance, eigen-solver, classifier), sent in every `MI` / `ERRP` message. It is cheap to put in the protocol now; the analysis comes later.
- **Accuracy:** MCU vs PC on the same held-out recordings; `float32` vs `double`.
- **Footprint and latency:** memory from the linker map; end-to-end latency (acquisition → decision → motion).
- These feed paper 1 (tinyML classifier evaluation). The fallback mode and the full loop give the single-modality vs fusion comparison for paper 2.
