# BCI_Pipeline: the MI + ErrP loop on the STM32 ("PIPE1")

This builds on Nihar's TRIAL3 (`../BCI_Final_Trial`), which stays as it was for his tools.

```
Cyton + dongle ──► PC (biopipe) ──USB CDC──► STM32F4
                   raw EEG, 250 Hz           band-pass 1-10 Hz / 8-30 Hz (double)
                   draws the board's moves   MI decoder (tangent space + linear) ┐ on the FPU
                   sends the feedback onset  ErrP decoder (xDAWN + tangent + LR)  ┘ (float)
                                             loop: MI → move → ErrP keep / veto
                                             28BYJ-48 stepper (ULN2003): left = clockwise
EMG digitiser ──(Wi-Fi via PC, or isolated UART)──► clench detector: 1 = start, 2 = stop
```

The GUI side is biopipe: **Live → "MI + ErrP on the STM32"**. Its code is in
`biopipe/gui/stm32_view.py`, `biopipe/core/stm32_link.py` and `biopipe/storage/stm32_export.py`.

## What runs where

| | PC (biopipe) | STM32 |
|---|---|---|
| Acquisition | Cyton via dongle, the stream clock | – |
| Filtering | – | 4th-order Butterworth SOS, biopipe's own coefficients (`bci_filters.h`), double precision |
| MI | – | 2 s window → 8×8 Ledoit-Wolf covariance → tangent space (36) → logistic regression / LDA |
| ErrP | – | −0.2…+0.8 s epoch, baseline → xDAWN (4) + prototypes (8) → 12×12 covariance → tangent (78) → LR |
| Loop | – | SETTLE → MI → move → wait for onset → ErrP → keep / step back → HOLD → … By default the only wrong moves are the MI decoder's own, and the veto corrects those. The GUI toggle *add deliberate wrong moves* turns a set share (30 %) of decisions the wrong way, in MI or key mode |
| Start / stop | SPACE (fallback) | EMG clench detector: single = start, double = stop |
| Motor | dial on screen | 28BYJ-48 half-steps, ramp, coils off when idle |
| Feedback onset | the moment it draws the move, as a stream index (`EVNT`) | epoch locked to that index |

The models are trained in biopipe as before. The GUI exports them, checks that both use the same 8 electrodes in the same order, and uploads them over USB when the board's model ID differs (the ID is the first 16 hex digits of the `.joblib`'s SHA-256). `stm32_export.defaults_header()` can also compile them in.

## Accuracy against biopipe (real recordings)

`Tests/test_parity_real.py` runs the firmware's own C code, compiled for the PC (`Host/build_host.py`), on the bytes the board would get. It compares the results with biopipe's Python models (`Amogh_cursor_bal0.84`, `amogh_mi_1st_trial_bal0.64`):

| | float decoders (board default) | double decoders |
|---|---|---|
| ErrP: 540 feedback events, 9 cursor recordings | max \|ΔP\| 6.3e-4, decisions 100 % equal | 6.2e-4, 100 % |
| MI: 388 windows of `amogh-mi-1` | max \|ΔP\| 9.8e-4, sides 100 % equal | 9.6e-4, 100 % |
| Filters | 1.2e-4 (ErrP band), 7.6e-4 (MI band) of the signal RMS | same |

The filters stay in double on every build. In float, the 1–10 Hz filter's poles close to z = 1 gave errors of 10 % of the signal RMS, and the ErrP decisions then differed. The remaining difference is the float32 transport and storage of the samples, which is finer than the Cyton's 0.02 µV LSB.

`Tests/test_loop_real.py` replays `amogh-mi-1` through the whole loop: 36 cycles, each MI and ErrP probability equal to biopipe's on the same samples, and the motor position equal to the moves kept. It also covers:
- a missing or wrong onset, SPACE stop, lost EEG;
- deliberate wrong moves off (every move follows MI) and on (30 %, in MI and key mode);
- EMG start/stop over USB, UART and UDP;
- the stepper sequence and ramp.

`Tests/test_gui_virtual.py` drives the GUI view against the virtual board while a real recording replays.

```powershell
python Host/build_host.py
python Tests/test_parity_real.py
python Tests/test_loop_real.py
python Tests/test_gui_virtual.py
```

(gcc from MinGW-w64 or Strawberry Perl must be on PATH. Results go to `Tests/results/`.)

**Not tested on hardware yet:** the CubeMX integration, USB throughput on a real board, the stepper on a real ULN2003, and decode times on the MCU. Every `MI:` and `ERRP:` line carries `us=` (DWT cycle counter) for the speed measurements.

## Boards and CubeMX

Use a fresh STM32CubeIDE project per board, then run `install.py`.

| | NUCLEO-F446ZE (Amogh) | STM32F407G-DISC1 (Nihar) |
|---|---|---|
| Clock | HSE 8 MHz bypass (ST-LINK MCO); PLLM 4, PLLN 168, PLLP 2, PLLQ 7 → HCLK 168 MHz, USB 48 MHz; APB1 42 MHz (timers 84), APB2 84 MHz | HSE 8 MHz crystal; PLLM 8, PLLN 336, PLLP 2, PLLQ 7 → 168 MHz, USB 48 MHz |
| USB | USB_OTG_FS Device_Only (PA11/PA12, connector CN13), VBUS sensing off; Middleware USB_DEVICE → CDC | USB_OTG_FS Device_Only (CN5) → CDC |
| 10 kHz tick | TIM6: PSC 83, ARR 99, NVIC "TIM6 global and DAC" on | same |
| Stepper (ULN2003 IN1-IN4) | PF12, PF13, PF14, PF15 = Zio D8, D7, D4, D2; GPIO output, labels **STEP_IN1 … STEP_IN4** | PE7, PE8, PE9, PE10, labels STEP_IN1 … 4 |
| EMG UART (wired option) | USART6 async 115200 8N1, RX PG9 (D0), global interrupt on | USART2, RX PA3 |
| LED | LD1 PB0 (default) or label LED_STATUS | LD4 PD12 |
| Linker | `_Min_Stack_Size = 0x2000` | same |

Static RAM is about 92 KB: filtered rings 48 KB, decoder work area 21 KB, models 9.5 KB, USB FIFOs 10 KB. With CubeMX's USB buffers and the stack it fits in 128 KB.

Keep CubeMX's default SysTick time base. If the HAL time base is a timer, set `BCI_OWN_HAL_CALLBACKS 1` in `board_config.h` (`install.py` detects this).

```powershell
python install.py --project "C:\path\to\CubeProject" --check
python install.py --project "C:\path\to\CubeProject"
```

The script copies `Core/Inc` and `Core/Src`, backs up anything it replaces, and adds these hooks, each inside a USER CODE block so CubeMX regeneration keeps them:

| File | Where | Hook |
|---|---|---|
| main.c | Includes | `#include "bci_app.h"` |
| main.c | USER CODE 2 | `bci_app_init();` |
| main.c | USER CODE 3 (the while loop) | `bci_app_poll();` |
| usbd_cdc_if.c | INCLUDE | `#include "bci_app.h"` |
| usbd_cdc_if.c | `CDC_Receive_FS`, USER CODE 6 | `bci_app_usb_rx(Buf, *Len);` before the re-arm |

`board_stm32.c` provides the TIM6 and UART callbacks.

Wiring:
- **28BYJ-48 + ULN2003.** Power the ULN2003 board from a separate 5 V supply (a 28BYJ-48 draws ~0.2 A with two coils on), with its GND joined to the board's GND.
- **Direction.** If the shaft turns the wrong way for "left = clockwise", tick *reverse motor* in the GUI.

## EMG (start / stop)

`EMG_Digitiser/EMG_Digitiser.ino` runs on a **battery-powered** ESP32 with an analog EXG/EMG board on the wrist flexors, sampling at 500 Hz. Its two outputs:

- **Wi-Fi (default):** UDP packets to the PC (port 4211). biopipe forwards the samples to the board over USB (`EMGI`). No wire touches the body side, so nothing else is needed for isolation.
- **Wired UART:** frames `A5 5A seq lo hi chk` into USART6/USART2. Use this only through a digital isolator (ISO7721, ADuM1201), each side powered by its own MCU and with no shared ground.

Either way, the detector runs on the STM32:
1. high-pass at 20 Hz, rectify, 5 Hz envelope;
2. a clench starts once the envelope has spent `min ms` above "on" without dropping below "off";
3. a second onset within `double ms` of the first release is a double.

A single is reported once that window has passed, so a double never starts the loop first. In EMG mode a silent EMG link stops the loop, and SPACE always stops it.

Set the thresholds in the GUI against the live envelope bar.

The detector's timing was tested on real muscle bursts from the EEG recordings, since the repo has no wrist-EMG recording yet. The jaw clenches in `amogh-mi-jaw` raise muscle-band power by only 0–19 % per cue, which is too weak for a threshold detector. Calibrate on real wrist EMG before relying on it.

Per Nihar's note: never connect electrodes on a person to anything USB- or mains-powered.

## Protocol (PIPE1)

**PC → MCU:** binary frames, a 4-byte tag followed by a fixed-size little-endian payload.

| Tag | Bytes | Payload |
|---|---|---|
| `EEG0` | 36 | u32 sample index (from 0 after `RST0`), 8 × f32 raw µV in the models' electrode order |
| `STAT` `RST0` `VER0` `MID0` | 0 | status, reset stream, version, model IDs |
| `CFG0` | 44 | `<BBBBHHHHHHHBBffffHHHH`: version 1, manual, invert, deliberate-error % (0 = none, the default), settle/MI/hold/event-timeout ms, step 0.1°, steps/s, steps/rev, emg enable, emg stream, veto, MI min P, EMG on/off, min-on ms, double ms, EMG Hz, EMG stale ms |
| `RUN0` | 1 | 1 start (refused in EMG mode), 0 stop (always) |
| `EVNT` | 8 | u32 move seq, u32 feedback-onset sample index |
| `MANU` | 1 | key mode: 1 left, 2 right |
| `MODB` / `MODC` / `MODE` | 21 / 68 / 4 | model upload: kind + size + 16-char ID / u32 offset + 64 bytes / CRC-32 (only while stopped) |
| `EMGI` | 4 | one f32 EMG sample (the PC-forwarded EMG path) |
| `TERR` `TMI0` `TFLT` `TFEA` | 4/4/5/1 | test commands: ErrP at an index, MI window ending at an index, filtered sample, last features |

**MCU → PC:** text lines `TAG:k=v,...`. Probabilities are in ppm and raw floats are 8 hex digits, so no float printf is needed.
- **Loop:** `START`, `STOP:src=…`, `STATE:s=…`, `MI:seq,side,pl,pr,end,us,move`, `MOVE:seq,dir,intended,flip,from,to,idx`, `ERRP:seq,p,verdict,ev,us,pos`.
- **EMG:** `CLENCH:type,used`, `EMG:env,act,fresh` (25 Hz).
- **Replies:** `VER`, `MID`, `CFG`, `MOD`, `STAT`, `OK:RESET`, `ERR:…`.

The board accepts an onset index from 25 samples before its move to 500 after it. Without one within the event timeout, the move is undone and there is no verdict.

## Changes to Nihar's code

- **`BCI_ErrP_USB/USB_DEVICE/App/usbd_cdc_if.c`.** `/* USER CODE END 6 */` sat above the re-arm (`SetRxBuffer`, `ReceivePacket`) and the `return`. CubeMX regeneration would have dropped the re-arm and stopped USB reception after the first packet. The marker now sits below the `return`.
- **Jacobi eigen-solver (TRIAL3 `bci_inference`), as reused here.** The 1e-14 convergence tolerance can never be met in float. Here the tolerance follows the precision: 1e-6 in float, 1e-14 in double.
- **No other changes.** His Ledoit-Wolf, tangent space, filter start-up (x − x0 from rest equals biopipe's steady-state start, since the band-pass has zero DC gain) and baseline code is used as written, made precision-generic.
