# BCI_Pipeline: the MI + ErrP loop on the STM32 ("PIPE1")

The covariance, tangent-space, filter start-up and baseline code is adapted from Nihar Joshi's TRIAL3 firmware (branch `stm32-mi-errp`). It is made precision-generic here, with the Jacobi tolerance following the precision (1e-6 in float, 1e-14 in double).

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

The models are trained in biopipe as before. The GUI exports them, checks that both use the same 8 electrodes in the same order, and uploads them over USB when the board's model ID differs (the ID is the first 16 hex digits of the `.joblib`'s SHA-256). `stm32_export.defaults_header()` can also compile them in. Details: [Models: uploaded at Arm, not flashed](#models-uploaded-at-arm-not-flashed).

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

## Boards and flashing

The `Core/` sources are the same for both boards. Only the CubeMX project around them differs (chip, clock, pins). `board_config.h` picks the EMG UART and the LED from the chip define CubeMX sets (`STM32F407xx` → USART2 / PD12, otherwise USART6 / PB0), so no code changes are needed. Build once per board: a `.elf` built for one board does not run on the other.

### CubeMX settings

| | NUCLEO-F446ZE | STM32F407G-DISC1 |
|---|---|---|
| RCC | HSE = BYPASS clock source (8 MHz from the ST-LINK MCO) | HSE = Crystal/Ceramic Resonator (8 MHz) |
| Clock | PLLM 4, PLLN 168, PLLP 2, PLLQ 7 → HCLK 168 MHz, USB 48 MHz; APB1 ÷4 = 42 MHz (timers 84), APB2 ÷2 = 84 MHz | PLLM 8, PLLN 336, PLLP 2, PLLQ 7 → same |
| SYS | Debug = Serial Wire; timebase = SysTick | same |
| USB | USB_OTG_FS Device_Only (PA11/PA12, connector CN13), VBUS sensing off; Middleware USB_DEVICE → Communication Device Class | USB_OTG_FS Device_Only (CN5) → CDC. The board defaults set **Host_Only + USB_HOST**: change to Device_Only and disable USB_HOST |
| 10 kHz tick | TIM6: PSC 83, ARR 99, NVIC "TIM6 global and DAC" on | same |
| Stepper (ULN2003 IN1-IN4) | PF12, PF13, PF14, PF15 = Zio D8, D7, D4, D2; GPIO_Output push-pull, initial Low, labels **STEP_IN1 … STEP_IN4** | PE7, PE8, PE9, PE10, labels STEP_IN1 … 4 |
| EMG UART (wired option) | USART6 async 115200 8N1, RX on **PG9 (D0)** (CubeMX defaults to PC7: click PG9 → USART6_RX), global interrupt on | USART2, RX PA3, global interrupt on |
| LED | LD1 PB0 (board default) or label LED_STATUS | LD4 PD12 (board default) |
| Linker | `_Min_Stack_Size = 0x2000` | same |

- The code drives whichever pins carry the labels STEP_IN1 … STEP_IN4. Without the labels the motor is disabled; `install.py --check` reports it.
- No wired EMG: leave the UART out and set `BCI_HAS_EMG_UART 0` in `board_config.h` (the installer warns). The Wi-Fi EMG path needs no STM32 pins.
- Discovery: if the board defaults added PC0 (`OTG_FS_PowerSwitchOn`, active low), set its initial level High, so the board does not drive 5 V onto CN5.
- Keep CubeMX's default SysTick time base. If the HAL time base is a timer, set `BCI_OWN_HAL_CALLBACKS 1` in `board_config.h` (`install.py` detects this).

Static RAM is about 92 KB: filtered rings 48 KB, decoder work area 21 KB, models 9.5 KB, USB FIFOs 10 KB. With CubeMX's USB buffers and the stack it fits in 128 KB.

### Flashing

The repo holds the firmware sources and `install.py`, not a CubeIDE project: CubeMX generates the HAL and startup code per board. These steps have not been run on a real board yet: the settings come from the boards' manuals and the code. Once per board:

1. STM32CubeIDE → **New STM32 Project → Board Selector** → NUCLEO-F446ZE or STM32F407G-DISC1. Accept "initialize all peripherals with their default mode".
2. Set the CubeMX settings above in the `.ioc`, then **Generate Code**.
3. In the linker script (`STM32F446ZETX_FLASH.ld` / `STM32F407VGTX_FLASH.ld`) set `_Min_Stack_Size = 0x2000;`. The installer warns about it but does not edit it.
4. Install the firmware into the project, from this folder:
   ```powershell
   python install.py --project "C:\path\to\CubeProject" --check
   python install.py --project "C:\path\to\CubeProject"
   ```
5. In CubeIDE: Refresh (F5), then **Project → Build**.
   - Use `-O2` (Project → Properties → C/C++ Build → Settings → MCU GCC Compiler → Optimization). `-O0` works, but the decoders run slower.
   - Keep the default FPU setting (fpv4-sp-d16, hard float): it runs the decoders on the FPU.
6. Plug in the **ST-LINK USB** (CN1 on both boards) and click **Run**; the first time, choose "STM32 C/C++ Application".
   - Or flash the `.elf` with STM32CubeProgrammer.
   - On the NUCLEO, you can also drag the `.bin` onto its USB drive.
   - Leave this cable in: it powers the board.
7. Plug a second cable into the **user USB** (NUCLEO CN13, Discovery CN5). Windows lists it as a COM port; no driver is needed.

### Running it

1. Install pyserial once (`pip install pyserial`), then start biopipe (`python main.py` in `biopipe/`).
2. **EEG → Config:** Source `cyton`, Cyton port = the dongle's COM port, **Apply & Save**. The board's COM port is a different one.
3. **EEG → Live → "MI + ErrP on the STM32":** pick the board's COM port and click Connect. It reports `PIPE1 · F446ZE` (or `F407DISCO`).
4. Pick an MI model and an ErrP model trained in biopipe on the same 8 electrodes (the GUI refuses a mismatch).
5. Choose the start/stop source (SPACE bar, or EMG wrist clench and its input) and the mode (MI or keys).
6. Click **Arm**: the models upload if the board's IDs differ, and the PC starts forwarding the EEG.
7. Start with SPACE or a single clench; stop with SPACE or a double clench.

First power-on:
1. Connect and arm.
2. In key mode with SPACE start, the arrow keys step the motor and the ULN2003 board's LEDs cycle.
3. Then switch to MI mode with the headset.

The `us=` field on every `MI:` and `ERRP:` line is the decode time measured on the board.

### Models: uploaded at Arm, not flashed

The firmware is flashed once. The trained models go over USB into the board's RAM each time you click **Arm**, so you can change models without rebuilding or reflashing.

When you click Arm:
1. **Export** (`biopipe/storage/stm32_export.py`). The GUI loads the MI and ErrP models you picked and converts each into a fixed-size float32 block that the firmware reads as-is (`Core/Inc/bci_model.h`). It refuses a pair that does not use the same 8 electrodes in the same order.
   - MI: 412 bytes (reference matrix 8×8, 36 weights, bias, which class is "right").
   - ErrP: 9,024 bytes (xDAWN filters 8×4, prototypes 8×250, reference matrix 12×12, 78 weights, bias).
2. **ID check.** The GUI asks the board which models it holds (`MID0`). A model's ID is the first 16 hex digits of its `.joblib` file's SHA-256; if the board already has that model, nothing is sent.
3. **Upload.** Otherwise the GUI sends `MODB` (type, size, ID), then `MODC` 64-byte chunks, then `MODE` with the CRC-32 of the block. The board checks:
   - the size;
   - that the chunks arrive in order;
   - the CRC;
   - the magic number (`BMI1` / `BEP1`), and that every value is finite.

   If a check fails, it replies `ERR:MOD_*` and that model stays empty. Uploads are refused while the loop is running.

The GUI then shows "on the board: MI … · ErrP …".

**Persistence.** The models live in RAM only (`Core/Src/bci_model.c`), so a reset or power-off clears them. The next Arm uploads them again automatically. The PC is connected anyway to stream the EEG.

**Optional: build the models into the firmware.**
1. Generate the header from Python with `stm32_export.defaults_header(pair)`, where `pair` comes from `export_pair(...)`. Save it as `Core/Inc/bci_model_defaults.h`.
2. In CubeIDE, add the symbol `BCI_HAVE_DEFAULT_MODELS` (Project → Properties → C/C++ Build → Settings → MCU GCC Compiler → Preprocessor).
3. Rebuild and flash.

The board then boots with those models, and Arm still replaces them over USB when you pick different ones. Checked with the real models (`amogh_mi_1st_trial_bal0.64`, `Amogh_cursor_bal0.84`): the compiled-in models come up with the same IDs and the same bytes as an upload. There is no GUI button or script for this yet; it only saves the upload step.

### Hooks added by install.py

The script copies `Core/Inc` and `Core/Src`, backs up anything it replaces, and adds these hooks, each inside a USER CODE block so CubeMX regeneration keeps them:

| File | Where | Hook |
|---|---|---|
| main.c | Includes | `#include "bci_app.h"` |
| main.c | USER CODE 2 | `bci_app_init();` |
| main.c | USER CODE 3 (the while loop) | `bci_app_poll();` |
| usbd_cdc_if.c | INCLUDE | `#include "bci_app.h"` |
| usbd_cdc_if.c | `CDC_Receive_FS`, USER CODE 6 | `bci_app_usb_rx(Buf, *Len);` before the re-arm |

`board_stm32.c` provides the TIM6 and UART callbacks.

### Wiring

- **28BYJ-48 + ULN2003.** IN1 … IN4 to STEP_IN1 … 4 (the board's 3.3 V outputs drive the ULN2003). Power the ULN2003 board from a separate 5 V supply (≥ 0.5 A; a 28BYJ-48 draws ~0.2 A with two coils on), with its GND joined to the board's GND.
- **Direction.** If the shaft turns the wrong way for "left = clockwise", tick *reverse motor* in the GUI.

## EMG (start / stop)

`EMG_Digitiser/EMG_Digitiser.ino` runs on a **battery-powered** ESP32 with an analog EXG/EMG board on the wrist flexors, sampling at 500 Hz. Its two outputs:

- **Wi-Fi (default):** UDP packets to the PC (port 4211). biopipe forwards the samples to the board over USB (`EMGI`). No wire touches the body side, so nothing else is needed for isolation.
- **Wired UART:** frames `A5 5A seq lo hi chk` into USART6/USART2. Use this only through a digital isolator (ISO7721, ADuM1201), each side powered by its own MCU and with no shared ground.

Flashing the ESP32:
1. Arduino IDE with the ESP32 board package; board "ESP32 Dev Module".
2. In the sketch, choose the output (`OUT_UDP` or `OUT_UART`).
   - For Wi-Fi, also set `SSID`, `PASSWORD` and `pc` = the PC's IP address (`ipconfig`).
   - Keep `FS = 500` and set "EMG Hz" in the GUI to the same value.
3. Upload over USB, then unplug USB and run it from its battery before attaching electrodes.
4. Wi-Fi: if the GUI's envelope bar stays flat, allow Python through Windows Firewall for UDP 4211 (Windows usually asks the first time).

Either way, the detector runs on the STM32:
1. high-pass at 20 Hz, rectify, 5 Hz envelope;
2. a clench starts once the envelope has spent `min ms` above "on" without dropping below "off";
3. a second onset within `double ms` of the first release is a double.

A single is reported once that window has passed, so a double never starts the loop first. In EMG mode a silent EMG link stops the loop, and SPACE always stops it.

Set the thresholds in the GUI against the live envelope bar.

The detector's timing was tested on real muscle bursts from the EEG recordings, since the repo has no wrist-EMG recording yet. The jaw clenches in `amogh-mi-jaw` raise muscle-band power by only 0–19 % per cue, which is too weak for a threshold detector. Calibrate on real wrist EMG before relying on it.

Never connect electrodes on a person to anything USB- or mains-powered.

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
