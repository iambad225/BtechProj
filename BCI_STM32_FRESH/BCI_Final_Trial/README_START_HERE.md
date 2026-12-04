# BCI FINAL — timed MI + ErrP + EXG loop (TRIAL3)

This package replaces BCI_Embedded_V2. Use **HOW_TO_IMPLEMENT.pdf** in this folder. Do not mix Python or firmware files with the older ZIP. Existing CubeIDE project BCI_ErrP_USB is still needed: this is a source patch, not a standalone CubeMX project. No pretrained MI model is shipped; train fresh. Existing ErrP parameters are supplied and unchanged.

## Quick start (Git Bash)

```
cd /c/BCI_STM32_FRESH/BCI_Final_Trial
python -m pip install -r Python_Test/requirements.txt
python install.py --project "C:/BCI_STM32_FRESH/BCI_ErrP_USB" --check
python install.py --project "C:/BCI_STM32_FRESH/BCI_ErrP_USB"
```
Refresh, clean, build, flash existing CubeIDE project. Use Release or Debug with -O2 (no -ffast-math); check map/RAM, latency. Keep PWM=0, faulty servo and EXG disconnected.

```
cd Python_Test
python test_hardware.py --port COM9
python live_bci.py --mode errp --cyton COM7 --stm COM9
```
Close ErrP GUI; collect and train MI with `python live_mi_gui.py` (PC only). 20 trials/class recommended, 2 s Go cue each. Close GUI. Run `python deploy_latest_mi.py`, reinstall from package root, clean/build/flash, then:

```
cd Python_Test
python test_hardware.py --port COM9 --latest-mi
python test_trial_hardware.py --port COM9
python live_bci.py --mode combined --cyton COM7 --stm COM9 --simulate-exg
```
One simulated clench (hold 0.5s/release) starts automatic trials. Stop or second clench locks. GUI prompts random left/right; add `--free-choice` for unprompted operation (no ground-truth label). No physical movement by default. To use actual EXG, follow PDF isolation/calibration procedure and replace `--simulate-exg` with `--exg-ip IP --high HIGH --low LOW`. Physical actuation requires reviewed isolated EMG hardware, separate bench validation, `BCI_ENABLE_PWM 1`, reinstallation/reflash and explicit `--physical` option. No human-connected electrodes on USB-powered hardware. Not a safety-rated controller.

## Software tests (GCC on PATH, no hardware)
From Python_Test: `python test_host.py`, `python test_trials.py`, `python test_host_usb.py`, `python test_host_mi.py`. Last test uses a temporary synthetic model and fixture classifier only; never deploy them. See TEST_REPORT.md. Actual ARM compile, USB timing, GUI rendering and live performance are not validated here.

## Files
Core/Src, Core/Inc: complete firmware patch. `eeg_pipeline.c`, `eeg_math.c`: continuous raw EEG filtering, exact Go-indexed MI window, event-indexed ErrP. `bci_controller.c`: state machine. `errp_cdc.c`: protocol. `live_bci.py`: master GUI; all final inference on MCU. `live_mi_gui.py`: acquisition/calibration and PC preview only. `deploy_latest_mi.py`: export matching MI classifier and transform. `exg_interlock.py`: receiver. `EXG_ESP32_BENCH`: **bench only** wireless envelope sender. `test_hardware.py`: numerical parity; `test_trial_hardware.py`: timed smoke test. Model parameters are derived from existing supplied ErrP NPZ. Keep local recordings/models private unless consent permits sharing.
