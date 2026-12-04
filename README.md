# Hybrid EEG / EMG BCI: motor imagery + error-related potentials on an STM32

The end-to-end system:

1. An OpenBCI Cyton headset (8 EEG channels) streams through its dongle to the PC.
2. The PC forwards the raw EEG to an STM32 (NUCLEO-F446ZE or STM32F407 Discovery) over USB.
3. The STM32 does the decoding on its FPU:
   - filters the EEG;
   - decodes left vs right **motor imagery** (MI) and turns a 28BYJ-48 stepper motor;
   - decodes the **error-related potential** (ErrP) after each move and undoes the moves it judges wrong.
4. A wrist clench, picked up by an ESP32 EMG digitiser, starts the loop (one clench) and stops it (two clenches). The SPACE bar does the same when no EMG is connected.
5. The PC app shows the board's decisions and the motor position.

![Block diagram](_DOCS/stm32_pipeline/stm32_architecture.png)

## Folders

| Folder | What it is | Start here |
|---|---|---|
| [`biopipe/`](biopipe/) | The PC app. It acquires from the Cyton, records labelled sessions and trains the MI and ErrP models. It also runs the live loops on the PC or on the STM32 (**EEG → Live → "MI + ErrP on the STM32"**). | [biopipe/README.md](biopipe/README.md) |
| [`BCI_STM32_FRESH/BCI_Pipeline/`](BCI_STM32_FRESH/BCI_Pipeline/) | The STM32 firmware: filters, MI and ErrP decoders, the loop, the EMG clench detector and the stepper driver. It also contains: <ul><li>the installer that puts the firmware into a CubeIDE project;</li><li>PC builds of the same C code, with tests on real recordings;</li><li>the ESP32 EMG digitiser sketch.</li></ul> | [README.md](BCI_STM32_FRESH/BCI_Pipeline/README.md): flashing, CubeMX/GPIO settings per board, wiring, running |
| [`_DOCS/`](_DOCS/) | Project documents: <ul><li>the project log;</li><li>the STM32 pipeline plan and block diagram;</li><li>MI validation on the public PhysioNet dataset;</li><li>two analysis PDFs, plus PDF build scripts in `_DOCS/source/`.</li></ul> | [PROJECT_LOG.md](_DOCS/PROJECT_LOG.md), [STM32 plan](_DOCS/stm32_pipeline/STM32_PIPELINE_PLAN.md) |
| [`EEG 3d printing files/`](EEG%203d%20printing%20files/) | 3D-print files for the EEG headset (`.3mf`, plus sliced `gcodes/`). | – |

## Quick start

PC app (it also runs without hardware on its synthetic source):

```powershell
cd biopipe
pip install -r requirements.txt
python main.py
```

For the STM32, follow [BCI_STM32_FRESH/BCI_Pipeline/README.md](BCI_STM32_FRESH/BCI_Pipeline/README.md):
1. Create a CubeIDE project per board.
2. Run `install.py`.
3. Build and flash.
4. Connect the board in the PC app; the trained models upload when you click Arm.

To check the firmware's C code against the Python models without a board, run these from `BCI_STM32_FRESH/BCI_Pipeline/` (needs gcc):

```powershell
python Host/build_host.py
python Tests/test_parity_real.py
python Tests/test_loop_real.py
```
