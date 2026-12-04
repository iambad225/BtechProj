# Motor imagery integration — Cyton + STM32F407

This is an **add-on**, not a replacement for your existing ErrP or biopipe project. It adds three-state MI calibration, classifier comparison, live PC inference, and C export for real STM32 inference over the existing native USB CDC port.

**No pretrained MI model is supplied.** You said the historical CSV data is not clean. The GUI records fresh labelled EEG, saves filtered windows in NPZ format and trains real `.joblib` models from these. The firmware template refuses to predict until a trained model is installed. No old CSV files are read. The CSV leaderboard is an output report only.

## A. Copy the folders

Extract this ZIP. Copy `Python_Test/MI/` into your existing `C:/BCI_STM32_FRESH/Python_Test/` and `Firmware_Patch/` into `C:/BCI_STM32_FRESH/`. Copy this README there as `README_MI.md` if desired. Do not replace `Python_Test` or the existing CubeIDE project wholesale.

Expected layout:

```text
C:/BCI_STM32_FRESH/
  BCI_ErrP_USB/           # existing CubeIDE project, untouched until section D
  Python_Test/
    live_errp_gui_cursor_matched.py    # existing
    model_features.py                   # existing
    stm32_link.py                       # existing
    errp_model.npz                      # existing
    MI/                                 # new
      live_mi_gui.py
      mi_features.py
      mi_quality.py
      mi_models.py
      mi_train.py
      mi_export.py
      mi_stm32_link.py
      install_firmware.py
      test_mi_stm32.py
      requirements.txt
      calibration/                      # generated
      models/                           # generated
  Firmware_Patch/Core/Inc/mi_model.h
  Firmware_Patch/Core/Src/errp_cdc.c
  Firmware_Patch/Core/Src/mi_model.c     # untrained template; DO NOT use for actual MI
```

Use the actual path on your PC (you also copied a version to `C:/COEP/SEM_5/BCIProj/v2_Nov/BtechProj_v2/BCI_STM32_FRESH`). Do not accidentally patch one copy and run the other.

## B. Run live acquisition and fresh calibration (no STM32 change yet)

Use Git Bash in Windows. Python 3.11 or 3.12 is a reasonable starting environment; the local software tests used the installed Linux Python environment (see TEST_REPORT.md). Tkinter comes with the normal Windows Python installer.

```bash
cd /c/BCI_STM32_FRESH/Python_Test/MI
python -m pip install -r requirements.txt
# Optional: add XGBoost to the comparison (PC-only)
python -m pip install xgboost
python live_mi_gui.py
```

Use battery-powered Cyton, PC mode and its RF dongle. Close OpenBCI GUI, ErrP GUI and any other application using COM7. Verify actual COM numbers in Device Manager. Follow the established OpenBCI electrical safety guidance; never directly connect electrodes to the mains-powered laptop/STM32. Keep the Cyton wireless and battery-powered.

Physical channel mapping, from the supplied eeg.yaml (zero-based index -> physical input):

| Index | Cyton input | Electrode |
|---|---|---|
| 0 | 1 | Fz |
| 1 | 2 | FC5 |
| 2 | 3 | FC6 |
| 3 | 4 | C3 |
| 4 | 5 | Cz |
| 5 | 6 | C4 |
| 6 | 7 | P3 |
| 7 | 8 | P4 |

Reference A1, bias A2. Maintain the same wiring, sample rate and gains for calibration and inference. If you change the montage, recalibrate and update the configured channel mapping before use.

1. Click **Connect Cyton** (default COM7). Wait for a stable sample counter and good signal status across channels.
2. Set trials/class (12 default, at least 6 usable per class; 20+ recommended for better comparison). Click **1. Record calibration**.
3. During the preparation cue, relax. During the 5-second Rest/Left/Right cue, follow the instruction: keep eyes open, hands still and imagine the corresponding wrist/hand movement. Do not physically move the wrist or clench. The order is randomized in blocks of three. The first second of each cue is discarded. Each valid trial contributes five overlapping two-second windows (0.5 s stride). If the raw quality check reports railed/flat/near-rail, that trial is rejected. A complete stream interruption stops calibration; reconnect and repeat.
4. After completion, click **2. Train / compare**. The run saves the labelled windows into `calibration/mi_*.npz` and models into a timestamped `models/` subfolder. The models are not trained on the STM32.
5. Choose **PC** in the inference dropdown, choose any trained model, and click **3. Start live predictions**. The GUI produces a new result about every 0.5 s (after its initial two-second window). Test rest, left and right, with no keyboard inputs. The probabilities are estimates, not proof of correct intent. The current GUI displays predictions, not motor commands.

## C. Model comparison and output files

All candidates use the same causal 4th-order Butterworth 8–30 Hz filter and 500 x 8 sample window. The laptop computes a 54-dimensional feature vector: 36 Ledoit–Wolf covariance tangent-space entries, 16 log mu/beta powers, 2 C3/C4 lateralization features. The Riemannian reference and scaler are fitted only on training folds. The code follows the original biopipe model's causal filtering / tangent-space idea, but the added bandpowers and scaling are deliberate new design choices; CSP is not included in this first package.

- LDA (shrinkage), logistic regression, linear and RBF SVM
- Random forest, Extra Trees, gradient boosting
- Soft voting (LDA + LR + Extra Trees)
- Stacking (same three base learners; group-separated inner training, LR meta-learner)
- Two-stage logistic regression (rest vs MI, then left vs right; combines stage probabilities)
- Optional XGBoost (if installed; PC only)

Grouped 4-fold CV on fresh calibration trials keeps every overlapping window from the same trial together. The features are fit inside each fold, and stacking uses additional inner grouped folds. The leaderboard reports overall accuracy, balanced accuracy, macro F1, trial-balanced accuracy. Selection prioritizes balanced accuracy then macro F1 then trial-balanced accuracy. The chosen PC winner and best C-exportable model can differ. SVM and XGBoost are PC-only here. The other eight candidates have C exporters. The CV scores are model-selection estimates, not independent-session or true online accuracy. SVM probability calibration uses scikit-learn's internal procedure within each outer training split; its probabilities may be poorly calibrated.

`models/<run>/` contains each successful candidate's `.joblib` (classifier + matching transform), `leaderboard.csv`, `manifest.json` (class reports, confusion matrices, metrics, best models), `mi_model.c` (best C-exportable candidate), and `parity_vectors.npz` (feature vectors and reference probabilities). `models/latest.txt` points to the current run. Load only trusted joblib files. To retrain from a fresh calibration file without the GUI: `python mi_train.py calibration/<file>.npz`. Use `--no-xgboost` to skip optional XGBoost. Each run is separate, so the old model is retained.

## D. Integrate on STM32 (only after training)

Existing `main.c` calls `errp_cdc_poll()` in its main loop. The original USB receive callback is expected to call `errp_cdc_feed(Buf,*Len)`, but `usbd_cdc_if.c` and the `.ioc` were not provided. The installer checks that both hooks exist and stops if they do not. It does not regenerate CubeMX code or edit `main.c`. The new CDC parser preserves `ERPP` / `PRED:...,PPM:...` and also handles `MIQ1` and `MIP1`. Do **not** call both separate receive parsers on the same byte stream.

Back up / commit your existing CubeIDE project first, and stop the live GUI. Run these from `Python_Test/MI`:

```bash
# dry run: verifies both hooks, matching model ID, and file locations
python install_firmware.py --project ../../BCI_ErrP_USB --patch ../../Firmware_Patch
# actually copy files only after checking the dry-run paths
python install_firmware.py --project ../../BCI_ErrP_USB --patch ../../Firmware_Patch --apply
```

This copies only three files: replaces `Core/Src/errp_cdc.c`, adds `Core/Inc/mi_model.h`, copies the **trained** `models/<run>/mi_model.c` to `Core/Src/mi_model.c`. A backup of overwritten files is made outside the CubeIDE project. Original ErrP weights/inference, USB hardware configuration and `main.c` stay unchanged. Do not add the backup to Git. If the installer reports a missing hook, check these lines manually (in CubeMX USER CODE blocks; preserve the receive re-arm code):

```c
/* USB_DEVICE/App/usbd_cdc_if.c, in CDC_Receive_FS() */
#include "errp_cdc.h"  /* in include block */
errp_cdc_feed(Buf, *Len); /* inside existing receive function before rearm */
/* Core/Src/main.c, existing while(1) */
errp_cdc_poll();
```

In STM32CubeIDE, refresh the existing `BCI_ErrP_USB` project, Project > Clean, then Build Project. Verify generated `mi_model.c` is included in the build. Check flash/RAM usage in the build report. Large models are bounded by tree depth and count, but only the actual target build establishes resource usage. Flash with CN1 (ST-LINK); CN5 is the native USB CDC data connection. The port was COM9 previously; verify it after flash. No `.ioc` changes should be required if ErrP USB already works. The original `test_stm32.py COM9` should still work.

Run `python test_mi_stm32.py COM9` before live MI (GUI closed or stopped and serial port released). It tests numerical parity using generated feature vectors, not old CSVs or new accuracy measurements. It expects all classes to agree and max probability difference <= 0.005. If it fails, stop and investigate before using MCU predictions.

Reopen `python live_mi_gui.py`, connect Cyton, load latest models, select STM32, click **Start live predictions**. STM32 mode automatically selects the matching exported model and checks its ID over USB before predicting; it fails closed on mismatch, no silent fallback to PC. Laptop computes the feature vector and PC reference probabilities, sends 54 float32 values + sequence ID, and STM32 returns three probabilities and class. Display shows PC–MCU max delta and USB/MCU round-trip latency (not total BCI latency). Initial 2 s data window + preprocessing + serial latency are separate. Retraining generates a new ID; repeat firmware installation/build/flash before using the new model on STM32. PC mode requires no STM32.

## E. Important limitations

- No live EEG was available to this environment, so no honest pretrained MI `.joblib` or accuracy figure can be supplied. Train on the participant's fresh data first.
- Local tests exercised Python training and C export on artificial signals, and CDC with mocked HAL. Neither an ARM cross-build nor live USB/EEG hardware was available. Verify on the actual board.
- The GUI uses software cue timing and continuous filter state, with a one-second cue guard. It does not detect every dropped Cyton packet, validate impedance, or implement independent-session testing. Signal quality only checks basic flat/rail/near-rail conditions; eye/muscle artifacts can still affect predictions. Do a separate fresh cued evaluation after training before interpreting performance.
- No UGV actuator output; no ErrP/MI simultaneous GUI acquisition. Both protocols can exist in the same firmware, but the separate applications cannot simultaneously open COM7/COM9. Fusing MI and ErrP into one control pipeline is a later step.
- `MI/.gitignore` excludes generated calibration and model files for privacy and to avoid committing test data. Share trained artifacts only with consent; if a teammate wants to use a particular model, transfer its matching `.joblib`, manifest, generated C and parity vectors securely, or retrain on that person. Commit code on your feature branch, not accidental data or backups.
