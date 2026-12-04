# Local software verification

Tests performed with synthetic signals only; no synthetic model or training data is included in the deliverable.

- Python syntax compilation: passed.
- Tkinter startup and simulated acquisition/calibration: passed (18 synthetic trials, 90 windows, 500 samples x 8 channels each).
- Grouped training and serialization: all ten core candidates fitted on a small synthetic test; no candidate skipped. XGBoost optional candidate not included in this test.
- C99 export compiled using host GCC for all eight deployable classifiers. On 60 vectors per model, 60/60 class agreements each. Maximum absolute Python/C probability difference among the tested models: 1.78e-7. This is a software parity test, not STM32 or real EEG accuracy.
- USB CDC parser compiled against mock HAL and CDC APIs, using the user's actual ErrP classifier and weights. Passed fragmented legacy ErrP request/response, fragmented MI handshake, untrained model rejection and partial-frame timeout recovery.

Local packages: NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3. BrainFlow and pyserial not installed in the test environment; hardware transport tests are pending. No ARM compiler available. No real calibration data or pretrained MI models supplied. Build and flash the selected real model using STM32CubeIDE on Windows.
