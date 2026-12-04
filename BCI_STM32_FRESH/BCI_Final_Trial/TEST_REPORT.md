# TRIAL3 validation report — 3 December 2026

Host CPU/GCC validation of the final patch (not STM32 hardware):

- `test_host.py`: 60/60 ErrP class agreement; max filter delta 6.4465875e-7 uV, MI filter delta 7.2592025e-7 uV, max ErrP feature delta 2.6210403e-7; probability delta 8.4106742e-8. Untrained MI blocked.
- `test_trials.py`: passed one-clench continuous operation, 2 s settle, exactly 500 MI samples, MI ignored during feedback, keep, veto to previous pose, 313-sample/1.25 s rest, no motion on Rest/low confidence, repeat without clench, second clench stop, stale and invalid gate/EEG, invalid event.
- `test_host_usb.py`: passed actual C parser with simulated HAL and fragmented 13-byte chunks, 550 samples, legacy protocol, sample gap guard.
- `test_host_mi.py`: 36/36 agreement with temporary synthetic logistic regression; max feature delta 1.6093254e-5, probability delta 6.6252497e-7. Exact Go-window extraction verified with 20 later samples. Actual C USB parser/state machine passed 2 complete MI/ErrP cycles and 1 Rest cycle from one clench using deterministic fixture classifier. These temporary models are NOT shipped or real EEG classifiers.
- Python syntax checked; installer check/install exercised on mock project using supplied older main.c and representative corrected CDC receive callback. Actual current project not available as a complete CubeIDE workspace.

Unverified: ARM build/link/stack/RAM, actual serial transfer, latency, real EEG classifier accuracy, actual GUI interaction/display timing, EXG hardware/electrical isolation, actuator. No physical output by default. Timing is sample-indexed with estimated cue onset, not hardware synchronization. Physical motion onset requires measurement. ErrP model trained on cursor feedback, may need physical feedback recalibration. MI confidence 0.70 is provisional. The software gate is not a safety-rated interlock.
