"""Run FIRST: no Cyton, no electrodes. Example: python test_stm32.py COM9"""
import sys
import numpy as np
from stm32_link import STM32Link
from model_features import feature_from_filtered_epoch, pc_probability
if len(sys.argv) != 2:
    raise SystemExit('Usage: python test_stm32.py COM9 (use your NEW USB CDC COM port)')
link = STM32Link(sys.argv[1]).open()
try:
    rng = np.random.default_rng(2026)
    for i in range(10):
        # Synthetic filtered-like epochs for mathematical parity only.
        ep = rng.normal(0, 15, size=(250,8))
        features = feature_from_filtered_epoch(ep)
        ref = pc_probability(features)
        label, pmcu = link.predict(features)
        delta = abs(ref-pmcu)
        print(f'{i+1:02d} PC={ref:.6f} MCU={pmcu:.6f} class={label} delta={delta:.6g}')
        if delta > 0.005:
            raise RuntimeError('STOP: MCU output differs from exported model')
    print('PASS: STM32 executes the real ErrP classification weights')
finally:
    link.close()
