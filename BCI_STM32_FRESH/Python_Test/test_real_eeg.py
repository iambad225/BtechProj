"""Offline ErrP validation: recorded Cyton EEG -> PC features -> STM32 USB CDC.
Run: python test_real_eeg.py COM9
Requires CSV, model_features.py, stm32_link.py and errp_model.npz in same folder.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from model_features import CausalFilter, feature_from_filtered_epoch, pc_probability
from stm32_link import STM32Link

HERE = Path(__file__).resolve().parent
CSV = HERE / 'eeg_amogh-errp-trial-9-cursor_20261111_121431.csv'
CHANNELS = ['Fz','FC5','FC6','C3','Cz','C4','P3','P4']
FS = 250
PRE = 50   # -0.2 seconds
POST = 200 # +0.8 seconds


def main(port):
    df = pd.read_csv(CSV)
    required = CHANNELS + ['label']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing CSV columns: {missing}')
    raw = df[CHANNELS].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError('EEG CSV contains NaN or infinite values')

    # Apply model's causal 1-10 Hz filter to the continuous signal ONCE,
    # then epoch. Do not prefilter the data separately.
    filtered = CausalFilter(fs=FS).process(raw)
    events = np.flatnonzero(df['label'].isin(['correct','error']).to_numpy())
    print(f'Found {len(events)} labeled event markers')
    print('Epoch window: -0.2 to +0.8 seconds (250 samples)')
    print('WARNING: assumes CSV EEG samples are raw, not already filtered.')
    print('WARNING: assumes model class 0=correct, 1=error; verify label encoding.')

    rows = []
    link = STM32Link(port).open()
    try:
        for idx in events:
            start, stop = idx - PRE, idx + POST
            if start < 0 or stop > len(df):
                print(f'SKIP event at row {idx}: incomplete epoch')
                continue
            label = str(df.iloc[idx]['label'])
            features = feature_from_filtered_epoch(filtered[start:stop])
            pc = pc_probability(features)
            mcu_label, mcu_prob = link.predict(features)
            delta = abs(pc - mcu_prob)
            rows.append({'row': int(idx), 'true_label': label,
                         'pc_p1': pc, 'mcu_p1': mcu_prob,
                         'mcu_class': mcu_label, 'delta': delta})
            print(f'{len(rows):02d} true={label:7s} PC={pc:.6f} '
                  f'MCU={mcu_prob:.6f} class={mcu_label} delta={delta:.3g}')
    finally:
        link.close()

    if not rows:
        raise RuntimeError('No complete epochs were extracted')
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'real_eeg_results.csv', index=False)
    print('\n--- RESULTS ---')
    print(f'Epochs tested: {len(out)}')
    print(f'Max PC-MCU probability difference: {out.delta.max():.8g}')
    print(f'Numerical parity (max delta <= 0.005): {"PASS" if out.delta.max() <= 0.005 else "FAIL"}')
    print('Predicted MCU class counts:')
    print(out.mcu_class.value_counts().sort_index().to_string())
    # Only compute class accuracy if model encoding is verified.
    print('Accuracy not reported: confirm model class-to-label mapping and EEG preprocessing first.')
    print('Saved detailed results to real_eeg_results.csv')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python test_real_eeg.py COM9')
    main(sys.argv[1])
