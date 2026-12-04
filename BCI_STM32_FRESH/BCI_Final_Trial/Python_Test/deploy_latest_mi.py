"""Export best MCU model from the latest completed local MI calibration."""
import json
from mi_train import MODELS
from export_parameters import generate_mi,generate_errp
run=MODELS/(MODELS/'latest.txt').read_text().strip()
meta=json.loads((run/'manifest.json').read_text())
path=run/(meta['best_mcu']+'.joblib')
generate_errp();generate_mi(path)
print('Model:',path)
print('Next: reinstall, clean/build/flash, then run test_hardware.py --port COM9 --mi-joblib with the above path.')
