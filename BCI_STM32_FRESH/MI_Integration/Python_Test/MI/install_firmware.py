"""Copy the MI patch into an existing BCI_ErrP_USB project after checking its hooks.
Run with --apply only after backing up / committing your project. No build or flash is performed.
"""
from pathlib import Path
import argparse, json, re, shutil, hashlib
from datetime import datetime
from mi_train import MODELS
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(); p.add_argument('--project',type=Path,required=True); p.add_argument('--patch',type=Path,required=True); p.add_argument('--run',type=Path); p.add_argument('--apply',action='store_true'); a=p.parse_args()
    project=a.project.resolve(); patch=a.patch.resolve(); run=a.run or MODELS/(MODELS/'latest.txt').read_text().strip()
    mainc=project/'Core/Src/main.c'; callback=project/'USB_DEVICE/App/usbd_cdc_if.c'
    if not mainc.is_file() or not callback.is_file(): raise SystemExit('Wrong CubeIDE project path: missing main.c or usbd_cdc_if.c')
    if not re.search(r'\berrp_cdc_poll\s*\(\s*\)\s*;',mainc.read_text(errors='replace')): raise SystemExit('Missing errp_cdc_poll() hook; see README')
    if not re.search(r'\berrp_cdc_feed\s*\(\s*Buf\s*,\s*\*\s*Len\s*\)',callback.read_text(errors='replace')): raise SystemExit('Cannot verify USB callback hook; see README')
    for x in ['Core/Src/errp_inference.c','Core/Inc/errp_weights.h','Core/Inc/errp_cdc.h']:
        if not (project/x).is_file():raise SystemExit(f'Missing existing ErrP file {x}')
    report=json.loads((run/'manifest.json').read_text()); job=run/(report['best_mcu']+'.joblib'); mid=hashlib.sha256(job.read_bytes()).hexdigest()[:16]
    model=run/'mi_model.c'
    if mid!=report['model_id'] or f'"{mid}"' not in model.read_text():raise SystemExit('Model ID mismatch; retrain/export')
    pairs=[(patch/'Core/Src/errp_cdc.c',project/'Core/Src/errp_cdc.c'),(patch/'Core/Inc/mi_model.h',project/'Core/Inc/mi_model.h'),(model,project/'Core/Src/mi_model.c')]
    for src,dst in pairs:
        if not src.is_file() or not dst.parent.is_dir():raise SystemExit(f'Missing path: {src} or {dst.parent}')
        print(f'{src} -> {dst}')
    if not a.apply:print('Dry run only. Add --apply to copy files.');return
    backup=project.parent/(project.name+'_MI_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for src,dst in pairs:
        if dst.exists():
            b=backup/dst.relative_to(project); b.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(dst,b)
    for src,dst in pairs: shutil.copy2(src,dst)
    print(f'Backup of replaced files: {backup}. Refresh CubeIDE, clean/build, flash. Existing ErrP model and main.c unchanged.')
if __name__=='__main__':main()
