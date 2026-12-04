"""Install final timed-trial patch into the *current* CubeIDE project. Does not overwrite main.c
with the older uploaded file; removes only the exact previously added servo sweep.
"""
from pathlib import Path
from datetime import datetime
import argparse,re,shutil
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--project',required=True,type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
root=a.project.resolve();main=root/'Core/Src/main.c';usb=root/'USB_DEVICE/App/usbd_cdc_if.c'
if not main.is_file() or not usb.is_file() or not (root/'Core/Inc').is_dir():raise SystemExit('Not the BCI_ErrP_USB CubeIDE project folder')
s=main.read_text();u=usb.read_text()
if 'errp_cdc_poll();' not in s or 'errp_cdc.h' not in s:raise SystemExit('Missing existing errp_cdc integration; do not install until repaired')
if not all(x in u for x in ('errp_cdc_feed(', 'USBD_CDC_ReceivePacket(', 'return (USBD_OK)')):raise SystemExit('USB receive callback needs the previously fixed feed, rearm and return')
# Verify actual callback (not a forward declaration / unrelated callback).
m=re.search(r'static\s+int8_t\s+CDC_Receive_FS\s*\([^;{}]*\)\s*\{([^}]+)\}',u,re.S)
if not m or not all(x in m.group(1) for x in ('errp_cdc_feed(', 'USBD_CDC_SetRxBuffer(', 'USBD_CDC_ReceivePacket(', 'return')):raise SystemExit('CDC_Receive_FS must contain feed, rearm and return')
pat=r'static\s+uint32_t\s+lastMove\s*=\s*0\s*;\s*static\s+uint8_t\s+servoState\s*=\s*0\s*;\s*const\s+uint16_t\s+positions\[\]\s*=\s*\{45,\s*90,\s*135,\s*90\}\s*;\s*if\s*\(HAL_GetTick\(\)\s*-\s*lastMove\s*>=\s*2000\)\s*\{[^{}]*\}'
updated,n=re.subn(pat,'/* Temporary servo sweep removed by timed-trial installer. */',s)
if 'lastMove' in updated or 'servoState' in updated:raise SystemExit('Unrecognized sweep. Remove it manually from USER CODE BEGIN 3 before installation.')
if '#define BCI_ENABLE_PWM 1' in (HERE/'Core/Inc/bci_controller.h').read_text():
    if 'MX_TIM3_Init();' not in s or 'HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_1)' not in s or not re.search(r'(?m)^void\s+Servo_SetAngle\s*\(',s):
        raise SystemExit('Physical PWM requires latest TIM3 and global Servo_SetAngle in main.c; keep PWM=0 until verified')
print('Project:',root,'; removed sweep:',n,'; TIM3:', 'MX_TIM3_Init' in s)
files=list((HERE/'Core/Src').glob('*.c'))+list((HERE/'Core/Inc').glob('*.h'))
for f in files: print('  ',f.relative_to(HERE))
if a.check:
    print('Check only: no files modified.')
    raise SystemExit(0)
bak=root.parent/(root.name+'_TRIAL3_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));bak.mkdir()
for f in [main,usb]+[root/f.relative_to(HERE) for f in files]:
    if f.is_file():
        dst=bak/f.relative_to(root);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst)
for f in files: shutil.copy2(f,root/f.relative_to(HERE))
if updated!=s:main.write_text(updated)
print('Installed. Existing overwritten files backed up to:',bak)
print('Refresh project (F5), Project > Clean, then Build. Keep servo disconnected. Do not regenerate CubeMX.')
