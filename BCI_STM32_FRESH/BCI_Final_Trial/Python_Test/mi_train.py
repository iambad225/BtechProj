"""Train from NEW calibration windows saved by the live GUI, never historical CSVs."""
from pathlib import Path
from datetime import datetime
import json, argparse, importlib.util, csv
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from mi_features import CHANNELS,CLASSES,FS,WIN,STEP,MITransform,describe_many
from mi_models import make, splits, GroupStack, DEPLOYABLE
from mi_export import export_model

HERE=Path(__file__).resolve().parent
MODELS=HERE/'models'
BASE=('LDA','LogReg','SVM-linear','SVM-RBF','RF','ExtraTrees','GradientBoost','SoftVoting','Stacking','TwoStageLogReg')
MCU=(*DEPLOYABLE,'Stacking')

def train(path,progress=print,root=MODELS,include_xgb=True):
    path=Path(path); root=Path(root)
    with np.load(path,allow_pickle=False) as d:
        X=d['windows']; y=d['labels'].astype(int); g=d['groups']; channels=tuple(d['channels'].tolist())
        if str(d['format'].item())!='mi-cal-v1' or channels!=CHANNELS or int(d['fs'])!=FS or int(d['win'])!=WIN or int(d['step'])!=STEP:
            raise ValueError('Calibration format/montage mismatch; use the new GUI')
    if X.shape!=(len(y),WIN,8) or len(g)!=len(y) or not np.isfinite(X).all() or set(y)!={0,1,2}: raise ValueError('Invalid calibration data')
    counts=[len(np.unique(g[y==i])) for i in range(3)]
    if min(counts)<6: raise ValueError('Record at least 6 usable trials per class (12+ recommended)')
    names=list(BASE)
    if include_xgb and importlib.util.find_spec('xgboost'): names.append('XGBoost')
    progress('Computing covariance and mu/beta features…'); c,b=describe_many(X)
    cv=list(splits(y,g,k=4)); oof={n:np.full((len(y),3),np.nan) for n in names}; failed={}
    def fit(name,t,idx):
        if name=='Stacking': return GroupStack().fit_descriptors(c[idx],b[idx],y[idx],g[idx],t)
        return make(name).fit(t.transform(c[idx],b[idx]),y[idx])
    for fold,(tr,te) in enumerate(cv,1):
        t=MITransform().fit(c[tr],b[tr]); z=t.transform(c[te],b[te]); assert not set(g[tr])&set(g[te])
        for name in names:
            if name in failed: continue
            progress(f'CV {fold}/{len(cv)}: {name}')
            try: oof[name][te]=fit(name,t,tr).predict_proba(z)
            except Exception as e: failed[name]=str(e); progress(f'{name} skipped: {e}')
    rows=[]; details={}
    for name in names:
        if name in failed or not np.isfinite(oof[name]).all(): continue
        p=oof[name].argmax(axis=1)
        # Trial-level score averages probabilities across windows from the held-out trial.
        ids=np.unique(g); yt=np.array([y[g==i][0] for i in ids]); yp=np.array([oof[name][g==i].mean(axis=0).argmax() for i in ids])
        row={'name':name,'balanced_accuracy':float(balanced_accuracy_score(y,p)),'accuracy':float(accuracy_score(y,p)),
             'macro_f1':float(f1_score(y,p,average='macro')),'trial_balanced_accuracy':float(balanced_accuracy_score(yt,yp)),'deployable':name in MCU}
        rows.append(row); details[name]={'window_confusion':confusion_matrix(y,p,labels=[0,1,2]).tolist(), 'trial_confusion':confusion_matrix(yt,yp,labels=[0,1,2]).tolist(), 'per_class':classification_report(y,p,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)}
    rows.sort(key=lambda r:(r['balanced_accuracy'],r['macro_f1'],r['trial_balanced_accuracy']),reverse=True)
    if not rows: raise RuntimeError('All candidates failed')
    run=root/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); run.mkdir(parents=True)
    t=MITransform().fit(c,b); fitted={}; full=np.arange(len(y))
    for row in list(rows):
        name=row['name']; progress(f'Final fit: {name}')
        try:
            m=fit(name,t,full); target=run/f'{name}.joblib'
            joblib.dump({'format':'mi-model-v1','name':name,'transform':t,'classifier':m,'channels':CHANNELS,'fs':FS,'win':WIN,'step':STEP},target)
            fitted[name]=m
        except Exception as e: failed[name]=str(e); rows.remove(row)
    if not rows: raise RuntimeError('No model fitted')
    best_pc=rows[0]['name']; best_mcu=None; model_id=None
    for row in rows:
        name=row['name']
        if not row['deployable']: continue
        try:
            model_id=export_model(fitted[name],run/f'{name}.joblib',run/'mi_model.c'); best_mcu=name; break
        except Exception as e: row['deployable']=False; failed[name+' C export']=str(e)
    if best_mcu is None: raise RuntimeError('No model could be exported')
    features=t.transform(c,b); ids=np.linspace(0,len(y)-1,min(60,len(y)),dtype=int)
    np.savez_compressed(run/'parity_vectors.npz',features=features[ids],probabilities=fitted[best_mcu].predict_proba(features[ids]),model_id=model_id)
    report={'format':'mi-report-v1','classes':CLASSES,'channels':CHANNELS,'fs':FS,'window_samples':WIN,'step_samples':STEP,
            'calibration':path.name,'trials_per_class':counts,'windows':len(y),'folds':len(cv),'ranking':rows,'best_pc':best_pc,'best_mcu':best_mcu,'model_id':model_id,'details':details,'skipped':failed,
            'note':'Model selection uses grouped CV on fresh calibration. Scores are not an independent session test; parity vectors are not accuracy data.'}
    (run/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (run/'leaderboard.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    root.mkdir(exist_ok=True); (root/'latest.txt').write_text(run.name,encoding='utf-8')
    progress(f'Finished. PC: {best_pc}; STM32: {best_mcu}.'); return run,report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('calibration',type=Path); p.add_argument('--no-xgboost',action='store_true'); a=p.parse_args()
    run,report=train(a.calibration,include_xgb=not a.no_xgboost); print(run)
