"""Classifier candidates and grouped-trial splits. No CSV data used."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from mi_features import MITransform

DEPLOYABLE=('LDA','LogReg','RF','ExtraTrees','GradientBoost','SoftVoting','TwoStageLogReg')

def splits(y,g,k=4):
    ids=np.unique(g)
    labels=np.array([y[g==i][0] for i in ids])
    if any(len(np.unique(y[g==i]))!=1 for i in ids): raise ValueError('A trial has mixed labels')
    counts=np.bincount(labels,minlength=3)
    if min(counts)<2: raise ValueError('Need at least two complete trials per class')
    k=min(k,int(min(counts)))
    for tr,te in StratifiedKFold(k,shuffle=True,random_state=42).split(ids,labels):
        yield np.flatnonzero(np.isin(g,ids[tr])),np.flatnonzero(np.isin(g,ids[te]))

def make(name,n=3):
    if name=='LDA': return LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.ones(n)/n)
    if name=='LogReg': return LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42)
    if name=='SVM-linear': return SVC(kernel='linear',probability=True,class_weight='balanced',random_state=42)
    if name=='SVM-RBF': return SVC(kernel='rbf',probability=True,class_weight='balanced',random_state=42)
    if name=='RF': return RandomForestClassifier(n_estimators=40,max_depth=5,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1)
    if name=='ExtraTrees': return ExtraTreesClassifier(n_estimators=40,max_depth=5,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1)
    if name=='GradientBoost': return GradientBoostingClassifier(n_estimators=30,max_depth=2,learning_rate=.1,random_state=42)
    if name=='SoftVoting': return VotingClassifier([(s,make(s,n)) for s in ('LDA','LogReg','ExtraTrees')],voting='soft')
    if name=='TwoStageLogReg': return TwoStage()
    if name=='XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=50,max_depth=3,learning_rate=.1,n_jobs=1,random_state=42,eval_metric='mlogloss')
    raise ValueError(name)

class TwoStage:
    def fit(self,X,y):
        self.gate=make('LogReg',2).fit(X,(y!=0).astype(int))
        self.side=make('LogReg',2).fit(X[y!=0],y[y!=0]-1); return self
    def predict_proba(self,X):
        g=self.gate.predict_proba(X); s=self.side.predict_proba(X)
        return np.c_[g[:,0],g[:,1]*s[:,0],g[:,1]*s[:,1]]

class GroupStack:
    """Meta learner on out-of-trial probabilities, inner feature map fitted per split."""
    names=('LDA','LogReg','ExtraTrees')
    def fit_descriptors(self,c,b,y,g,final_transform):
        oof=np.zeros((len(y),9))
        for tr,te in splits(y,g,k=3):
            t=MITransform().fit(c[tr],b[tr]); a=t.transform(c[tr],b[tr]); z=t.transform(c[te],b[te])
            for i,name in enumerate(self.names):
                oof[te,i*3:(i+1)*3]=make(name).fit(a,y[tr]).predict_proba(z)
        self.meta=make('LogReg').fit(oof,y)
        X=final_transform.transform(c,b)
        self.models=[make(n).fit(X,y) for n in self.names]; return self
    def predict_proba(self,X):
        return self.meta.predict_proba(np.hstack([m.predict_proba(X) for m in self.models]))
