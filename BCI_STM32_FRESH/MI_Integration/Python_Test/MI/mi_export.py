"""Export selected compact sklearn model as standalone C99 (features already scaled on host)."""
from pathlib import Path
import hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from mi_models import TwoStage, GroupStack


def cfloat(x):
    x=float(np.float32(x))
    if not np.isfinite(x): raise ValueError('Nonfinite model parameter')
    s=format(x,'.9g')
    if '.' not in s and 'e' not in s: s+='.0'
    return s+'f'

def threshold(x):
    v=np.float32(x)
    if float(v)>x: v=np.nextafter(v,np.float32(-np.inf))
    return cfloat(v)

class Generator:
    def __init__(self): self.code=[]; self.i=0
    def name(self,prefix): self.i+=1; return f'{prefix}_{self.i}'
    def arr(self,name,vals,typ='float',fmt=cfloat):
        v=np.asarray(vals).ravel(); self.code.append(f'static const {typ} {name}[{len(v)}] = {{'+','.join(fmt(x) for x in v)+'};')
    def tree(self,t,classes):
        name=self.name('tree'); tr=t.tree_; n=tr.node_count
        self.arr(name+'_left',tr.children_left,'int16_t',lambda x:str(int(x)))
        self.arr(name+'_right',tr.children_right,'int16_t',lambda x:str(int(x)))
        self.arr(name+'_feature',tr.feature,'int16_t',lambda x:str(int(x)))
        self.arr(name+'_threshold',tr.threshold,fmt=threshold)
        v=tr.value[:,0,:].astype(float)
        if classes>1: v=v/np.maximum(v.sum(axis=1,keepdims=True),1e-30)
        self.arr(name+'_value',v)
        self.code.append(f'''static void {name}(const float *x,float *p) {{
 int k=0; while ({name}_left[k]>=0) k=x[{name}_feature[k]]<={name}_threshold[k]?{name}_left[k]:{name}_right[k];
 for(int j=0;j<{classes};++j) p[j]={name}_value[k*{classes}+j];
}}'''); return name
    def model(self,m,n_in=54):
        name=self.name('model')
        if isinstance(m,(LogisticRegression,LinearDiscriminantAnalysis)):
            w=m.coef_; b=m.intercept_; n=len(m.classes_)
            assert np.array_equal(m.classes_,np.arange(n))
            self.arr(name+'_w',w); self.arr(name+'_b',b)
            if n==2:
                body=f'float z={name}_b[0]; for(int j=0;j<{n_in};++j) z+={name}_w[j]*x[j]; p[1]=sigmoid(z); p[0]=1.0f-p[1];'
            else:
                body=f'for(int k=0;k<{n};++k) {{ p[k]={name}_b[k]; for(int j=0;j<{n_in};++j) p[k]+={name}_w[k*{n_in}+j]*x[j]; }} softmax(p,{n});'
        elif isinstance(m,(RandomForestClassifier,ExtraTreesClassifier)):
            n=len(m.classes_); assert np.array_equal(m.classes_,np.arange(n))
            ts=[self.tree(t,n) for t in m.estimators_]
            body=f'float q[{n}]; for(int j=0;j<{n};++j) p[j]=0.0f;\n'
            body+='\n'.join(f'{t}(x,q); for(int j=0;j<{n};++j) p[j]+=q[j];' for t in ts)
            body+=f'\nfor(int j=0;j<{n};++j) p[j]/={len(ts)}.0f;'
        elif isinstance(m,GradientBoostingClassifier):
            n=len(m.classes_); assert n==3 and np.array_equal(m.classes_,np.arange(n))
            self.arr(name+'_prior',np.log(m.init_.class_prior_)); body=f'float q[1]; for(int j=0;j<{n};++j) p[j]={name}_prior[j];\n'
            for row in m.estimators_:
                for k,t in enumerate(row):
                    tn=self.tree(t,1); body+=f'{tn}(x,q); p[{k}]+={cfloat(m.learning_rate)}*q[0];\n'
            body+=f'softmax(p,{n});'
        elif isinstance(m,VotingClassifier):
            ts=[self.model(t,n_in) for t in m.estimators_]
            body='float q[3]; for(int j=0;j<3;++j) p[j]=0.0f;\n'+'\n'.join(f'{t}(x,q); for(int j=0;j<3;++j) p[j]+=q[j];' for t in ts)+f'\nfor(int j=0;j<3;++j) p[j]/={len(ts)}.0f;'
        elif isinstance(m,TwoStage):
            a=self.model(m.gate,n_in); b=self.model(m.side,n_in)
            body=f'float g[2],s[2]; {a}(x,g); {b}(x,s); p[0]=g[0]; p[1]=g[1]*s[0]; p[2]=g[1]*s[1];'
        elif isinstance(m,GroupStack):
            ts=[self.model(t,n_in) for t in m.models]; meta=self.model(m.meta,9)
            body='float f[9]; '+' '.join(f'{t}(x,f+{i*3});' for i,t in enumerate(ts))+f' {meta}(f,p);'
        else: raise ValueError(f'Not supported for C export: {type(m)}')
        self.code.append(f'static void {name}(const float *x,float *p) {{\n{body}\n}}'); return name

def export_model(model,joblib_path,out):
    model_id=hashlib.sha256(Path(joblib_path).read_bytes()).hexdigest()[:16]
    g=Generator(); top=g.model(model)
    pre='''/* Generated MI classifier. Host must use the matching joblib feature transform. */
#include "mi_model.h"
#include <math.h>
#include <stdint.h>
static float sigmoid(float z) { if(z>=0) return 1.0f/(1.0f+expf(-z)); float a=expf(z); return a/(1.0f+a); }
static void softmax(float *p,int n) { float m=p[0],s=0; for(int j=1;j<n;++j) if(p[j]>m) m=p[j]; for(int j=0;j<n;++j) {p[j]=expf(p[j]-m); s+=p[j];} for(int j=0;j<n;++j) p[j]/=s; }
'''
    post=f'''\nconst char *mi_model_id(void) {{ return "{model_id}"; }}
int mi_predict(const float x[MI_FEATURES],float p[3]) {{
 for(int i=0;i<MI_FEATURES;++i) if(!isfinite(x[i])) return -1;
 {top}(x,p); int k=0;
 for(int j=0;j<3;++j) {{ if(!isfinite(p[j])||p[j]<0||p[j]>1.00001f) return -1; if(p[j]>p[k]) k=j; }}
 return k;
}}\n'''
    Path(out).write_text(pre+'\n'.join(g.code)+post,encoding='utf-8'); return model_id
