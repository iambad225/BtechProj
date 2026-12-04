"""MI signal processing: causal filtering, covariance tangent mapping and mu/beta powers."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, welch
from scipy.linalg import eigh
from sklearn.covariance import ledoit_wolf
from sklearn.preprocessing import StandardScaler

FS=250
CHANNELS=('Fz','FC5','FC6','C3','Cz','C4','P3','P4')
CLASSES=('Rest','Left MI','Right MI')
WIN=500
STEP=125
N_FEATURES=54
IU=np.triu_indices(8)
TW=np.where(IU[0]==IU[1],1.,np.sqrt(2.))

class StreamFilter:
    def __init__(self):
        self.sos=butter(4,[8,30],btype='bandpass',fs=FS,output='sos')
        self.zi=None
    def process(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=8 or not np.isfinite(x).all():
            raise ValueError('Expected finite N x 8 EEG samples')
        if not len(x): return x
        if self.zi is None: self.zi=sosfilt_zi(self.sos)[:,:,None]*x[0][None,None,:]
        y,self.zi=sosfilt(self.sos,x,axis=0,zi=self.zi)
        return y

def descriptors(epoch):
    x=np.asarray(epoch,dtype=float)
    if x.shape!=(WIN,8) or not np.isfinite(x).all(): raise ValueError('Expected finite 500 x 8 window')
    cov=ledoit_wolf(x)[0]
    f,p=welch(x,fs=FS,nperseg=250,axis=0)
    powers=[]
    for lo,hi in [(8,13),(13,30)]:
        use=(f>=lo)&(f<hi if hi==13 else f<=hi)
        powers.append(np.log(np.maximum(np.sum(p[use],axis=0)*(f[1]-f[0]),1e-12)))
    band=np.r_[powers[0],powers[1],powers[0][3]-powers[0][5],powers[1][3]-powers[1][5]]
    return cov,band

def describe_many(epochs):
    pairs=[descriptors(x) for x in epochs]
    return np.stack([x[0] for x in pairs]),np.stack([x[1] for x in pairs])

class MITransform:
    """Reference + scaling fitted on training trials ONLY. Exported vector is float32."""
    def fit(self,covs,bands):
        d,v=eigh(np.mean(covs,axis=0)); self.iref=(v/np.sqrt(np.maximum(d,1e-12)))@v.T
        self.scaler=StandardScaler().fit(self.raw(covs,bands)); return self
    def raw(self,covs,bands):
        rows=[]
        for c,b in zip(covs,bands):
            a=self.iref@c@self.iref
            d,v=eigh((a+a.T)*.5)
            rows.append(np.r_[((v*np.log(np.maximum(d,1e-12)))@v.T)[IU]*TW,b])
        return np.asarray(rows)
    def transform(self,covs,bands):
        return np.ascontiguousarray(self.scaler.transform(self.raw(covs,bands)),dtype=np.float32)
    def window(self,epoch):
        c,b=descriptors(epoch)
        return self.transform(c[None],b[None])[0]
