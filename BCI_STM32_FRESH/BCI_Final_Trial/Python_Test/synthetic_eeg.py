import numpy as np
def generate(n=1500,seed=42):
    r=np.random.default_rng(seed);t=np.arange(n)/250.;x=r.normal(0,5,(n,8))
    x+=10*np.sin(2*np.pi*10*t[:,None]+np.linspace(0,1,8))
    x+=4*np.sin(2*np.pi*3*t[:,None]+np.linspace(0,3,8));x+=r.normal(0,30,(1,8))
    return x.astype(np.float32)
