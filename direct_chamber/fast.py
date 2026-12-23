import numpy as np
import ctypes as ct
from pathlib import Path
q=ct.CDLL(str(Path(__file__).with_name('near.so').resolve())).nearpairs
q.argtypes=[ct.c_void_p,ct.c_int,ct.c_double,ct.c_void_p,ct.c_int64,ct.POINTER(ct.c_double)]
q.restype=ct.c_int64

def constraints(p,r,margin):
    z=np.ascontiguousarray(p*r[:,None],np.float64)
    v=np.empty(len(z)*(5 if margin else 1),np.int64)
    d=ct.c_double()
    m=q(z.ctypes.data,len(z),margin,v.ctypes.data,len(v),ct.byref(d))
    if m<0:
        v=np.empty(-m,np.int64)
        m=q(z.ctypes.data,len(z),margin,v.ctypes.data,len(v),ct.byref(d))
    if not 0<=m<=len(v):raise RuntimeError('Pair query failed.')
    return v[:m],d.value
