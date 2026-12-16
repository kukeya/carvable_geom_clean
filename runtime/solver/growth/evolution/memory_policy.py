"""Disable THP only in this process; never change machine-wide settings."""
import ctypes,os
def configure():
    os.environ['NUMPY_MADVISE_HUGEPAGE']='0';lib=ctypes.CDLL(None,use_errno=True);lib.prctl.argtypes=[ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong];lib.prctl.restype=ctypes.c_int
    if lib.prctl(41,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_THP_DISABLE for own process')
    if lib.prctl(42,0,0,0,0)!=1:raise RuntimeError('Process-local THP policy was not applied')
    return dict(numpy_madvise_hugepage=False,process_thp_disabled=True,scope='This process and explicitly configured private worker only; no sysfs or other processes changed')
