"""Compiles and binds kernels.c (once per source hash)."""
import ctypes as C, hashlib, os, subprocess, tempfile
import numpy as np

MAXF, MAXY = 48, 8
D = C.POINTER(C.c_double)


def build(src, fast=True):
    code = open(src, "rb").read(); out = os.path.join(tempfile.gettempdir(), "wmdl_%s_%d.so" % (hashlib.sha1(code).hexdigest()[:12], os.getuid()))
    if not os.path.exists(out):
        tmp = out + ".%d" % os.getpid()
        subprocess.check_call(["gcc", "-O3", "-march=native"] + (["-ffast-math"] if fast else []) + ["-shared", "-fPIC", src, "-o", tmp, "-lm"]); os.replace(tmp, out)
    return C.CDLL(out)


lib = build(os.path.join(os.path.dirname(__file__), "kernels.c"))


class CBank(C.Structure):
    _fields_ = [("domain", C.c_int), ("h0", C.c_int), ("h1", C.c_int), ("h2", C.c_int), ("F", C.c_int), ("Y", C.c_int),
                ("kappa", C.c_double), ("rest", C.c_double), ("W", C.c_double * (MAXF * MAXY))]


class CNet(C.Structure):
    _fields_ = [("M", C.c_int), ("I", C.c_int), ("H", C.c_int), ("O", C.c_int), ("domain", C.c_int), ("p", D),
                ("mi", C.c_double * 32), ("si", C.c_double * 32), ("mo", C.c_double * 8), ("so", C.c_double * 8)]


dbl, i32, u64, vp = C.c_double, C.c_int, C.c_ulonglong, C.c_void_p
lib.cem.restype = dbl
lib.cem.argtypes = [vp, vp, i32, i32, D, dbl, dbl, i32, i32, i32, i32, dbl, dbl, i32, D, u64, D]
lib.rollout.argtypes = [vp, vp, i32, i32, D, D, i32, i32, D, D]
lib.net_train.argtypes = [vp, D, D, i32, i32, i32, dbl, dbl, u64]


def ptr(a): return a.ctypes.data_as(D)
def arr(a): return np.ascontiguousarray(a, dtype=np.float64)
def fn(name, l=None): return C.cast(getattr(l or lib, name), vp)
