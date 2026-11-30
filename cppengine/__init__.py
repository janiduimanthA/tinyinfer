"""Python bindings for the tinyinfer C++ engine, via ctypes."""
import ctypes
from pathlib import Path

LIB_PATH = Path(__file__).resolve().parent.parent / "build" / "libtinyinfer.so"

FLOAT_PTR = ctypes.POINTER(ctypes.c_float)


def load_library(path=LIB_PATH):
    """Load the compiled C++ library and declare each function's argument and return types."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with: cmake -S cpp -B build && cmake --build build -j"
        )
    lib = ctypes.CDLL(str(path))

    lib.ti_version.argtypes = []
    lib.ti_version.restype = ctypes.c_char_p

    lib.ti_sum.argtypes = [FLOAT_PTR, ctypes.c_int]
    lib.ti_sum.restype = ctypes.c_float

    return lib


def as_float_ptr(array):
    """Pointer to a float32 NumPy array's memory, to pass to C++ without copying."""
    return array.ctypes.data_as(FLOAT_PTR)