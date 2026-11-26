"""Peak resident memory of this process, the same number on Linux, macOS and Windows (MB)."""

import sys


def peak_rss_mb() -> float:
    """Peak resident set size so far, in MB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as wt

        class Counters(ctypes.Structure):
            """Win32 PROCESS_MEMORY_COUNTERS layout for GetProcessMemoryInfo."""

            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        f = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        f.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD]
        f(wt.HANDLE(-1), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KB on Linux
