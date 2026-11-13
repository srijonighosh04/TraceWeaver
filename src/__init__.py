"""
TraceWeaver: Graph Neural Networks for Lateral-Movement Detection.

A research framework for benchmarking Graph Neural Networks against tabular baselines
in detecting lateral movement in enterprise networks under challenging conditions.
"""

import sys
import types

# Windows AppLocker / Application Control can block unsigned _xxhash.pyd DLLs.
# torch_geometric only uses xxhash for HashTensor (not used by our models).
if "xxhash" not in sys.modules:
    try:
        import xxhash  # noqa: F401
    except (ImportError, OSError):
        m = types.ModuleType("xxhash")
        m.xxh64 = lambda x=b"": None
        m.xxh32 = lambda x=b"": None
        m.xxh64_hexdigest = lambda x=b"": "0000000000000000"
        m.xxh32_hexdigest = lambda x=b"": "00000000"
        sys.modules["xxhash"] = m

__version__ = "0.1.0"
__author__ = "TraceWeaver Research Team"
