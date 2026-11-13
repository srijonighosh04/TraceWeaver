"""Pytest root configuration and fixtures for TraceWeaver test suite."""

from __future__ import annotations

import sys
import types

# Windows AppLocker / Application Control can block unsigned _xxhash.pyd DLLs.
# torch_geometric only uses xxhash for HashTensor (which is not used by our models).
# Pre-mocking xxhash in sys.modules ensures clean test collection and execution across all modules.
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

