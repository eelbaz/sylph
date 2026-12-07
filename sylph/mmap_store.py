"""Zero-copy unified-memory mmap safetensors store with GPU-ATS prewarm and MemAvailable guard."""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from sylph.memory_topology import MemoryTopology, RESIDENT, UNIFIED, parse_topology

_DTYPE_MAP: dict[str, tuple[type, torch.dtype, int]] = {
    "F64": (np.float64, torch.float64, 8),
    "F32": (np.float32, torch.float32, 4),
    "F16": (np.float16, torch.float16, 2),
    "BF16": (np.uint16, torch.bfloat16, 2),
    "F8_E4M3": (np.uint8, torch.float8_e4m3fn, 1),
    "I64": (np.int64, torch.int64, 8),
    "I32": (np.int32, torch.int32, 4),
    "I16": (np.int16, torch.int16, 2),
    "I8": (np.int8, torch.int8, 1),
    "U8": (np.uint8, torch.uint8, 1),
    "BOOL": (np.bool_, torch.bool, 1),
}


class _CudaMmapView:
    """Exposes `__cuda_array_interface__` over a read-only mmap NumPy buffer (0 GB GPU alloc)."""

    __slots__ = ("__cuda_array_interface__", "_arr")

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self.__cuda_array_interface__ = {
            "shape": arr.shape,
            "typestr": arr.dtype.str,
            "data": (arr.ctypes.data, False),
            "version": 3,
        }


@dataclass(slots=True)
class _TensorMeta:
    fd: int
    mm: mmap.mmap
    abs_offset: int
    byte_size: int
    np_dtype: type
    torch_dtype: torch.dtype
    shape: tuple[int, ...]


def read_mem_available_bytes() -> int:
    """Return Linux `/proc/meminfo` MemAvailable in bytes."""
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


class MmapSafetensorsStore:
    """Zero-copy mmap safetensors loader for unified (GB10) and resident GPU topologies."""

    def __init__(
        self,
        model_dir: str | Path,
        topology: str | MemoryTopology = UNIFIED,
        min_free_bytes: int = 8 * 1024**3,
    ) -> None:
        self._dir = Path(model_dir)
        self._topology = parse_topology(topology)
        self._min_free_bytes = int(min_free_bytes)
        self._fds: list[int] = []
        self._mmaps: list[mmap.mmap] = []
        self._index: dict[str, _TensorMeta] = {}
        self._cuda_view_cache: dict[tuple[str, str], torch.Tensor] = {}
        self._cuda_wrappers: list[_CudaMmapView] = []
        self._resident_bytes = 0

        sf_files = sorted(self._dir.glob("*.safetensors"))
        if not sf_files:
            raise FileNotFoundError(f"No .safetensors files in {self._dir}")
        for p in sf_files:
            self._load_file(p)

    def _load_file(self, path: Path) -> None:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError:
            pass
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        self._fds.append(fd)
        self._mmaps.append(mm)

        header_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + header_len])
        data_start = 8 + header_len
        for key, info in header.items():
            if key == "__metadata__":
                continue
            dtype_str = info["dtype"]
            if dtype_str not in _DTYPE_MAP:
                continue
            np_dtype, torch_dtype, _ = _DTYPE_MAP[dtype_str]
            start, end = info["data_offsets"]
            self._index[key] = _TensorMeta(
                fd=fd,
                mm=mm,
                abs_offset=data_start + start,
                byte_size=end - start,
                np_dtype=np_dtype,
                torch_dtype=torch_dtype,
                shape=tuple(info["shape"]),
            )

    @property
    def topology(self) -> MemoryTopology:
        return self._topology

    @property
    def resident_bytes(self) -> int:
        return self._resident_bytes

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def keys(self) -> list[str]:
        return list(self._index.keys())

    def _numel(self, shape: tuple[int, ...]) -> int:
        n = 1
        for d in shape:
            n *= d
        return n

    def _raw_array(self, meta: _TensorMeta) -> np.ndarray:
        return np.frombuffer(
            meta.mm,
            dtype=meta.np_dtype,
            count=self._numel(meta.shape),
            offset=meta.abs_offset,
        )

    def get_tensor(self, key: str, device: str = "cpu") -> torch.Tensor:
        """Read a copied tensor onto `device`."""
        meta = self._index[key]
        t = torch.from_numpy(self._raw_array(meta).copy())
        if meta.torch_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            t = t.view(meta.torch_dtype)
        t = t.reshape(meta.shape)
        return t if device == "cpu" else t.to(device)

    def get_cuda_tensor_view(self, key: str, device: str = "cuda:0") -> torch.Tensor:
        """Return a zero-copy unified-memory CUDA view (or guarded resident copy if RESIDENT)."""
        cache_key = (key, device)
        if cache_key in self._cuda_view_cache:
            return self._cuda_view_cache[cache_key]

        meta = self._index[key]
        arr = self._raw_array(meta)
        wrapper = _CudaMmapView(arr)
        self._cuda_wrappers.append(wrapper)
        t = torch.as_tensor(wrapper, device=device)
        if meta.torch_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            t = t.view(meta.torch_dtype)
        t = t.reshape(meta.shape)

        if self._topology == RESIDENT:
            avail = read_mem_available_bytes()
            if avail - meta.byte_size < self._min_free_bytes:
                raise MemoryError(
                    f"Refusing resident alloc of {meta.byte_size / 1e9:.2f} GB for {key!r}: "
                    f"MemAvailable={avail / 1e9:.2f} GB < headroom {self._min_free_bytes / 1e9:.2f} GB"
                )
            t = t.clone()
            torch.cuda.synchronize()
            self._resident_bytes += meta.byte_size
            self.release_pages([key])

        self._cuda_view_cache[cache_key] = t
        return t

    def prewarm_keys(self, keys: Iterable[str]) -> None:
        """Populate OS page cache for `keys` via sequential pread."""
        chunk = 16 * 1024 * 1024
        for key in keys:
            meta = self._index[key]
            pos = 0
            while pos < meta.byte_size:
                got = os.pread(meta.fd, min(chunk, meta.byte_size - pos), meta.abs_offset + pos)
                if not got:
                    break
                pos += len(got)

    def prewarm_cuda_ats(self, keys: Iterable[str], device: str = "cuda:0") -> None:
        """Touch 1 byte per 4 KB page on GPU to populate GB10 ATS page tables (38.4x BW jump!)."""
        with torch.inference_mode():
            for key in keys:
                v = self.get_cuda_tensor_view(key, device)
                _ = v.reshape(-1).view(torch.uint8)[::4096].sum(dtype=torch.int64)
            torch.cuda.synchronize()

    def release_pages(self, keys: Iterable[str]) -> None:
        """Advise Linux to drop clean file-backed pages for `keys` (`MADV_DONTNEED`)."""
        page = os.sysconf("SC_PAGE_SIZE")
        for key in keys:
            meta = self._index[key]
            start = (meta.abs_offset // page) * page
            length = meta.abs_offset + meta.byte_size - start
            try:
                meta.mm.madvise(mmap.MADV_DONTNEED, start, length)
            except OSError:
                pass

    def close(self) -> None:
        """Release cached views, mmaps, and file descriptors."""
        import gc

        self._cuda_view_cache.clear()
        self._cuda_wrappers.clear()
        gc.collect()
        for mm in self._mmaps:
            mm.close()
        for fd in self._fds:
            os.close(fd)
        self._mmaps.clear()
        self._fds.clear()
        self._index.clear()
