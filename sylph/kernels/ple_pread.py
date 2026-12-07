"""16-thread C++ OpenMP multi-fd SSD pread and zero-stall async PLE prefetcher."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

import torch

from sylph.ext_loader import load_ext


def pread_rows_multi_fd(
    fds: torch.Tensor,
    offsets: torch.Tensor,
    row_bytes: int,
    out: torch.Tensor,
    num_threads: int = 16,
) -> None:
    """Read `N` scattered rows across multiple shard file descriptors in parallel C++ OpenMP."""
    load_ext("pread_ngram").pread_rows_multi_fd(
        fds.to(dtype=torch.int64, device="cpu").contiguous(),
        offsets.to(dtype=torch.int64, device="cpu").contiguous(),
        int(row_bytes),
        out.contiguous(),
        int(num_threads),
    )


class AsyncPlePrefetcher:
    """Single-worker background launcher to overlap C++ OpenMP PLE pread behind layers 0-1."""

    def __init__(self, num_threads: int = 16) -> None:
        self._num_threads = int(num_threads)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sylph_ple")
        self._pending: Future[None] | None = None

    def submit(
        self,
        fds: torch.Tensor,
        offsets: torch.Tensor,
        row_bytes: int,
        out: torch.Tensor,
    ) -> None:
        """Start parallel C++ pread asynchronously (releases GIL inside C++ OpenMP!)."""
        self.wait()
        self._pending = self._pool.submit(
            pread_rows_multi_fd, fds, offsets, row_bytes, out, self._num_threads
        )

    def wait(self) -> None:
        """Wait for any in-flight async pread to complete."""
        if self._pending is not None:
            fut = self._pending
            self._pending = None
            fut.result()

    def close(self) -> None:
        """Wait for pending work and shut down the background thread."""
        self.wait()
        self._pool.shutdown(wait=True)
