// Parallel C++ pread row-gather for huge NVMe-offloaded embedding tables (Qwen4 PLE N-gram).
//
// Motivation: on GB10 unified memory, GPU index_select on a 41 GB mmap CUDA view serializes
// cold 4 KB ATS page faults through the kernel fault handler (~830 us/row -> 26.6 ms for 32
// rows = 8 KB). Parallel C++ pread() with POSIX_FADV_RANDOM reads 32 cold rows in ~1 ms
// (and ~0.03 ms when warm in OS page cache) into a pinned host buffer with zero Python GIL
// overhead and zero GPU page-fault stalls inside CUDA graphs.
#include <torch/extension.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline void pread_exact(int fd, uint8_t* dst, size_t nbytes, off_t offset) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd, dst + done, nbytes - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("pread hit unexpected EOF");
        }
        done += static_cast<size_t>(n);
    }
}

}  // namespace

void pread_rows(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    torch::Tensor row_ids,
    torch::Tensor dst,
    int num_threads) {
    TORCH_CHECK(!row_ids.is_cuda(), "row_ids must be a CPU tensor");
    TORCH_CHECK(!dst.is_cuda(), "dst must be a CPU (pinned) tensor");
    TORCH_CHECK(row_ids.scalar_type() == torch::kInt64, "row_ids must be int64");
    TORCH_CHECK(row_ids.is_contiguous(), "row_ids must be contiguous");
    TORCH_CHECK(dst.is_contiguous(), "dst must be contiguous");

    const int64_t n = row_ids.numel();
    TORCH_CHECK(static_cast<int64_t>(dst.nbytes()) >= n * row_bytes,
                "dst buffer too small for pread_rows");
    if (n == 0) return;

    const int64_t* ids = row_ids.data_ptr<int64_t>();
    uint8_t* out = static_cast<uint8_t*>(dst.data_ptr());
    const int nt = (num_threads > 0) ? num_threads : 16;

    std::string err_msg;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt) if (n >= 4)
#endif
    for (int64_t i = 0; i < n; ++i) {
        try {
            const off_t off = static_cast<off_t>(base_offset + ids[i] * row_bytes);
            pread_exact(fd, out + i * row_bytes, static_cast<size_t>(row_bytes), off);
        } catch (const std::exception& e) {
#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                if (err_msg.empty()) err_msg = e.what();
            }
        }
    }
    if (!err_msg.empty()) {
        throw std::runtime_error(err_msg);
    }
}

void pread_rows_multi_fd(
    torch::Tensor fds,
    torch::Tensor offsets,
    int64_t row_bytes,
    torch::Tensor dst,
    int num_threads) {
    TORCH_CHECK(!fds.is_cuda() && !offsets.is_cuda() && !dst.is_cuda(),
                "fds, offsets, dst must be CPU tensors");
    TORCH_CHECK(fds.scalar_type() == torch::kInt64 && offsets.scalar_type() == torch::kInt64,
                "fds and offsets must be int64");
    TORCH_CHECK(fds.is_contiguous() && offsets.is_contiguous() && dst.is_contiguous(),
                "fds, offsets, dst must be contiguous");
    const int64_t n = fds.numel();
    TORCH_CHECK(offsets.numel() == n, "fds and offsets must have same length");
    TORCH_CHECK(static_cast<int64_t>(dst.nbytes()) >= n * row_bytes,
                "dst buffer too small for pread_rows_multi_fd");
    if (n == 0) return;

    const int64_t* fd_ptr = fds.data_ptr<int64_t>();
    const int64_t* off_ptr = offsets.data_ptr<int64_t>();
    uint8_t* out = static_cast<uint8_t*>(dst.data_ptr());
    const int nt = (num_threads > 0) ? num_threads : 16;

    std::string err_msg;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt) if (n >= 4)
#endif
    for (int64_t i = 0; i < n; ++i) {
        try {
            pread_exact(
                static_cast<int>(fd_ptr[i]),
                out + i * row_bytes,
                static_cast<size_t>(row_bytes),
                static_cast<off_t>(off_ptr[i]));
        } catch (const std::exception& e) {
#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                if (err_msg.empty()) err_msg = e.what();
            }
        }
    }
    if (!err_msg.empty()) {
        throw std::runtime_error(err_msg);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pread_rows", &pread_rows,
          "Parallel C++ pread row gather into a contiguous CPU/pinned tensor",
          py::arg("fd"), py::arg("base_offset"), py::arg("row_bytes"),
          py::arg("row_ids"), py::arg("dst"), py::arg("num_threads") = 16);
    m.def("pread_rows_multi_fd", &pread_rows_multi_fd,
          "Parallel C++ pread row gather across arbitrary (fd[i], offset[i]) pairs (vLLM PLE disk_offload)",
          py::arg("fds"), py::arg("offsets"), py::arg("row_bytes"),
          py::arg("dst"), py::arg("num_threads") = 16);
}
