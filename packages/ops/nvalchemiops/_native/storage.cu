// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <hip/hip_runtime.h>

using at::Tensor;

namespace {
constexpr int threads = 256;

// One block owns a source segment. For a small number of long segments,
// use multiple blocks per segment, with disjoint strided payload ranges.
int grid(int n) {
  return n < 128 ? (1024 / n) * n : n;
}

__device__ int rank_before(const int* ranks, int i) {
  return i ? ranks[i - 1] : 0;
}

template <class Word>
__global__ void copy_kernel(const Word* src, const int* ptr,
                            const int* ranks, const int* ends, Word* dst,
                            int* out, int base, int n, int64_t width,
                            int64_t src_rows, int64_t dst_rows, int capacity,
                            bool pack) {
  const int i = blockIdx.x % n;
  const int rank = rank_before(ranks, i);
  const int slot = base + rank;
  const int first = ptr[i], last = ptr[i + 1];
  const int start = (pack ? 0 : out[base]) + rank_before(ends, i);
  const int64_t tid = int64_t(blockIdx.x / n) * blockDim.x + threadIdx.x;
  if (pack && i >= ranks[n - 1] && i < capacity && tid == 0)
    out[i + 1] = ends[n - 1];
  if (ranks[i] == rank || slot >= capacity || first < 0 || last < first ||
      last > src_rows || start < 0 || int64_t(start) + last - first > dst_rows)
    return;
  if (tid == 0) out[slot + 1] = start + last - first;
  const int64_t step = (gridDim.x / n) * blockDim.x;
  for (int64_t j = tid; j < int64_t(last - first) * width; j += step)
    dst[start * width + j] = src[first * width + j];
}

__global__ void expand_kernel(const int* ptr, const int64_t* ids,
                              const int64_t* ends, int64_t* rows, int n) {
  const int i = blockIdx.x % n;
  const int64_t base = i ? ends[i - 1] : 0;
  const int64_t begin = ptr[ids[i]];
  for (int64_t j = base + (blockIdx.x / n) * blockDim.x + threadIdx.x;
       j < ends[i]; j += (gridDim.x / n) * blockDim.x)
    rows[j] = begin + j - base;
}

template <class Index>
__global__ void shift_kernel(Index* edges, const int* src, const int* atoms,
                             const int* dst, const int* dst_atoms, const int* ranks,
                             int base, int n, int64_t width, int64_t rows, int capacity) {
  const int i = blockIdx.x % n;
  const int rank = rank_before(ranks, i);
  const int slot = base + rank;
  if (ranks[i] == rank || slot >= capacity) return;
  const int64_t shift = int64_t(dst_atoms[slot]) - atoms[i];
  const int64_t start = dst[slot];
  const int64_t end = start + int64_t(src[i + 1]) - src[i];
  if (start < 0 || end > rows) return;
  for (int64_t j = start * width + (blockIdx.x / n) * blockDim.x + threadIdx.x;
       j < end * width; j += (gridDim.x / n) * blockDim.x)
    edges[j] += shift;
}
}  // namespace

void copy_segments(Tensor source, Tensor ptr, Tensor counts, Tensor ends,
                   Tensor dest, Tensor out_ptr, int64_t offset, bool pack) {
  TORCH_CHECK(source.is_cuda() && source.is_contiguous() && dest.is_contiguous() &&
              source.device() == dest.device() && source.scalar_type() == dest.scalar_type()
              && source.dim() > 0 && dest.dim() == source.dim() &&
              source.sizes().slice(1) == dest.sizes().slice(1), "invalid copy fields");
  const c10::cuda::CUDAGuard guard(source.device());
  TORCH_CHECK(ptr.numel() > counts.numel() && ends.numel() == counts.numel() &&
              offset >= 0 && offset < out_ptr.numel(), "invalid segment boundaries");
  const int n = counts.numel();
  if (!n) return;
  const int64_t bytes = (source.numel() / std::max<int64_t>(1, source.size(0))) *
                        source.element_size();
  auto launch = [&](auto word) {
    using Word = decltype(word);
    copy_kernel<<<grid(n), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const Word*>(source.data_ptr()), ptr.data_ptr<int>(),
        counts.data_ptr<int>(), ends.data_ptr<int>(), static_cast<Word*>(dest.data_ptr()),
        out_ptr.data_ptr<int>(), offset, n, bytes / sizeof(Word),
        source.size(0), dest.size(0), out_ptr.numel() - 1, pack);
  };
  if (source.element_size() >= 4) launch(uint32_t{});
  else launch(uint8_t{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void expand_rows(Tensor ptr, Tensor ids, Tensor ends, Tensor rows) {
  const c10::cuda::CUDAGuard guard(ptr.device());
  TORCH_CHECK(ids.numel() == ends.numel(), "invalid expansion lengths");
  const int n = ids.numel();
  if (!n) return;
  expand_kernel<<<grid(n), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      ptr.data_ptr<int>(), ids.data_ptr<int64_t>(), ends.data_ptr<int64_t>(),
      rows.data_ptr<int64_t>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shift_edges(Tensor edges, Tensor src_ptr, Tensor src_atoms, Tensor dst_ptr,
                 Tensor dst_atoms, Tensor ranks, int64_t offset) {
  TORCH_CHECK(edges.is_cuda() && edges.is_contiguous() && edges.dim() >= 1,
              "invalid edge layout");
  const c10::cuda::CUDAGuard guard(edges.device());
  TORCH_CHECK(offset >= 0 && offset < dst_ptr.numel() && offset < dst_atoms.numel() &&
              src_ptr.numel() > ranks.numel() && src_atoms.numel() > ranks.numel(),
              "invalid shift boundaries");
  const int n = ranks.numel();
  if (!n) return;
  AT_DISPATCH_INDEX_TYPES(edges.scalar_type(), "storage_shift", [&] {
    shift_kernel<<<grid(n), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        edges.data_ptr<index_t>(), src_ptr.data_ptr<int>(), src_atoms.data_ptr<int>(),
        dst_ptr.data_ptr<int>(), dst_atoms.data_ptr<int>(), ranks.data_ptr<int>(),
        offset, n, edges.numel() / std::max<int64_t>(1, edges.size(0)), edges.size(0),
        std::min(dst_ptr.numel(), dst_atoms.numel()) - 1);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
