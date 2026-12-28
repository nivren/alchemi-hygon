// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

using at::Tensor;

void copy_segments(Tensor source, Tensor ptr, Tensor counts, Tensor ends,
                   Tensor dest, Tensor out_ptr, int64_t offset, bool pack);
void expand_rows(Tensor ptr, Tensor ids, Tensor ends, Tensor rows);
void shift_edges(Tensor edges, Tensor src_ptr, Tensor src_atoms, Tensor dst_ptr,
                 Tensor dst_atoms, Tensor ranks, int64_t offset);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("copy_segments", &copy_segments);
  m.def("expand_rows", &expand_rows);
  m.def("shift_edges", &shift_edges);
}
