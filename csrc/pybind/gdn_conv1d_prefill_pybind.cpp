// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <torch/extension.h>

namespace aiter::fla {
torch::Tensor gdn_conv1d_prefill(const torch::Tensor&, const torch::Tensor&, torch::Tensor&,
                                const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
                                const std::optional<torch::Tensor>&, int64_t, int64_t, bool,
                                const std::optional<torch::Tensor>&);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gdn_conv1d_prefill", &aiter::fla::gdn_conv1d_prefill,
          pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("state"),
          pybind11::arg("offsets"), pybind11::arg("slots"), pybind11::arg("history"),
          pybind11::arg("bias") = std::nullopt, pybind11::arg("max_seqlen") = 0,
          pybind11::arg("ctas_per_cu") = 0, pybind11::arg("mixed") = false,
          pybind11::arg("original_state") = std::nullopt);
}
