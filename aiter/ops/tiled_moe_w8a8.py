# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Generalized tiled INT8 MoE projections ((DH, DE) in {(512, 2048), (256, 2560), (256, 1280)}, generic top_k). HIP implementation tuned and validated on gfx936."""

from typing import List
from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_tiled_moe_w8a8_gfx936"


@compile_ops(MD_NAME)
def quantize_dynamic_down_tiles(
    x: Tensor,
    q: Tensor,
    scale: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    inverse: Tensor,
    tile_base: int,
    active: int,
    bm: int = 64,
    pack_k: int = 0,
    hidden_layout: int = 0,
) -> None: ...


def preshuffle_weight(w: Tensor, out_perm16: bool = False) -> Tensor:
    """Offline preshuffle INT8 expert weight (E, K, N) -> 7D (E, N//32, K//32, 4, 16, 2, 8) for gfx936 direct MMAC load.

    Logical output-channel order along N is preserved when ``out_perm16=False`` (default, used by
    ``down_project_scatter`` and row-major ``hidden_layout=0`` ``gate_up``).
    When ``out_perm16=True`` (for ``W_gate`` / ``W_up`` paired with ``gate_up(..., hidden_layout=1)``),
    each 16-column N-block is permuted by ``P(i) = 4*(i%4) + i//4`` so each MMAC lane's 4 outputs
    land on 4 contiguous original columns — per-channel scales (``wgs``/``wus``), ``inverse_down``,
    and ``W_down`` still require NO permutation.
    The contiguous byte layout is also accepted by gate_up/down_project_scatter/fused_gate_up_quant_down
    when viewed as 5D (E, N//32, K//32, 64, 16) or original 3D (E, K, N).
    """
    if w.dim() != 3:
        raise ValueError(f"preshuffle_weight expects 3D (E, K, N) tensor, got shape {tuple(w.shape)}")
    e, k, n = w.shape
    if (k % 32) != 0 or (n % 32) != 0:
        raise ValueError(f"preshuffle_weight requires K and N divisible by 32, got K={k}, N={n}")
    if out_perm16:
        return (
            w.contiguous()
            .view(e, k // 32, 4, 8, n // 32, 2, 4, 4)
            .permute(0, 4, 1, 2, 7, 6, 5, 3)
            .reshape(e, n // 32, k // 32, 4, 16, 2, 8)
            .contiguous()
        )
    return w.contiguous().view(e, k // 32, 4, 8, n // 32, 2, 16).permute(0, 4, 1, 2, 6, 5, 3).contiguous()


@compile_ops(MD_NAME)
def gate_up(
    qx: Tensor,
    xs: Tensor,
    wg: Tensor,
    wgs: Tensor,
    wu: Tensor,
    wus: Tensor,
    hidden: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    tile_base: int,
    active: int,
    per_channel: bool = True,
    static_sq: bool = False,
    skip_expert: int = -1,
    preshuffled: bool = False,
    hidden_layout: int = 0,
) -> None: ...


@compile_ops(MD_NAME)
def down_project_scatter(
    qh: Tensor,
    sh: Tensor,
    wd: Tensor,
    wds: Tensor,
    output: Tensor,
    prob: Tensor,
    route: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    tile_base: int,
    active: int,
    per_channel: bool = True,
    skip_expert: int = -1,
    preshuffled: bool = False,
) -> None: ...


@compile_ops(MD_NAME)
def route_tiles(
    offsets: Tensor,
    routes: int,
    experts: int,
    bm: int = 64,
) -> List[Tensor]: ...


@compile_ops(MD_NAME)
def quantize_dynamic_in_tiles(
    x: Tensor,
    q: Tensor,
    scale: Tensor,
    gather: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    inverse: Tensor,
    tile_base: int,
    active: int,
    heads: int,
    eph: int,
    bm: int = 64,
) -> None: ...


@compile_ops(MD_NAME)
def fused_gate_up_quant_down(
    qx: Tensor,
    xs: Tensor,
    wg: Tensor,
    wgs: Tensor,
    wu: Tensor,
    wus: Tensor,
    invd: Tensor,
    qh: Tensor,
    sh: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    tile_base: int,
    active: int,
    per_channel: bool = True,
    static_sq: bool = False,
    skip_expert: int = -1,
    preshuffled: bool = False,
) -> None: ...


@compile_ops(MD_NAME)
def route_reduce(
    routed: Tensor,
    output: Tensor,
    sequence: int,
    heads: int,
    top_k: int = 6,
) -> None: ...


@compile_ops(MD_NAME)
def top6_route_reduce(
    routed: Tensor,
    output: Tensor,
    sequence: int,
    heads: int,
) -> None: ...
