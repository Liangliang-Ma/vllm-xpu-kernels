# SPDX-License-Identifier: Apache-2.0
"""``XpuFusedMoe.apply(finalize=False)`` must leave ``output`` unwritten and
return the expert-grouped GEMM2 output and row map whose weighted top-k
reduction equals the finalized result."""
import math

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.fused_moe.test_fused_moe_xe3 import quant_mxfp_weight
from tests.fused_moe.test_grouped_gemm_xe3 import (
    maybe_warm_up_cri_grouped_gemm)
from tests.utils import seed_everything
from vllm_xpu_kernels.fused_moe_interface import (REF_FUSED_MOE_ENV,
                                                  UnfinalizedMoeOutput,
                                                  XpuFusedMoe)
from vllm_xpu_kernels.moe_utils import quant_act_xpu

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(),
                                reason="XPU is not available.")

DEVICE = "xpu"
# (ep_rank, ep_size): no EP, and a rank owning a non-zero expert range.
EP_CONFIGS = [(0, 1), (1, 2)]


@pytest.fixture(scope="module", autouse=True)
def warm_up_cri_grouped_gemm():
    maybe_warm_up_cri_grouped_gemm()


def _make_inputs(m, n, k, e, topk, ep_size):
    # Unit-scale activations and outputs keep the comparison below sensitive.
    x = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
    w13 = torch.randn((e, 2 * n, k), device=DEVICE) / math.sqrt(k)
    w2 = torch.randn((e, k, n), device=DEVICE) / math.sqrt(n)
    scores = torch.randn((m, e * ep_size), device=DEVICE).softmax(dim=-1)
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1)
    return x, w13, w2, topk_weights, topk_ids


def _apply_and_check(moe, hidden_states, a1q_scale, hidden_size,
                     topk_weights, topk_ids, ep_rank):
    m, topk = topk_ids.shape
    kwargs = {
        "hidden_states": hidden_states,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "a1q_scale": a1q_scale,
    }
    finalized = torch.empty((m, hidden_size),
                            dtype=torch.bfloat16,
                            device=DEVICE)
    assert moe.apply(output=finalized, **kwargs) is None

    output = torch.full_like(finalized, float("nan"))
    result = moe.apply(output=output, finalize=False, **kwargs)

    assert isinstance(result, UnfinalizedMoeOutput)
    gemm2_output, row_map = result
    assert torch.isnan(output).all(), "finalize=False must not write output"
    assert row_map.dtype == torch.int32
    assert row_map.shape == (m, topk)
    assert gemm2_output.shape == (m * topk, hidden_size)

    is_local = topk_ids // moe.num_experts == ep_rank
    assert torch.equal(row_map >= 0, is_local)
    local_rows = row_map[is_local]
    assert local_rows.unique().numel() == local_rows.numel()
    assert int(row_map.max()) < m * topk

    # Rows that row_map does not reference are unspecified, so select
    # rather than multiply them away.
    routed = gemm2_output[row_map.clamp(min=0).long()].float()
    routed = torch.where(is_local.unsqueeze(-1), routed, 0.0)
    rebuilt = (routed * topk_weights.unsqueeze(-1)).sum(dim=1)
    torch.testing.assert_close(rebuilt.to(finalized.dtype), finalized)


@pytest.mark.parametrize("m,n,k", [(1, 256, 128), (16, 256, 128)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("ep_rank,ep_size", EP_CONFIGS)
@pytest.mark.parametrize("use_ref", [False, True])
def test_fused_moe_unfinalized_bf16(m, n, k, e, topk, ep_rank, ep_size,
                                    use_ref, monkeypatch):
    if use_ref:
        monkeypatch.setenv(REF_FUSED_MOE_ENV, "1")
    else:
        monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    seed_everything(7)
    x, w13, w2, topk_weights, topk_ids = _make_inputs(m, n, k, e, topk,
                                                      ep_size)

    moe = XpuFusedMoe(
        w13=w13.to(torch.bfloat16),
        w13_scales=None,
        w13_bias=None,
        w2=w2.to(torch.bfloat16),
        w2_scales=None,
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    assert moe._use_ref is use_ref
    moe.prepack_weights()

    _apply_and_check(moe, x, None, k, topk_weights, topk_ids, ep_rank)


@pytest.mark.skipif(not torch.xpu.is_available()
                    or not torch.ops._xpu_C.is_cri(0),
                    reason="MXFP4 activations are only supported on CRI.")
@pytest.mark.parametrize("m,n,k", [(16, 256, 128), (256, 256, 256)])
@pytest.mark.parametrize("e", [4])
@pytest.mark.parametrize("topk", [2])
@pytest.mark.parametrize("ep_rank,ep_size", EP_CONFIGS)
def test_fused_moe_unfinalized_mxfp4(m, n, k, e, topk, ep_rank, ep_size,
                                     monkeypatch):
    monkeypatch.delenv(REF_FUSED_MOE_ENV, raising=False)
    seed_everything(7)
    x, w13, w2, topk_weights, topk_ids = _make_inputs(m, n, k, e, topk,
                                                      ep_size)
    w13, w13_scales = quant_mxfp_weight(w13, "mxfp4")
    w2, w2_scales = quant_mxfp_weight(w2, "mxfp4")
    hidden_states, a1q_scale = quant_act_xpu(x, "mxfp4")

    moe = XpuFusedMoe(
        w13=w13,
        w13_scales=w13_scales,
        w13_bias=None,
        w2=w2,
        w2_scales=w2_scales,
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
        ep_rank=ep_rank,
        ep_size=ep_size,
        is_mxfp4=True,
    )
    moe.prepack_weights()

    _apply_and_check(moe, hidden_states, a1q_scale, k, topk_weights,
                     topk_ids, ep_rank)
