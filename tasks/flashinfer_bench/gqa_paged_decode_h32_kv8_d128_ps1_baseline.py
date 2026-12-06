import torch
from flashinfer import BatchDecodeWithPagedKVCacheWrapper

_wrapper = None


def prepare(kv_indptr, kv_indices, sm_scale):
    global _wrapper
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=kv_indptr.device)
    _wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
    last_page_len = torch.ones(kv_indptr.numel() - 1, dtype=torch.int32, device=kv_indptr.device)
    _wrapper.plan(
        indptr=kv_indptr, indices=kv_indices, last_page_len=last_page_len,
        num_qo_heads=32, num_kv_heads=8, head_dim=128, page_size=1,
        pos_encoding_mode="NONE", q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        sm_scale=sm_scale,
    )


def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse):
    _wrapper.run(q, (k_cache, v_cache), out=output, lse=lse, return_lse=True)


run.prepare = prepare
