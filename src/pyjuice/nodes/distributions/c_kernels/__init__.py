"""Optional plain-CUDA fast-path kernels for input distributions.

Source files named after their distribution's Python module (e.g. `softevi_categorical.cu` holds the
CUDA kernels for `SoftEvidenceCategorical` in `softevi_categorical.py`, launched from `softevi/`; a later
form of one of them, a module of its own: `softevi_rows.cu`, the row-form top-k forward).

Mirrors ``pyjuice.layer.kernels.c.input_layers``: each kernel JIT-compiles on first use and disables
itself -- falling back to the Triton implementation -- if anything required is missing (no CUDA, no
compiler, no ninja). Nothing here is required for correctness; it is purely a faster path for shapes
where it has been measured to win.
"""

import os
import warnings

import torch

# Deliberately a DIFFERENT switch from the layer kernels' PYJUICE_DISABLE_CUDA_KERNELS: those need a
# CUTLASS checkout for part of their set, so a user without one may well want them off while keeping
# these (which are plain CUDA and compile anywhere).
ENABLE_CUDA_KERNELS = os.environ.get("PYJUICE_DISABLE_DIST_CUDA_KERNELS", "0") != "1"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

_softevi_module = None
_softevi_attempted = False


def _jit_plain(name: str, source_file: str):
    """JIT-compile a plain-CUDA kernel (no CUTLASS) for the GPU present, or None (warns once)."""
    if not ENABLE_CUDA_KERNELS or not torch.cuda.is_available():
        return None
    cc = torch.cuda.get_device_capability()
    cuda_cflags = ["-O3", f"-arch=sm_{cc[0]}{cc[1]}", "--use_fast_math", "-DNDEBUG"]
    from pyjuice.utils.cuda_ext import jit_load
    try:
        return jit_load(name, [os.path.join(_THIS_DIR, source_file)],
                        extra_cuda_cflags = cuda_cflags, verbose = False)
    except Exception as e:
        warnings.warn(
            f"pyjuice CUDA input-distribution kernel '{name}' failed to compile "
            f"({type(e).__name__}: {e}). Falling back to the Triton kernel.", RuntimeWarning)
        return None


def dense_expected_flow_available() -> bool:
    """Whether the CUDA expected-category-flow kernel is usable (lazily JIT-compiles once)."""
    global _softevi_module, _softevi_attempted
    if not _softevi_attempted:
        _softevi_attempted = True
        _softevi_module = _jit_plain("pyjuice_softevi_categorical", "softevi_categorical.cu")
    return _softevi_module is not None


def dense_expected_flow(params, param_flows, ratio, uniq, ref_slot, ref_pt, ref_goff, ref_cnt,
                        num_uniq, pf_base, p_base, grad, num_latents, tot_num_cats, uniq_stride,
                        max_refs, num_blocks, block_c, num_slots, tl_size = 8):
    _softevi_module.dense_expected_flow(
        params, param_flows, ratio, uniq, ref_slot, ref_pt, ref_goff, ref_cnt, num_uniq,
        pf_base, p_base, grad, int(num_latents), int(tot_num_cats), int(uniq_stride),
        int(max_refs), int(num_blocks), int(block_c), int(num_slots), int(tl_size))


def softevi_forward(params, node_mars, data, vids, s_pids, var_idmapping, pt, cat_ids,
                    layer_num_nodes, batch_size, node_offset, num_cats, ext_num_vars,
                    unroll):
    _softevi_module.softevi_forward(
        params, node_mars, data, vids, s_pids, var_idmapping, pt, cat_ids,
        int(layer_num_nodes), int(batch_size), int(node_offset), int(num_cats),
        int(ext_num_vars), int(unroll))


def softevi_forward_dense(params, node_mars, Z, log_ex_p, data, vids, s_pids, nids, var_idmapping,
                          uniq, ref_slot, ref_pt, ref_cnt, num_uniq, p_base, num_latents,
                          uniq_stride, max_refs, num_slots, num_blocks, layer_num_nodes, batch_size,
                          node_offset, TL, threads, cat_blocks, zero_z = True, run_epilogue = True,
                          swizzle = True):
    _softevi_module.softevi_forward_dense(
        params, node_mars, Z, log_ex_p, data, vids, s_pids, nids, var_idmapping,
        uniq, ref_slot, ref_pt, ref_cnt, num_uniq, p_base, int(num_latents), int(uniq_stride),
        int(max_refs), int(num_slots), int(num_blocks), int(layer_num_nodes), int(batch_size),
        int(node_offset), int(TL), int(threads), int(cat_blocks), int(zero_z), int(run_epilogue),
        int(swizzle))


_rows_module = None
_rows_attempted = False


def softevi_rows_available() -> bool:
    """Whether the row-form top-k forward (`softevi_rows.cu`) is usable (lazily JIT-compiles once)."""
    global _rows_module, _rows_attempted
    if not _rows_attempted:
        _rows_attempted = True
        _rows_module = _jit_plain("pyjuice_softevi_rows", "softevi_rows.cu")
    return _rows_module is not None


def softevi_forward_rows(params, node_mars, Z, T, log_ex_p, data, vids, s_pids, nids, var_idmapping, keys, p_base,
                         elem_key, pt, num_keys, num_cats, num_latents, chunk, B, V, K, layer_num_nodes, node_offset,
                         threads = 128, unroll = 4):
    _rows_module.softevi_forward_rows(
        params, node_mars, Z, T, log_ex_p, data, vids, s_pids, nids, var_idmapping, keys, p_base, elem_key, pt,
        int(num_keys), int(num_cats), int(num_latents), int(chunk), int(B), int(V), int(K), int(layer_num_nodes),
        int(node_offset), int(threads), int(unroll))


def softevi_hot_flows(params, param_flows, G, keys, p_base, pf_base, num_hot, num_latents, num_cats):
    _rows_module.softevi_hot_flows(params, param_flows, G, keys, p_base, pf_base, int(num_hot), int(num_latents),
                                   int(num_cats))


def softevi_rows_table(params, keys, p_base, T, num_keys, num_latents, num_cats, l0, lc):
    _rows_module.softevi_rows_table(params, keys, p_base, T, int(num_keys), int(num_latents), int(num_cats), int(l0),
                                    int(lc))


def softevi_rows_z_cold(T, elem_key, pt, Zh, Z, B, V, K, num_latents, l0, lc):
    _rows_module.softevi_rows_z_cold(T, elem_key, pt, Zh, Z, int(B), int(V), int(K), int(num_latents), int(l0), int(lc))


def softevi_rows_epilogue(params, node_mars, Z, log_ex_p, data, vids, s_pids, nids, var_idmapping, layer_num_nodes, B,
                          node_offset, num_latents):
    _rows_module.softevi_rows_epilogue(params, node_mars, Z, log_ex_p, data, vids, s_pids, nids, var_idmapping,
                                       int(layer_num_nodes), int(B), int(node_offset), int(num_latents))


_lsevi_module = None
_lsevi_attempted = False


def latent_softevi_forward_available() -> bool:
    """Whether LatentSoftEvidence's CUDA forward (`latent_softevi.cu`) is usable (lazily JIT-compiles once)."""
    global _lsevi_module, _lsevi_attempted
    if not _lsevi_attempted:
        _lsevi_attempted = True
        _lsevi_module = _jit_plain("pyjuice_latent_softevi", "latent_softevi.cu")
    return _lsevi_module is not None


def latent_softevi_forward(latent_evidence_logp, node_mars, vids, var_idmapping, nids, node_offset, layer_num_nodes,
                           group_size):
    _lsevi_module.lsevi_forward(latent_evidence_logp, node_mars, vids, var_idmapping, nids, int(node_offset),
                                int(layer_num_nodes), int(group_size))


def latent_softevi_backward(node_flows, latent_evidence_logp_grad, vids, var_idmapping, nids, node_offset, layer_num_nodes,
                            group_size, logspace_flows):
    _lsevi_module.lsevi_backward(node_flows, latent_evidence_logp_grad, vids, var_idmapping, nids, int(node_offset),
                                 int(layer_num_nodes), int(group_size), bool(logspace_flows))
