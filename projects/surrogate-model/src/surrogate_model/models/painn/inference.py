# projects/surrogate-model/src/surrogate_model/models/painn/inference.py


from contextlib import nullcontext

import numpy as np
import torch

from surrogate_model.models.painn.model import PaiNNDockingSurrogate


def resolve_device(device: torch.device | None = None) -> torch.device:
    if device is not None:
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _dynamic_batch_size(max_n: int, k: int, is_multi: bool) -> int:
    effective_k = k if is_multi else 1
    budget = 16384 // max(1, effective_k)
    if max_n <= 24:
        return min(512, budget)
    if max_n <= 36:
        return min(256, budget)
    if max_n <= 48:
        return min(128, budget)
    return min(64, budget)


@torch.inference_mode()
def predict_painn_raw(
    model: PaiNNDockingSurrogate,
    atomic_nums_list: list[torch.Tensor],
    coords_list: list[torch.Tensor],
    device: torch.device | None = None,
    max_batch_size: int | None = None,
) -> np.ndarray:
    """
    Runs length-sorted dynamic batching and returns raw model outputs in original order:
    - continuous: predicted affinity_kcal_mol
    - binary: raw logits
    """
    total = len(atomic_nums_list)
    if total == 0:
        return np.empty(0, dtype=np.float32)

    dev = resolve_device(device)
    model = model.to(dev).eval()
    is_multi = atomic_nums_list[0].dim() == 2

    order = sorted(range(total), key=lambda idx: atomic_nums_list[idx].shape[-1])
    preds_out = np.empty(total, dtype=np.float32)
    cursor = 0
    probe_window = min(64, max_batch_size) if max_batch_size is not None else 64

    while cursor < total:
        probe_end = min(cursor + probe_window, total)
        probe_slice = order[cursor:probe_end]
        probe_max_n = max(atomic_nums_list[i].shape[-1] for i in probe_slice)
        probe_k = (
            max(atomic_nums_list[i].shape[0] for i in probe_slice) if is_multi else 1
        )
        bs = _dynamic_batch_size(probe_max_n, probe_k, is_multi)
        if max_batch_size is not None:
            bs = min(bs, max_batch_size)

        batch_indices = order[cursor : cursor + bs]
        cursor += len(batch_indices)

        b_len = len(batch_indices)
        max_n = max(atomic_nums_list[i].shape[-1] for i in batch_indices)

        if not is_multi:
            z_pad = torch.zeros((b_len, max_n), dtype=torch.long)
            c_pad = torch.zeros((b_len, max_n, 3), dtype=torch.float32)
            a_mask = torch.zeros((b_len, max_n), dtype=torch.bool)

            for bi, orig_idx in enumerate(batch_indices):
                z = atomic_nums_list[orig_idx]
                c = coords_list[orig_idx]
                n = z.shape[0]
                z_pad[bi, :n] = z
                c_pad[bi, :n] = c
                a_mask[bi, :n] = True

            with _autocast_context(dev):
                scores = model(
                    z_pad.to(dev, non_blocking=True),
                    c_pad.to(dev, non_blocking=True),
                    a_mask.to(dev, non_blocking=True),
                )
        else:
            max_k = max(atomic_nums_list[i].shape[0] for i in batch_indices)
            z_pad = torch.zeros((b_len, max_k, max_n), dtype=torch.long)
            c_pad = torch.zeros((b_len, max_k, max_n, 3), dtype=torch.float32)
            a_mask = torch.zeros((b_len, max_k, max_n), dtype=torch.bool)
            c_mask = torch.zeros((b_len, max_k), dtype=torch.bool)

            for bi, orig_idx in enumerate(batch_indices):
                z = atomic_nums_list[orig_idx]
                c = coords_list[orig_idx]
                k, n = z.shape
                z_pad[bi, :k, :n] = z
                c_pad[bi, :k, :n] = c
                a_mask[bi, :k, :n] = True
                c_mask[bi, :k] = True

            with _autocast_context(dev):
                scores = model(
                    z_pad.to(dev, non_blocking=True),
                    c_pad.to(dev, non_blocking=True),
                    a_mask.to(dev, non_blocking=True),
                    conf_mask=c_mask.to(dev, non_blocking=True),
                )

        scores_np = scores.float().cpu().numpy()
        for bi, orig_idx in enumerate(batch_indices):
            preds_out[orig_idx] = scores_np[bi]

    return preds_out
