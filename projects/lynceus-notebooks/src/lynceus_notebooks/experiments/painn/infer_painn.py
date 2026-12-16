import torch

from lynceus_notebooks.experiments.painn.painn_surrogate import PaiNNDockingSurrogate


def _dynamic_batch_size(max_n: int, k: int, is_multi: bool) -> int:
    # Tuned for RTX 3070 (8 GB) under bfloat16 inference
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
def predict_painn(
    model: PaiNNDockingSurrogate,
    ids: list[str],
    atomic_nums_list: list[torch.Tensor],
    coords_list: list[torch.Tensor],
    device: torch.device = torch.device("cuda"),
) -> list[tuple[str, float]]:
    """
    Scores molecules (either (N,) single-conformer or (K, N) multi-conformer)
    using length-sorted dynamic batching and returns
     (id, score) pairs in original order.
    """
    model = model.to(device).eval()
    total = len(ids)
    if total == 0:
        return []

    is_multi = atomic_nums_list[0].dim() == 2

    # Sort indices by heavy-atom count N to minimize O(N^2) padding overhead
    order = sorted(
        range(total),
        key=lambda idx: atomic_nums_list[idx].shape[-1],
    )

    preds_out = [0.0] * total
    cursor = 0

    while cursor < total:
        # Peek ahead to determine bucket batch size from local N_max
        probe_end = min(cursor + 64, total)
        probe_max_n = max(
            atomic_nums_list[i].shape[-1] for i in order[cursor:probe_end]
        )
        probe_k = atomic_nums_list[order[cursor]].shape[0] if is_multi else 1
        bs = _dynamic_batch_size(probe_max_n, probe_k, is_multi)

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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                scores = model(
                    z_pad.to(device, non_blocking=True),
                    c_pad.to(device, non_blocking=True),
                    a_mask.to(device, non_blocking=True),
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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                scores = model(
                    z_pad.to(device, non_blocking=True),
                    c_pad.to(device, non_blocking=True),
                    a_mask.to(device, non_blocking=True),
                    conf_mask=c_mask.to(device, non_blocking=True),
                )

        for bi, orig_idx in enumerate(batch_indices):
            preds_out[orig_idx] = float(scores[bi].item())

    return list(zip(ids, preds_out))
