# projects/surrogate-model/src/surrogate_model/models/painn/model.py


import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineCutoff(nn.Module):
    def __init__(self, cutoff: float = 5.0):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        return cutoffs * (distances < self.cutoff).to(distances.dtype)


class BesselRBF(nn.Module):
    freqs: torch.Tensor

    def __init__(self, num_rbf: int = 20, cutoff: float = 5.0):
        super().__init__()
        self.cutoff = cutoff
        freqs = torch.arange(1, num_rbf + 1, dtype=torch.float32) * math.pi / cutoff
        self.register_buffer("freqs", freqs)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = distances.unsqueeze(-1).clamp(min=1e-6)
        return math.sqrt(2.0 / self.cutoff) * torch.sin(d * self.freqs) / d


class PaiNNMessage(nn.Module):
    def __init__(self, hidden_dim: int, num_rbf: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scalar_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.rbf_proj = nn.Linear(num_rbf, 3 * hidden_dim)

    def forward(
        self,
        s: torch.Tensor,  # (B, N, F)
        v: torch.Tensor,  # (B, N, 3, F)
        rbf: torch.Tensor,  # (B, N, N, num_rbf)
        unit_vec: torch.Tensor,  # (B, N, N, 3)
        pair_mask: torch.Tensor,  # (B, N, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        phi = self.scalar_net(s)
        w = self.rbf_proj(rbf) * pair_mask.unsqueeze(-1).to(rbf.dtype)

        xw = phi.unsqueeze(1) * w
        w_ss, w_sv, w_vv = torch.split(xw, self.hidden_dim, dim=-1)

        deg = pair_mask.sum(dim=2, keepdim=True).to(s.dtype)
        inv_sqrt_deg = torch.rsqrt(deg.clamp(min=1.0))
        has_nbrs = (deg > 0).to(s.dtype)

        ds = w_ss.sum(dim=2) * inv_sqrt_deg * has_nbrs

        v_neighbor = v.unsqueeze(1) * w_vv.unsqueeze(3)
        v_radial = w_sv.unsqueeze(3) * unit_vec.unsqueeze(-1)
        dv = (
            (v_neighbor + v_radial).sum(dim=2)
            * inv_sqrt_deg.unsqueeze(-1)
            * has_nbrs.unsqueeze(-1)
        )

        return s + ds, v + dv


class PaiNNUpdate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.u_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ctx_norm = nn.LayerNorm(2 * hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(
        self, s: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_v = self.u_proj(v)
        v_v = self.v_proj(v)

        v_norm = torch.sqrt((v_v * v_v).sum(dim=2) + 1e-8)
        ctx = self.ctx_norm(torch.cat([s, v_norm], dim=-1))
        a_vv, a_sv, a_ss = torch.split(self.mlp(ctx), self.hidden_dim, dim=-1)

        gate_vv = torch.tanh(a_vv)
        inner = (u_v * v_v).sum(dim=2)

        u_norm = torch.sqrt((u_v * u_v).sum(dim=2) + 1e-8)
        safe_inner = inner / (u_norm * v_norm + 1e-6).clamp(min=1.0) * v_norm

        s_out = s + a_ss + a_sv * safe_inner
        v_out = v + gate_vv.unsqueeze(2) * u_v
        return s_out, v_out


class PaiNNDockingSurrogate(nn.Module):
    """
    SE(3)-invariant docking score predictor with optional K-conformer soft-min pooling.
    Input shapes:
      - Single-conformer: atomic_nums (B, N), coords (B, N, 3), atom_mask (B, N)
      - Multi-conformer: atomic_nums (B, K, N), coords (B, K, N, 3), atom_mask (B, K, N)
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 20,
        cutoff: float = 5.0,
        max_z: int = 100,
        pool_tau: float = 0.25,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cutoff = cutoff
        self.pool_tau = pool_tau

        self.atom_emb = nn.Embedding(max_z, hidden_dim, padding_idx=0)
        self.rbf = BesselRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.cutoff_fn = CosineCutoff(cutoff=cutoff)

        self.interactions = nn.ModuleList(
            [PaiNNMessage(hidden_dim, num_rbf) for _ in range(num_layers)]
        )
        self.updates = nn.ModuleList(
            [PaiNNUpdate(hidden_dim) for _ in range(num_layers)]
        )

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.output_bias = nn.Parameter(torch.zeros(1))

    def _encode_conformers(
        self,
        atomic_nums: torch.Tensor,  # (M, N)
        coords: torch.Tensor,  # (M, N, 3)
        atom_mask: torch.Tensor,  # (M, N) bool
    ) -> torch.Tensor:
        M, N = atomic_nums.shape
        s = self.atom_emb(atomic_nums)  # (M, N, F)
        v = torch.zeros(M, N, 3, self.hidden_dim, device=s.device, dtype=s.dtype)

        # Pairwise vectors r_j - r_i: (M, N, N, 3)
        diff = coords.unsqueeze(1) - coords.unsqueeze(2)
        dist = torch.sqrt((diff**2).sum(dim=-1) + 1e-8)  # (M, N, N)
        unit_vec = diff / dist.unsqueeze(-1)

        diag_mask = ~torch.eye(N, device=s.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = (
            atom_mask.unsqueeze(1)
            & atom_mask.unsqueeze(2)
            & diag_mask
            & (dist < self.cutoff)
        )

        rbf_feat = self.rbf(dist) * self.cutoff_fn(dist).unsqueeze(-1)

        for msg, upd in zip(self.interactions, self.updates):
            s, v = msg(s, v, rbf_feat, unit_vec, pair_mask)
            s, v = upd(s, v)

        atom_scores = self.readout(s).squeeze(-1)  # (M, N)
        atom_scores = atom_scores * atom_mask.to(atom_scores.dtype)
        return atom_scores.sum(dim=-1) + self.output_bias  # (M,)

    def forward(
        self,
        atomic_nums: torch.Tensor,
        coords: torch.Tensor,
        atom_mask: torch.Tensor,
        conf_mask: torch.Tensor | None = None,  # (B, K) bool if multi-conformer
    ) -> torch.Tensor:
        if atomic_nums.dim() == 2:
            return self._encode_conformers(atomic_nums, coords, atom_mask)

        B, K, N = atomic_nums.shape
        scores_flat = self._encode_conformers(
            atomic_nums.reshape(B * K, N),
            coords.reshape(B * K, N, 3),
            atom_mask.reshape(B * K, N),
        )
        conf_scores = scores_flat.view(B, K)

        if conf_mask is not None:
            conf_scores = conf_scores.masked_fill(~conf_mask, float("inf"))

        # Soft-min (LogSumExp) pooling over conformers
        return -self.pool_tau * torch.logsumexp(-conf_scores / self.pool_tau, dim=-1)


class TailRankingDockingLoss(nn.Module):
    """
    Combines Huber regression with pairwise margin ranking anchored on top-q% binders
    (more negative docking scores) to maximize extreme early enrichment (BEDROC 160.9).
    """

    def __init__(
        self,
        rank_weight: float = 0.5,
        margin: float = 0.25,
        tail_quantile: float = 0.05,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.rank_weight = rank_weight
        self.margin = margin
        self.tail_quantile = tail_quantile
        self.huber_delta = huber_delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        reg_loss = F.huber_loss(pred, target, delta=self.huber_delta)

        # Identify left-tail threshold (lowest/most negative docking scores)
        cutoff_val = torch.quantile(target.detach(), self.tail_quantile)
        is_tail = target <= cutoff_val  # (B,)

        # Valid ordered pairs (i, j) where i is a tail binder and strictly better than j
        valid_pairs = is_tail.unsqueeze(1) & (
            target.unsqueeze(1) < target.unsqueeze(0) - 1e-3
        )
        if not valid_pairs.any():
            return reg_loss

        # We want pred[i] + margin <= pred[j] => violation = pred[i] - pred[j] + margin
        diff_pred = pred.unsqueeze(1) - pred.unsqueeze(0) + self.margin
        pair_losses = F.relu(diff_pred)[valid_pairs]
        return reg_loss + self.rank_weight * pair_losses.mean()
