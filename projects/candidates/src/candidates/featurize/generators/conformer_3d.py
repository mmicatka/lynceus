# projects/candidates/src/candidates/featurize/generators/conformer_3d.py


from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit.Chem import Mol, RemoveHs
from torch.utils.checkpoint import checkpoint

from .feature_generator import FeatureGenerator

DEFAULT_NOISE_STD = 0.06
DEFAULT_W_ENERGY = 1.0
DEFAULT_CUTOFF = 5.0
DEFAULT_BATCH_SIZE = 64

DEFAULT_ARTIFACT_PATH = Path(
    os.environ.get(
        "CONFORMER_3D_ARTIFACT_PATH",
        "../notebooks/experiments/conformer_3d_encoder_proto.pt",
    )
)


class GaussianRBF(nn.Module):
    """Gaussian radial basis functions with a smooth cosine cutoff envelope."""

    centers: torch.Tensor
    gamma: torch.Tensor

    def __init__(self, num_rbf: int = 32, cutoff: float = DEFAULT_CUTOFF) -> None:
        super().__init__()
        self.cutoff = cutoff
        centers = torch.linspace(0.5, cutoff, num_rbf)
        widths = torch.full_like(centers, (cutoff / num_rbf) * 1.5)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", 1.0 / (widths**2))

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        # Cosine envelope smoothly decays to 0 at cutoff
        envelope = 0.5 * (torch.cos(math.pi * dist / self.cutoff) + 1.0)
        envelope = envelope * (dist < self.cutoff).to(dist.dtype)
        rbf = torch.exp(-self.gamma * (dist.unsqueeze(-1) - self.centers) ** 2)
        return rbf * envelope.unsqueeze(-1)


class EquivariantInteractionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_rbf: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        # Message sub-network
        self.scalar_msg_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 3),
        )
        self.rbf_proj = nn.Linear(num_rbf, hidden_dim * 3)

        # Equivariant update sub-network
        self.vec_u = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.vec_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 3),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        s: torch.Tensor,  # (N, D)
        v: torch.Tensor,  # (N, D, 3)
        edge_index: torch.Tensor,  # (2, E)
        rbf: torch.Tensor,  # (E, K)
        unit_vec: torch.Tensor,  # (E, 3)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]

        # 1. Message phase
        phi = self.scalar_msg_net(s[src]) * self.rbf_proj(rbf)
        phi_s, phi_v_self, phi_v_dir = torch.split(phi, self.hidden_dim, dim=-1)

        msg_v = v[src] * phi_v_self.unsqueeze(-1) + phi_v_dir.unsqueeze(
            -1
        ) * unit_vec.unsqueeze(1)

        agg_s = torch.zeros_like(s)
        agg_v = torch.zeros_like(v)
        agg_s.index_add_(0, dst, phi_s.to(s.dtype))
        agg_v.index_add_(0, dst, msg_v.to(v.dtype))

        s = s + agg_s
        v = v + agg_v

        # 2. Intra-atom equivariant mixing phase
        v_perm = v.transpose(1, 2)  # (N, 3, D)
        u_v = self.vec_u(v_perm).transpose(1, 2)  # (N, D, 3)
        v_v = self.vec_v(v_perm).transpose(1, 2)  # (N, D, 3)

        v_norm = torch.sqrt((v_v**2).sum(dim=-1) + 1e-8)  # (N, D)
        v_inner = (u_v * v_v).sum(dim=-1)  # (N, D)

        upd = self.update_net(torch.cat([self.norm(s), v_norm], dim=-1))
        a_ss, a_sv, a_vv = torch.split(upd, self.hidden_dim, dim=-1)

        s = s + a_ss + a_sv * v_inner
        v = v + u_v * a_vv.unsqueeze(-1)
        return s, v


class Conformer3DEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = DEFAULT_CUTOFF,
        proj_dim: int = 128,
        max_atomic_num: int = 100,
        noise_std: float = DEFAULT_NOISE_STD,
    ) -> None:
        super().__init__()
        self.config = {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_rbf": num_rbf,
            "cutoff": cutoff,
            "proj_dim": proj_dim,
            "max_atomic_num": max_atomic_num,
            "noise_std": noise_std,
        }
        self.noise_std = noise_std
        self.atom_emb = nn.Embedding(max_atomic_num, hidden_dim)
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.blocks = nn.ModuleList(
            [
                EquivariantInteractionBlock(hidden_dim, num_rbf)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Head 1: Equivariant 3D coordinate denoising -> (N, 3)
        self.denoise_proj = nn.Linear(hidden_dim, 1, bias=False)

        # Head 2: Multi-conformer InfoNCE projection -> (2B, proj_dim)
        self.contrastive_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, proj_dim),
        )

        # Head 3: Relative conformer energy (kcal/mol) -> (2B,)
        self.atom_energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        batch: torch.Tensor,
        edge_index: torch.Tensor,
        num_graphs: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        rel_vec = pos[dst] - pos[src]
        dist = torch.linalg.norm(rel_vec, dim=-1).clamp(min=1e-6)
        unit_vec = rel_vec / dist.unsqueeze(-1)
        rbf = self.rbf(dist)

        s = self.atom_emb(z.clamp(min=0, max=self.config["max_atomic_num"] - 1))
        target_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else s.dtype
        )
        s = s.to(target_dtype)
        v = torch.zeros(s.size(0), s.size(1), 3, device=s.device, dtype=target_dtype)

        for block in self.blocks:
            if self.training:
                s, v = checkpoint(
                    block, s, v, edge_index, rbf, unit_vec, use_reentrant=False
                )
            else:
                s, v = block(s, v, edge_index, rbf, unit_vec)

        s = self.out_norm(s.float())
        pred_noise = self.denoise_proj(v.float().transpose(1, 2)).squeeze(-1)

        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0

        # Size-invariant mean + within-conformer standard deviation pooling
        counts = torch.zeros(num_graphs, device=s.device, dtype=s.dtype)
        counts.index_add_(
            0, batch, torch.ones(batch.size(0), device=s.device, dtype=s.dtype)
        )
        counts_clamped = counts.clamp(min=1.0).unsqueeze(-1)

        mean_pool = torch.zeros(num_graphs, s.size(1), device=s.device, dtype=s.dtype)
        mean_pool.index_add_(0, batch, s)
        mean_pool = mean_pool / counts_clamped

        sq_diff = (s - mean_pool[batch]) ** 2
        var_pool = torch.zeros(num_graphs, s.size(1), device=s.device, dtype=s.dtype)
        var_pool.index_add_(0, batch, sq_diff)
        std_pool = torch.sqrt(var_pool / counts_clamped + 1e-6)

        atom_e = self.atom_energy_head(s).squeeze(-1).float()  # (N,)
        pred_de = torch.zeros(num_graphs, device=s.device, dtype=torch.float32)
        pred_de.index_add_(0, batch, atom_e)

        graph_emb = torch.cat([mean_pool, std_pool], dim=-1)  # (G, 2*D)
        return graph_emb, pred_noise, pred_de

    def compute_losses(
        self,
        batch_dict: dict[str, torch.Tensor],
        temperature: float = 0.1,
        w_denoise: float = 1.0,
        w_contrastive: float = 0.5,
        w_energy: float = 0.2,
    ) -> dict[str, torch.Tensor]:
        num_mols = int(batch_dict["num_molecules"].item())
        num_graphs = num_mols * 2

        graph_emb, pred_noise, pred_de = self.encode(
            z=batch_dict["z"],
            pos=batch_dict["pos"],
            batch=batch_dict["batch"],
            edge_index=batch_dict["edge_index"],
            num_graphs=num_graphs,
        )

        with torch.amp.autocast(device_type=graph_emb.device.type, enabled=False):
            graph_emb_f = graph_emb.float()
            pred_noise_f = pred_noise.float()

            # 1. Normalized 3D Denoising Loss
            target_noise = batch_dict["noise"].float() / self.noise_std
            loss_denoise = F.smooth_l1_loss(pred_noise_f, target_noise)

            # 2. Symmetric Multi-Conformer InfoNCE Loss
            proj = F.normalize(self.contrastive_head(graph_emb_f), dim=-1)
            logits = (proj @ proj.T) / temperature
            logits = logits.masked_fill(
                torch.eye(num_graphs, device=logits.device, dtype=torch.bool),
                float("-inf"),
            )
            pos_targets = torch.arange(num_graphs, device=logits.device) ^ 1
            loss_contrastive = F.cross_entropy(logits, pos_targets)

            # 3. Relative Conformer Energy Loss (kcal/mol)
            loss_energy = F.smooth_l1_loss(pred_de, batch_dict["delta_e"].float())

        total_loss = (
            w_denoise * loss_denoise
            + w_contrastive * loss_contrastive
            + w_energy * loss_energy
        )
        return {
            "loss": total_loss,
            "denoise": loss_denoise.detach(),
            "contrastive": loss_contrastive.detach(),
            "energy": loss_energy.detach(),
            "graph_emb": graph_emb.detach(),
            "pred_de": pred_de.detach(),
        }


def _extract_boltzmann_weights(mol: Mol, n_confs: int) -> np.ndarray:
    # Check per-conformer property first
    conf_weights: list[float] = []
    for cid in range(n_confs):
        conf = mol.GetConformer(cid)
        if conf.HasProp("boltzmann_weight"):
            conf_weights.append(conf.GetDoubleProp("boltzmann_weight"))
    if len(conf_weights) == n_confs:
        arr = np.asarray(conf_weights, dtype=np.float32)
        total = float(arr.sum())
        if total > 0:
            return arr / total

    # Check molecule-level serialized weights property
    for prop_name in ("_boltzmann_weights", "boltzmann_weights"):
        if mol.HasProp(prop_name):
            parsed = json.loads(mol.GetProp(prop_name))
            if len(parsed) == n_confs:
                arr = np.asarray(parsed, dtype=np.float32)
                total = float(arr.sum())
                if total > 0:
                    return arr / total

    return np.full(n_confs, 1.0 / n_confs, dtype=np.float32)


class Conformer3DFeature(FeatureGenerator):
    name = "conformer_3d"
    device: Literal["cpu", "gpu"] = "gpu"

    DEFAULT_HIDDEN_DIM = 128
    DEFAULT_MICRO_BATCH = 128

    def __init__(
        self,
        artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        micro_batch_size: int = DEFAULT_MICRO_BATCH,
        include_std: bool = True,
        include_entropy: bool = True,
    ) -> None:
        self._artifact_path = Path(artifact_path)
        self._emb_dim = hidden_dim * 2
        self._micro_batch_size = micro_batch_size
        self._include_std = include_std
        self._include_entropy = include_entropy

        self._output_dim = (
            self._emb_dim
            + (self._emb_dim if include_std else 0)
            + (1 if include_entropy else 0)
        )
        self._model: Conformer3DEncoder | None = None
        self._cutoff: float = 4.5
        self._remove_hs: bool = True
        self._torch_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _ensure_model(self) -> Conformer3DEncoder:
        if self._model is not None:
            return self._model

        artifact = torch.load(
            self._artifact_path, map_location="cpu", weights_only=True
        )
        cfg = artifact.get("model_config") or artifact.get("config")
        if cfg is None:
            raise KeyError(
                f"Expected 'model_config' or 'config' in {self._artifact_path}, "
                f"found keys: {list(artifact.keys())}"
            )
        prep = artifact.get("preprocessing", {})

        self._cutoff = float(cfg["cutoff"])
        self._remove_hs = bool(prep.get("remove_hs", True))

        model = Conformer3DEncoder(**cfg).to(self._torch_device)
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        self._model = model
        return model

    def feature_field_name(self) -> str:
        return self.name

    def feature_field_type(self) -> pa.DataType:
        return pa.list_(pa.float32(), self._output_dim)

    def placeholder_value(self) -> list[float]:
        return [0.0] * self._output_dim

    @torch.inference_mode()
    def compute_batch(self, batch: list[Mol]) -> list[list[float] | None]:
        model = self._ensure_model()
        results: list[list[float] | None] = [None] * len(batch)

        prepared: list[tuple[int, torch.Tensor, list[torch.Tensor], np.ndarray]] = []
        for idx, mol in enumerate(batch):
            if mol is None:
                continue
            n_confs = mol.GetNumConformers()
            if n_confs == 0:
                continue

            weights = _extract_boltzmann_weights(mol, n_confs)
            work_mol = RemoveHs(mol) if self._remove_hs else mol
            if work_mol.GetNumAtoms() == 0:
                continue

            z = torch.tensor(
                [a.GetAtomicNum() for a in work_mol.GetAtoms()], dtype=torch.long
            )
            coords: list[torch.Tensor] = []
            for cid in range(n_confs):
                pos = torch.tensor(
                    work_mol.GetConformer(cid).GetPositions(), dtype=torch.float32
                )
                coords.append(pos - pos.mean(dim=0, keepdim=True))

            prepared.append((idx, z, coords, weights))

        use_amp = self._torch_device.type == "cuda"

        for start in range(0, len(prepared), self._micro_batch_size):
            chunk = prepared[start : start + self._micro_batch_size]
            z_list, pos_list, batch_list, src_list, dst_list = [], [], [], [], []
            atom_offset = 0
            graph_idx = 0
            spans: list[tuple[int, int, int, np.ndarray]] = []

            for orig_idx, z, coords, weights in chunk:
                n_atoms = z.size(0)
                g_start = graph_idx
                for pos in coords:
                    dist = torch.cdist(pos, pos)
                    src, dst = torch.where((dist < self._cutoff) & (dist > 1e-6))
                    z_list.append(z)
                    pos_list.append(pos)
                    batch_list.append(
                        torch.full((n_atoms,), graph_idx, dtype=torch.long)
                    )
                    src_list.append(src + atom_offset)
                    dst_list.append(dst + atom_offset)
                    atom_offset += n_atoms
                    graph_idx += 1
                spans.append((orig_idx, g_start, graph_idx, weights))

            with torch.amp.autocast(
                device_type=self._torch_device.type, enabled=use_amp
            ):
                graph_emb, _, _ = model.encode(
                    z=torch.cat(z_list).to(self._torch_device, non_blocking=True),
                    pos=torch.cat(pos_list).to(self._torch_device, non_blocking=True),
                    batch=torch.cat(batch_list).to(
                        self._torch_device, non_blocking=True
                    ),
                    edge_index=torch.stack(
                        [torch.cat(src_list), torch.cat(dst_list)]
                    ).to(self._torch_device, non_blocking=True),
                    num_graphs=graph_idx,
                )

            graph_emb_f = graph_emb.float()
            for orig_idx, g_start, g_end, w_np in spans:
                w = torch.from_numpy(w_np).to(self._torch_device)
                c_embs = graph_emb_f[g_start:g_end]
                w_col = w.unsqueeze(-1)
                b_mean = (c_embs * w_col).sum(dim=0)

                parts = [b_mean.cpu().numpy()]
                if self._include_std:
                    b_std = torch.sqrt(
                        (((c_embs - b_mean.unsqueeze(0)) ** 2) * w_col).sum(dim=0)
                        + 1e-8
                    )
                    parts.append(b_std.cpu().numpy())
                if self._include_entropy:
                    entropy = float(-np.sum(w_np * np.log(np.clip(w_np, 1e-12, 1.0))))
                    parts.append(np.array([entropy], dtype=np.float32))

                results[orig_idx] = np.concatenate(parts, axis=0).tolist()

        return results
