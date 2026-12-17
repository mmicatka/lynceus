import torch
from rdkit import Chem


def mol_binary_to_tensors(
    mol_bytes: bytes,
    single_conformer: bool = False,
    remove_hs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Converts serialized RDKit Mol binary with K conformers into centered tensors.
    Returns:
      - If single_conformer=True:  atomic_nums (N,), coords (N, 3)
      - If single_conformer=False: atomic_nums (K, N), coords (K, N, 3)
    """
    mol = Chem.Mol(mol_bytes)  # ty: ignore[no-matching-overload]
    if remove_hs:
        mol = Chem.RemoveHs(mol)

    num_confs = mol.GetNumConformers()
    if num_confs == 0:
        raise ValueError("RDKit Mol contains zero conformers.")

    z_1d = torch.tensor(
        [atom.GetAtomicNum() for atom in mol.GetAtoms()],
        dtype=torch.long,
    )

    if single_conformer:
        pos = torch.tensor(
            mol.GetConformer(0).GetPositions(),
            dtype=torch.float32,
        )
        pos = pos - pos.mean(dim=0, keepdim=True)
        return z_1d, pos

    coords_list = []
    for cid in range(num_confs):
        pos = torch.tensor(
            mol.GetConformer(cid).GetPositions(),
            dtype=torch.float32,
        )
        pos = pos - pos.mean(dim=0, keepdim=True)
        coords_list.append(pos)

    coords = torch.stack(coords_list, dim=0)  # (K, N, 3)
    atomic_nums = z_1d.unsqueeze(0).expand(num_confs, -1)  # (K, N)
    return atomic_nums, coords
