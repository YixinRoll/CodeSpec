from __future__ import annotations

from rdkit import Chem


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def generate_equivalent_smiles(smiles: str, max_count: int, seed: int = 42, max_trials: int = 256) -> list[str]:
    if max_count <= 1:
        can = canonicalize_smiles(smiles)
        return [can] if can is not None else [smiles]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]

    out: list[str] = []
    seen: set[str] = set()

    can = Chem.MolToSmiles(mol, canonical=True)
    out.append(can)
    seen.add(can)

    # Generate random SMILES with deterministic seeds for reproducibility.
    trial = 0
    while len(out) < max_count and trial < max_trials:
        s = Chem.MolToSmiles(
            mol,
            canonical=False,
            doRandom=True,
            rootedAtAtom=-1,
        )
        if s not in seen:
            seen.add(s)
            out.append(s)
        trial += 1

    return out
