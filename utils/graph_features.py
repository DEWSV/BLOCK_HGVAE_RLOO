"""Original EGFR Phase01 features; no training or data splitting."""
from __future__ import annotations
from collections import Counter
import dgl
import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator

ELEMENTS = (
    "C", "N", "O", "S", "F", "P", "Cl", "Br", "I",
    "B", "Si", "Fe", "Zn", "Cu", "Mn", "Mo",
)


ELEMENT_TO_INDEX = {name: idx for idx, name in enumerate(ELEMENTS)}


NODE_DIM = 41


EDGE_DIM = 10


HYBRIDIZATION_TO_INDEX = {
    Chem.rdchem.HybridizationType.SP: 0,
    Chem.rdchem.HybridizationType.SP2: 1,
    Chem.rdchem.HybridizationType.SP3: 2,
    Chem.rdchem.HybridizationType.SP3D: 3,
    Chem.rdchem.HybridizationType.SP3D2: 4,
    Chem.rdchem.HybridizationType.UNSPECIFIED: 5,
}


BOND_TYPES_TO_INDEX = {
    Chem.rdchem.BondType.SINGLE: 0,
    Chem.rdchem.BondType.DOUBLE: 1,
    Chem.rdchem.BondType.TRIPLE: 2,
    Chem.rdchem.BondType.AROMATIC: 3,
}


MORGAN_DIM = 1024


DESCRIPTOR_NAMES = (
    "MolWt",
    "ExactMolWt",
    "HeavyAtomMolWt",
    "MolLogP",
    "MolMR",
    "TPSA",
    "LabuteASA",
    "HeavyAtomCount",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumValenceElectrons",
    "NumRadicalElectrons",
    "NHOHCount",
    "NOCount",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "NumAromaticHeterocycles",
    "NumAromaticCarbocycles",
    "FractionCSP3",
    "BertzCT",
    "BalabanJ",
    "Chi0",
    "Chi1",
    "Chi2n",
    "Chi3n",
    "Kappa1",
    "Kappa2",
    "Kappa3",
)


FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=MORGAN_DIM,
    includeChirality=True,
)


DESCRIPTOR_FUNCTIONS = tuple(getattr(Descriptors, name) for name in DESCRIPTOR_NAMES)


FEATURE_NAMES = (
    [f"morgan_r2_{idx:04d}" for idx in range(MORGAN_DIM)]
    + [f"rdkit_{name}" for name in DESCRIPTOR_NAMES]
)


def atom_features(atom: Chem.Atom) -> np.ndarray:
    x = np.zeros(NODE_DIM, dtype=np.float32)

    # 0:17 element one-hot, with index 16 reserved for "other".
    x[ELEMENT_TO_INDEX.get(atom.GetSymbol(), 16)] = 1.0

    # 17:24 degree one-hot: 0, 1, 2, 3, 4, 5, >=6.
    x[17 + min(int(atom.GetDegree()), 6)] = 1.0

    # 24 formal charge.
    x[24] = float(atom.GetFormalCharge())

    # 25:32 hybridization one-hot.
    x[25 + HYBRIDIZATION_TO_INDEX.get(atom.GetHybridization(), 6)] = 1.0

    # 32 aromaticity.
    x[32] = float(atom.GetIsAromatic())

    # 33:38 total-H one-hot: 0, 1, 2, 3, >=4.
    x[33 + min(int(atom.GetTotalNumHs(includeNeighbors=True)), 4)] = 1.0

    # 38:41 chirality one-hot.
    chiral = atom.GetChiralTag()
    if chiral == Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
        x[38] = 1.0
    elif chiral == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW:
        x[39] = 1.0
    else:
        x[40] = 1.0

    return x


def bond_features(bond: Chem.Bond) -> np.ndarray:
    e = np.zeros(EDGE_DIM, dtype=np.float32)

    bond_idx = BOND_TYPES_TO_INDEX.get(bond.GetBondType())
    if bond_idx is not None:
        e[bond_idx] = 1.0

    e[4] = float(bond.GetIsConjugated())
    e[5] = float(bond.IsInRing())

    stereo = bond.GetStereo()
    if stereo == Chem.rdchem.BondStereo.STEREONONE:
        e[6] = 1.0
    elif stereo == Chem.rdchem.BondStereo.STEREOZ:
        e[7] = 1.0
    elif stereo == Chem.rdchem.BondStereo.STEREOE:
        e[8] = 1.0
    else:
        e[9] = 1.0

    return e


def mol_to_dgl(mol: Chem.Mol) -> dgl.DGLGraph:
    num_atoms = mol.GetNumAtoms()

    atom_array = np.empty((num_atoms, NODE_DIM), dtype=np.float32)
    for atom in mol.GetAtoms():
        atom_array[atom.GetIdx()] = atom_features(atom)

    num_bonds = mol.GetNumBonds()
    edge_count = num_bonds * 2

    src = np.empty(edge_count, dtype=np.int64)
    dst = np.empty(edge_count, dtype=np.int64)
    edge_array = np.empty((edge_count, EDGE_DIM), dtype=np.float32)
    bond_indices = np.empty(edge_count, dtype=np.int64)
    reversed_flags = np.empty(edge_count, dtype=np.int64)

    for bond_idx, bond in enumerate(mol.GetBonds()):
        j = bond_idx * 2
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()

        src[j], dst[j] = a, b
        src[j + 1], dst[j + 1] = b, a

        features = bond_features(bond)
        edge_array[j] = features
        edge_array[j + 1] = features

        bond_indices[j:j + 2] = bond_idx
        reversed_flags[j:j + 2] = (0, 1)

    graph = dgl.graph(
        (torch.from_numpy(src), torch.from_numpy(dst)),
        num_nodes=num_atoms,
    )
    graph.ndata["x"] = torch.from_numpy(atom_array)
    graph.edata["edge_attr"] = torch.from_numpy(edge_array)
    graph.edata["bond_idx"] = torch.from_numpy(bond_indices)
    graph.edata["orig_eid"] = torch.arange(edge_count, dtype=torch.int64)
    graph.edata["raw_id"] = torch.arange(edge_count, dtype=torch.int64)
    graph.edata["is_reverse"] = torch.from_numpy(reversed_flags)

    return graph


def mol_to_vector(mol: Chem.Mol, descriptor_stats: Counter) -> np.ndarray:
    features = np.zeros(MORGAN_DIM + len(DESCRIPTOR_NAMES), dtype=np.float32)

    bitvec = FINGERPRINT_GENERATOR.GetFingerprint(mol)
    fp_numpy = np.zeros(MORGAN_DIM, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(bitvec, fp_numpy)
    features[:MORGAN_DIM] = fp_numpy

    for offset, (name, func) in enumerate(zip(DESCRIPTOR_NAMES, DESCRIPTOR_FUNCTIONS)):
        try:
            value = float(func(mol))
        except Exception:
            value = float("nan")

        if not np.isfinite(value):
            descriptor_stats[name] += 1
            value = 0.0

        features[MORGAN_DIM + offset] = value

    return features

