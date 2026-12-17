"""RAVEN-compatible graph encoding with optional reversible molecular metadata.
The historical 41/10D features are deliberately left untouched.
"""
import torch
from rdkit import Chem
from .graph_features import mol_to_dgl, ELEMENTS


def mol_to_graph(mol_or_smiles):
    mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    graph = mol_to_dgl(mol)
    atom_rows = [[a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(), int(a.GetChiralTag()),
                  a.GetNumExplicitHs(), int(a.GetNoImplicit()), a.GetNumRadicalElectrons(),
                  int(a.GetIsAromatic()), a.GetAtomMapNum()] for a in mol.GetAtoms()]
    bond_rows = []
    for b in mol.GetBonds():
        stereo_atoms = list(b.GetStereoAtoms())
        stereo_atoms = stereo_atoms if len(stereo_atoms) == 2 else [-1, -1]
        row = [int(b.GetBondType()), int(b.GetIsAromatic()), int(b.GetIsConjugated()),
               int(b.GetStereo()), int(b.GetBondDir()), *stereo_atoms]
        bond_rows.extend([row, row])
    graph.ndata['codec_atom'] = torch.tensor(atom_rows, dtype=torch.int64).reshape(-1, 9)
    graph.edata['codec_bond'] = torch.tensor(bond_rows, dtype=torch.int64).reshape(-1, 7)
    return graph


def _matches_graph(mol, graph):
    check = mol_to_dgl(mol)
    a, b = graph.edges(order='eid')
    x, y = check.edges(order='eid')
    return (torch.equal(a.cpu(), x) and torch.equal(b.cpu(), y)
            and torch.equal(graph.ndata['x'].cpu(), check.ndata['x'])
            and torch.equal(graph.edata['edge_attr'].cpu(), check.edata['edge_attr']))


def graph_to_mol(graph, source_smiles=None, allow_lossy=False):
    """Return (RDKit Mol or None, status). No guessed stereo/isotope in strict mode.

    New graphs: atom and bond metadata support structural reconstruction.
    Old graphs: recover from aligned original source SMILES, verify feature/order.
    With allow_lossy=True an old graph can produce an approximate typed skeleton.
    """
    graph = graph.cpu()
    if source_smiles:
        mol = Chem.MolFromSmiles(source_smiles)
        if mol is not None and _matches_graph(mol, graph):
            # For metadata-enriched graphs, also compare the complete reversible fields.
            if 'codec_atom' not in graph.ndata:
                return mol, 'source_verified'
            check = mol_to_graph(mol)
            if torch.equal(graph.ndata['codec_atom'], check.ndata['codec_atom']) and torch.equal(graph.edata['codec_bond'], check.edata['codec_bond']):
                return mol, 'source_verified'
    exact = 'codec_atom' in graph.ndata and 'codec_bond' in graph.edata
    if not exact and not allow_lossy:
        return None, 'legacy_graph_requires_aligned_source'
    if not graph.num_nodes():
        return None, 'empty_graph'
    rw = Chem.RWMol()
    try:
        if exact:
            for z, iso, charge, chiral, h, no_implicit, radicals, aromatic, atom_map in graph.ndata['codec_atom'].tolist():
                atom = Chem.Atom(z)
                atom.SetIsotope(iso)
                atom.SetFormalCharge(charge)
                atom.SetChiralTag(Chem.ChiralType.values[chiral])
                atom.SetNumExplicitHs(h)
                atom.SetNoImplicit(bool(no_implicit))
                atom.SetNumRadicalElectrons(radicals)
                atom.SetIsAromatic(bool(aromatic))
                atom.SetAtomMapNum(atom_map)
                rw.AddAtom(atom)
        else:
            for row in graph.ndata['x'].tolist():
                element = max(range(17), key=lambda i: row[i])
                if element >= len(ELEMENTS):
                    return None, 'unknown_element_in_legacy_graph'
                atom = Chem.Atom(ELEMENTS[element])
                atom.SetFormalCharge(int(row[24]))
                atom.SetIsAromatic(bool(row[32]))
                rw.AddAtom(atom)
        src, dst = graph.edges(order='eid')
        forward = torch.nonzero(graph.edata['is_reverse'] == 0, as_tuple=True)[0].tolist()
        forward.sort(key=lambda i: int(graph.edata['bond_idx'][i]))
        stereo = []
        for i in forward:
            a, b = int(src[i]), int(dst[i])
            if exact:
                kind, aromatic, conjugated, st, direction, st1, st2 = graph.edata['codec_bond'][i].tolist()
                bt = Chem.BondType.values[kind]
            else:
                row = graph.edata['edge_attr'][i].tolist()
                if max(row[:4]) != 1:
                    return None, 'unknown_bond_in_legacy_graph'
                bt = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)[row[:4].index(1)]
            rw.AddBond(a, b, bt)
            bond = rw.GetBondBetweenAtoms(a, b)
            if exact:
                bond.SetIsAromatic(bool(aromatic))
                bond.SetIsConjugated(bool(conjugated))
                bond.SetBondDir(Chem.BondDir.values[direction])
                stereo.append((bond.GetIdx(), st, st1, st2))
        mol = rw.GetMol()
        for idx, st, st1, st2 in stereo:
            bond = mol.GetBondWithIdx(idx)
            if st1 >= 0 and st2 >= 0:
                bond.SetStereoAtoms(st1, st2)
            bond.SetStereo(Chem.BondStereo.values[st])
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=False, force=True)
        if exact:
            check = mol_to_graph(mol)
            if (not _matches_graph(mol, graph) or not torch.equal(check.ndata['codec_atom'], graph.ndata['codec_atom']) or not torch.equal(check.edata['codec_bond'], graph.edata['codec_bond'])):
                return None, 'metadata_roundtrip_mismatch'
            return mol, 'metadata_reconstructed'
        return mol, 'lossy_legacy_graph'
    except (ValueError, RuntimeError, IndexError, KeyError, TypeError):
        return None, 'graph_reconstruction_failed'
