"""Exact EGFR BRICS serialization and port ordering; extracted from original source."""
from collections import defaultdict
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.BRICS import FindBRICSBonds
from rdkit.Chem.AllChem import ReactionFromSmarts

MAX_SYMMETRY_PORTS = 6


BOND_CHAR = {"SINGLE": "-", "DOUBLE": "=", "TRIPLE": "#", "AROMATIC": ":"}


@lru_cache(maxsize=16000)
def symmetry_order(fragment_smiles):
    mol = Chem.MolFromSmiles(fragment_smiles)
    ports = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    for i in ports:
        mol.GetAtomWithIdx(i).SetIsotope(0)
    n = len(ports)
    default = tuple(ports)
    if n > MAX_SYMMETRY_PORTS:
        return False, default

    groups = defaultdict(list)
    for i in ports:
        atom = mol.GetAtomWithIdx(i)
        atom.SetIsotope(1)
        groups[Chem.MolToSmiles(mol)].append(i)
        atom.SetIsotope(0)

    odd_groups = sum(len(g) % 2 for g in groups.values())
    if n <= 1 or n % 2 != odd_groups:
        return n == 1, default

    group_of = {i: tuple(g) for g in groups.values() for i in g}

    def permutations(pairs, remaining):
        if len(remaining) <= 1:
            left = [x[0] for x in pairs]
            right = [x[1] for x in pairs]
            yield tuple(left + remaining + list(reversed(right)))
            return
        for pos, left in enumerate(remaining):
            for right in remaining[-1:pos:-1]:
                if right in group_of[left]:
                    rest = list(remaining)
                    rest.remove(left)
                    rest.remove(right)
                    yield from permutations(pairs + [(left, right)], rest)

    def numbered_smiles(order):
        for i in ports:
            mol.GetAtomWithIdx(i).SetIsotope(0)
        for label, i in enumerate(order, 1):
            mol.GetAtomWithIdx(i).SetIsotope(label)
        return Chem.MolToSmiles(mol)

    last = default
    for order in permutations([], list(ports)):
        last = order
        if numbered_smiles(order) == numbered_smiles(tuple(reversed(order))):
            return True, order
    return False, last


def tokenize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "invalid_smiles", 0

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical)
    brics_pairs = []
    for item in FindBRICSBonds(mol):
        a, b = tuple(item[0])
        bond = mol.GetBondBetweenAtoms(a, b)
        # Keep stereogenic bonds intact; this DFS token format cannot encode
        # E/Z information if the stereogenic double bond itself is cut.
        if bond.GetStereo() != Chem.BondStereo.STEREONONE:
            continue
        brics_pairs.append((a, b))
    if not brics_pairs:
        return (canonical,), "ok", 0

    bond_ids = [mol.GetBondBetweenAtoms(a, b).GetIdx() for a, b in brics_pairs]
    cut = Chem.FragmentOnBonds(
        mol, bond_ids, addDummies=True,
        dummyLabels=[(i, i) for i in range(1, len(bond_ids) + 1)]
    )
    fragments = Chem.GetMolFrags(cut, asMols=True)
    if len(fragments) != len(bond_ids) + 1:
        return None, "non_tree_fragments", len(bond_ids)

    edges_by_label = defaultdict(list)
    fragment_info, symmetric = [], []
    for frag_idx, frag_mol in enumerate(fragments):
        initial = Chem.MolToSmiles(frag_mol, canonical=True, isomericSmiles=True)
        frag = Chem.MolFromSmiles(initial)
        is_symmetric, port_order = symmetry_order(initial)
        if is_symmetric:
            symmetric.append(frag_idx)

        for port_idx, atom_idx in enumerate(port_order, 1):
            atom = frag.GetAtomWithIdx(atom_idx)
            edge_id = atom.GetIsotope()
            atom.SetIsotope(port_idx)
            edges_by_label[edge_id].append((frag_idx, port_idx - 1))

        frag_smiles = Chem.MolToSmiles(frag, canonical=True, isomericSmiles=True)
        fragment_info.append((frag_smiles, len(port_order), Descriptors.ExactMolWt(frag)))

    if len(edges_by_label) != len(bond_ids) or any(len(v) != 2 for v in edges_by_label.values()):
        return None, "port_mapping_error", len(bond_ids)

    edges = [(a, pa, b, pb) for (a, pa), (b, pb) in edges_by_label.values()]
    root = max(range(len(fragment_info)), key=lambda i: fragment_info[i][2])
    n_ports = [x[1] for x in fragment_info]
    adjacency = {}
    for a, pa, b, pb in edges:
        adjacency[(a, pa)] = (b, pb)
        adjacency[(b, pb)] = (a, pa)

    sequence, visited, broken = [], set(), False

    def dfs(node, parent=None):
        nonlocal broken
        if node in visited:
            broken = True
            return
        visited.add(node)
        sequence.append(node)
        count = n_ports[node]
        flip = (
            count > 1 and node in symmetric and parent is not None
            and adjacency.get((node, 0), (-1, -1))[0] == parent
        )
        for k in range(count):
            port = count - 1 - k if flip else k
            pair = adjacency.get((node, port))
            if pair is None:
                broken = True
                return
            child = pair[0]
            if child == parent:
                if k != count - 1:
                    sequence.append(".")
            else:
                dfs(child, node)
            if broken:
                return

    dfs(root)
    if broken or len(visited) != len(fragment_info):
        return None, "ordered_dfs_error", len(bond_ids)

    return tuple("." if x == "." else fragment_info[x][0] for x in sequence), "ok", len(bond_ids)


def decode_ordered_dfs(sequence, n_ports):
    edges = []

    def walk(pos, parent=None, parent_port=None):
        node = sequence[pos]
        if node == ".":
            return pos, node
        children = []
        while pos < len(sequence):
            if len(children) == n_ports[node] - 1 and parent is not None:
                if "." not in children:
                    children.append(".")
            if len(children) == n_ports[node]:
                break
            pos, child = walk(pos + 1, node, len(children))
            children.append(child)
        if parent is not None:
            if children.count(".") != 1:
                return pos, "invalid_parent_port"
            edges.append((parent, parent_port, node, children.index(".")))
        return pos, node

    pos, _ = walk(0)
    return edges if pos == len(sequence) - 1 else None


@lru_cache(maxsize=256)
def reaction(bond_symbol, dummy_a, dummy_b):
    return ReactionFromSmarts(
        f"[*:1]{bond_symbol}[{dummy_a}*].[*:2]{bond_symbol}[{dummy_b}*]"
        f">>[*:1]{bond_symbol}[*:2]"
    )


def reconstruct(tokens):
    sequence, fragments, n_ports = [], [], []
    for token in tokens:
        if token == ".":
            sequence.append(".")
        else:
            frag = Chem.MolFromSmiles(token)
            if frag is None:
                return None
            sequence.append(len(fragments))
            fragments.append(frag)
            n_ports.append(sum(a.GetAtomicNum() == 0 for a in frag.GetAtoms()))

    if len(fragments) == 1 and len(tokens) == 1:
        return Chem.MolToSmiles(
            fragments[0], canonical=True, isomericSmiles=True
        )

    edges = decode_ordered_dfs(sequence, n_ports)
    if edges is None:
        return None

    max_isotope = max(
        (a.GetIsotope() for frag in fragments for a in frag.GetAtoms()),
        default=0
    )
    next_dummy = max(10000, max_isotope + 1000)
    ports, parts = {}, []

    for i, frag in enumerate(fragments):
        active = set()
        for atom in frag.GetAtoms():
            if atom.GetAtomicNum() == 0:
                old_port = atom.GetIsotope()
                bond_name = atom.GetBonds()[0].GetBondType().name
                next_dummy += 1
                atom.SetIsotope(next_dummy)
                ports[(i, old_port)] = (next_dummy, bond_name)
                active.add(next_dummy)
        parts.append((frag, active))

    for i, port_i, j, port_j in edges:
        left = ports.get((i, port_i + 1))
        right = ports.get((j, port_j + 1))
        if left is None or right is None or left[1] != right[1]:
            return None
        dummy_a, bond_type = left
        dummy_b = right[0]
        bond_symbol = BOND_CHAR.get(bond_type)
        if bond_symbol is None:
            return None

        part_a = next((k for k, (_, ids) in enumerate(parts) if dummy_a in ids), None)
        part_b = next((k for k, (_, ids) in enumerate(parts) if dummy_b in ids), None)
        if part_a is None or part_b is None or part_a == part_b:
            return None

        mol_a, ids_a = parts[part_a]
        mol_b, ids_b = parts[part_b]
        for k in sorted((part_a, part_b), reverse=True):
            parts.pop(k)

        products = reaction(bond_symbol, dummy_a, dummy_b).RunReactants((mol_a, mol_b))
        if not products:
            return None
        parts.append((products[0][0], (ids_a | ids_b) - {dummy_a, dummy_b}))

    if len(parts) != 1:
        return None
    rebuilt = Chem.MolFromSmiles(
        Chem.MolToSmiles(parts[0][0], canonical=True, isomericSmiles=True)
    )
    if rebuilt is None:
        return None
    return Chem.MolToSmiles(rebuilt, canonical=True, isomericSmiles=True)

