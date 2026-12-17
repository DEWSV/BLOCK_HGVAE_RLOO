# -*- coding: utf-8 -*-
"""Original DeepBlock abbreviated port-ordered DFS grammar and reconstruction.

Grammar logic preserved from DeepBlock GapGRU_V1_Core.py and
GapFragmentCVAE_V1_Core.py. Reconstruction preserved from the serializer.
No source-CSV preprocessing or new fragment vocabulary is performed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.AllChem import ReactionFromSmarts

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

BOND_NAMES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
BOND_CHAR = {"SINGLE": "-", "DOUBLE": "=", "TRIPLE": "#", "AROMATIC": ":"}
GRAMMAR_FALLBACK = 11


@dataclass
class TreeFrame:
    ports: tuple
    parent_bond: str | None
    pos: int = 0
    parent_done: bool = False


class FragmentGrammar:
    """Legal next-token masks for DeepBlock's abbreviated DFS format."""
    def __init__(self, vocab_tokens, eos_id=1, placeholder_id=4):
        self.vocab_size = len(vocab_tokens)
        self.eos = eos_id
        self.dot = placeholder_id
        self.port_types = []
        for i, token in enumerate(vocab_tokens):
            if i < 5:
                self.port_types.append(())
                continue
            mol = Chem.MolFromSmiles(token)
            if mol is None:
                self.port_types.append(())
                continue
            ports = [(a.GetIsotope(), a.GetBonds()[0].GetBondType().name)
                     for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
            ports.sort(key=lambda item: item[0])
            self.port_types.append(tuple(b for _, b in ports))
        self.all_roots = torch.zeros(self.vocab_size, dtype=torch.bool)
        self.all_roots[5:] = True
        self.child_masks = {
            bond: torch.tensor([i >= 5 and bond in ports
                                for i, ports in enumerate(self.port_types)], dtype=torch.bool)
            for bond in BOND_NAMES
        }

    def new_state(self):
        return TreeState(self)


class TreeState:
    def __init__(self, grammar):
        self.g = grammar
        self.stack = []
        self.started = False
        self.ended = False
        self.tokens = []

    def _finish_implicit_parent(self):
        while self.stack:
            frame = self.stack[-1]
            if (frame.parent_bond is not None and not frame.parent_done
                    and frame.pos == len(frame.ports) - 1):
                if frame.ports[frame.pos] == frame.parent_bond:
                    frame.parent_done = True
                    frame.pos += 1
            if frame.pos == len(frame.ports):
                self.stack.pop()
            else:
                break

    def allowed(self):
        self._finish_implicit_parent()
        if not self.started:
            return self.g.all_roots
        if not self.stack or self.ended:
            mask = torch.zeros(self.g.vocab_size, dtype=torch.bool)
            mask[self.g.eos] = True
            return mask
        frame = self.stack[-1]
        current = frame.ports[frame.pos]
        mask = self.g.child_masks[current].clone()
        if frame.parent_bond is not None and not frame.parent_done:
            if frame.parent_bond not in frame.ports[frame.pos + 1:]:
                mask[:] = False
            if current == frame.parent_bond and frame.pos < len(frame.ports) - 1:
                mask[self.g.dot] = True
        return mask

    def advance(self, token_id):
        token_id = int(token_id)
        if token_id == self.g.eos:
            self.ended = True
            return
        self.tokens.append(token_id)
        if not self.started:
            self.started = True
            self.stack.append(TreeFrame(self.g.port_types[token_id], None))
            self._finish_implicit_parent()
        elif token_id == self.g.dot:
            frame = self.stack[-1]
            frame.parent_done = True
            frame.pos += 1
            self._finish_implicit_parent()
        else:
            frame = self.stack[-1]
            bond = frame.ports[frame.pos]
            frame.pos += 1
            self.stack.append(TreeFrame(self.g.port_types[token_id], bond))
            self._finish_implicit_parent()


def grammar_action_code(state):
    """A byte code for one of 12 grammar-mask rows, before next action."""
    state._finish_implicit_parent()
    if not state.started:
        return 0
    if not state.stack or state.ended:
        return 1
    f = state.stack[-1]
    current = f.ports[f.pos]
    pending = f.parent_bond is not None and not f.parent_done
    future_parent_missing = pending and f.parent_bond not in f.ports[f.pos + 1:]
    can_dot = pending and current == f.parent_bond and f.pos < len(f.ports) - 1
    if future_parent_missing:
        return 10 if can_dot else GRAMMAR_FALLBACK
    bond_index = BOND_NAMES.index(current)
    return 6 + bond_index if can_dot else 2 + bond_index


def grammar_mask_bank(grammar):
    bank = torch.zeros((12, grammar.vocab_size), dtype=torch.bool)
    bank[0] = grammar.all_roots
    bank[1, grammar.eos] = True
    for i, bond in enumerate(BOND_NAMES):
        bank[2 + i] = grammar.child_masks[bond]
        bank[6 + i] = grammar.child_masks[bond]
        bank[6 + i, grammar.dot] = True
    bank[10, grammar.dot] = True
    bank[11, :] = True   # last-resort only for malformed training prefix
    return bank


def _decode_ordered_dfs(seq, nports):
    edges = []

    def walk(pos, parent=None, parent_port=None):
        node = seq[pos]
        if node == ".":
            return pos, node
        children = []
        while pos < len(seq):
            if len(children) == nports[node] - 1 and parent is not None:
                if "." not in children:
                    children.append(".")
            if len(children) == nports[node]:
                break
            pos, child = walk(pos + 1, node, len(children))
            children.append(child)
        if parent is not None:
            if children.count(".") != 1:
                return pos, "invalid_parent_port"
            edges.append((parent, parent_port, node, children.index(".")))
        return pos, node

    if not seq or seq[0] == ".":
        return None
    pos, _ = walk(0)
    return edges if pos == len(seq) - 1 else None


@lru_cache(maxsize=256)
def _reaction(bond_symbol, dummy_a, dummy_b):
    return ReactionFromSmarts(
        f"[*:1]{bond_symbol}[{dummy_a}*].[*:2]{bond_symbol}[{dummy_b}*]"
        f">> [*:1]{bond_symbol}[*:2]".replace(">> ", ">>")
    )


def reconstruct_from_tokens(tokens):
    """Return canonical isomeric SMILES after exact DeepBlock port rejoining."""
    sequence, fragments, nports = [], [], []
    for tok in tokens:
        if tok == ".":
            sequence.append(".")
        else:
            frag = Chem.MolFromSmiles(tok)
            if frag is None:
                return None
            sequence.append(len(fragments))
            fragments.append(frag)
            nports.append(sum(a.GetAtomicNum() == 0 for a in frag.GetAtoms()))
    if len(fragments) == 1 and len(tokens) == 1:
        return Chem.MolToSmiles(fragments[0])
    edges = _decode_ordered_dfs(sequence, nports)
    if edges is None:
        return None
    ports = {}
    parts = []
    next_dummy = 0
    for idx, frag in enumerate(fragments):
        available = set()
        for atom in frag.GetAtoms():
            if atom.GetAtomicNum() == 0:
                previous = atom.GetIsotope()
                kind = atom.GetBonds()[0].GetBondType().name
                next_dummy += 1
                atom.SetIsotope(next_dummy)
                ports[(idx, previous)] = (next_dummy, kind)
                available.add(next_dummy)
        parts.append((frag, available))
    for i, pi, j, pj in edges:
        left = ports.get((i, pi + 1))
        right = ports.get((j, pj + 1))
        if left is None or right is None or left[1] != right[1]:
            return None
        da, bond = left
        db, _ = right
        symbol = BOND_CHAR.get(bond)
        if symbol is None:
            return None
        ia = next((k for k, (_, ids) in enumerate(parts) if da in ids), None)
        ib = next((k for k, (_, ids) in enumerate(parts) if db in ids), None)
        if ia is None or ib is None or ia == ib:
            return None
        mol_a, ids_a = parts[ia]
        mol_b, ids_b = parts[ib]
        for k in sorted((ia, ib), reverse=True):
            parts.pop(k)
        products = _reaction(symbol, da, db).RunReactants((mol_a, mol_b))
        if not products:
            return None
        parts.append((products[0][0], (ids_a | ids_b) - {da, db}))
    if len(parts) != 1:
        return None
    final_mol = Chem.MolFromSmiles(Chem.MolToSmiles(parts[0][0]))
    return Chem.MolToSmiles(final_mol) if final_mol is not None else None
