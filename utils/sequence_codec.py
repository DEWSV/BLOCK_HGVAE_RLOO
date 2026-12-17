"""Fixed-vocabulary SMILES <-> abbreviated DFS token sequences."""
import json
from rdkit import Chem
import config as c
from . import serializer, grammar


class SequenceCodec:
    def __init__(self, vocab_path=None):
        vocab_path = c.VOCAB_JSON if vocab_path is None else vocab_path
        self.vocab = json.loads(vocab_path.read_text(encoding='utf-8-sig'))['itos_lst']
        self.stoi = {token: i for i, token in enumerate(self.vocab)}
        # An incorrect token order silently changes the molecular meaning.
        if len(self.vocab) != 10701 or len(self.stoi) != 10701 or self.vocab[:5] != ['<sos>', '<eos>', '<unk>', '<pad>', '.']:
            raise ValueError('Original 10701 vocabulary with fixed special-token IDs required.')
        self.grammar = grammar.FragmentGrammar(self.vocab)

    def mol_to_sequence(self, mol_or_smiles):
        mol = Chem.MolFromSmiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
        if mol is None or mol.GetNumAtoms() == 0:
            return None, 'invalid_smiles'
        if len(Chem.GetMolFrags(mol)) != 1:
            return None, 'multicomponent'
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        try:
            tokens, status, _ = serializer.tokenize(canonical)
            if tokens is None:
                return None, status
            if any(tok not in self.stoi for tok in tokens):
                return None, 'oov'
            ids = [self.stoi[tok] for tok in tokens]
            if any(i < 4 for i in ids):
                return None, 'reserved_token_collision'
            if serializer.reconstruct(tokens) != canonical or grammar.reconstruct_from_tokens(tokens) != canonical:
                return None, 'roundtrip_mismatch'
            return ids, 'ok'
        except (ValueError, RuntimeError, IndexError, KeyError, TypeError, RecursionError):
            return None, 'serialization_exception'

    def sequence_to_mol(self, ids):
        # Accept bare core tokens or a padded SOS/core/EOS sequence.
        core = list(map(int, ids))
        if core and core[0] == c.SOS:
            core = core[1:]
        if c.EOS in core:
            core = core[:core.index(c.EOS)]
        if not core or any(i < c.DOT or i >= len(self.vocab) for i in core):
            return None
        try:
            s = grammar.reconstruct_from_tokens([self.vocab[i] for i in core])
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
                return None
            return mol
        except (ValueError, RuntimeError, IndexError, KeyError, TypeError, RecursionError):
            return None

    def sequence_to_smiles(self, ids):
        mol = self.sequence_to_mol(ids)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None
