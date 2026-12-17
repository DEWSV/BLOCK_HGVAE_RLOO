"""Frozen RAVEN scorer: original RLOO scoring math, new project paths."""
import json
from collections import Counter
import numpy as np
import torch
from joblib import load
from rdkit import Chem
from tqdm.auto import tqdm
import config as c
from . import raven as p2
from utils import graph_features as p1
from utils.common import torch_load

SCORE_COLUMNS = ('raven_score', 'raven_r', 'raven_j', 'raven_et', 'family_sd', 'expert_sd')


class RavenOracle:
    def __init__(self, device):
        self.device = device
        self.weights = np.asarray(json.loads((c.RAVEN_EXPERTS / 'fusion.json').read_text(encoding='utf-8-sig'))['weights'], dtype=np.float64)
        self.stats = torch_load(c.RAVEN_EXPERTS / 'normalization.pt')
        self.heads = []
        for i in range(p2.NUM_HEADS):
            h = p2.FrozenMolecularMPNN()
            h.load_state_dict(torch_load(c.RAVEN_HEADS / f'head_{i:02d}.pt')['model'], strict=True)
            self.heads.append(h.eval().requires_grad_(False))
        self.readouts = []
        for family in ('R', 'J'):
            for seed in p2.EXPERT_SEEDS:
                h = p2.RReadout() if family == 'R' else p2.JReadout()
                h.load_state_dict(torch_load(c.RAVEN_EXPERTS / f'{family}_{seed}.pt')['model'], strict=True)
                self.readouts.append(h.eval().requires_grad_(False))
        self.trees = [load(c.RAVEN_EXPERTS / 'extratrees' / f'ET_{seed}.joblib') for seed in p2.EXPERT_SEEDS]
        self.cache = {}  # process-local exact canonical SMILES; no old SQLite needed

    @torch.inference_mode()
    def _score_new(self, smiles):
        records = []
        for first in range(0, len(smiles), c.RAVEN_SCORE_CHUNK):
            subset = smiles[first:first + c.RAVEN_SCORE_CHUNK]
            graphs, physical = [], []
            descriptor_stats = Counter()
            for s in tqdm(subset, desc='RAVEN DGL features', unit='mol', leave=False):
                mol = Chem.MolFromSmiles(s)
                graphs.append(p1.mol_to_dgl(mol))
                physical.append(p1.mol_to_vector(mol, descriptor_stats))
            physical = torch.from_numpy(np.asarray(physical, dtype=np.float32))
            embeddings = []
            for i, head in enumerate(self.heads):
                head.to(self.device)
                embeddings.append(p2.encode_one_split(head, graphs, list(range(len(subset))), c.RAVEN_BATCH, self.device, f'RAVEN head {i+1}/12'))
                head.cpu()
            # Preserve original float16 reservoir export before FP32 normalization.
            reservoir = torch.cat(embeddings, dim=1).contiguous()
            preds = []
            for net in self.readouts:
                net.to(self.device)
                preds.append(p2.predict_neural(net, reservoir, physical, self.stats, self.device))
                net.cpu()
            x = physical.numpy().astype(np.float32)
            for tree in self.trees:
                preds.append(tree.predict(x).astype(np.float64))
            preds = np.asarray(preds, dtype=np.float64)
            fam = p2.family_predictions(preds)
            fused = self.weights @ fam
            for i, s in enumerate(subset):
                records.append((s, float(fused[i]), float(fam[0,i]), float(fam[1,i]), float(fam[2,i]), float(fam[:,i].std()), float(preds[:,i].std())))
        return records

    def score(self, smiles):
        """Returns aligned tuples or None; invalid structures have no numeric prediction."""
        keys = []
        for s in smiles:
            mol = Chem.MolFromSmiles(str(s)) if s else None
            if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
                keys.append(None)
            else:
                keys.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        missing = [s for s in dict.fromkeys(keys) if s is not None and s not in self.cache]
        for record in self._score_new(missing):
            self.cache[record[0]] = record[1:]
        return [self.cache.get(s) for s in keys]
