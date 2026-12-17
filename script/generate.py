"""Unconditional VAE / HG-CVAE / RLOO generation using existing weights only."""
# Supports both `python main.py` and `python script/generate.py`.
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
import config as c
from models.loaders import GeneratorAssets
from models.rloo import generate_policy
from utils import grammar
from utils.hg_sampling import generate_batch
from utils.vae_sampling import prior_sample
from utils.common import configure_runtime, seed_all


def generate_rows(name, assets, device, requests, n_per_request, vae_n, seed):
    seed_all(seed)
    model = assets.load(name)
    codec = assets.codec
    if name == 'rloo':
        # Original evaluation seeded after model reconstruction.
        seed_all(seed)
    rows = []
    if name == 'vae':
        print(f'VAE epoch={assets.vae_epoch}, latent={model.latent_dim}')
        for sample in prior_sample(model, codec.grammar, codec.vocab, vae_n, device, batch_size=c.VAE_BATCH):
            rows.append(dict(generator=name, request=None, smiles=sample['smiles'] or None,
                             status='valid' if sample['smiles'] else ('reconstruction_failed' if sample['complete'] else 'length_limit'),
                             token_ids=sample['token_ids'], num_tokens=sample['num_tokens']))
    elif name == 'hg_cvae':
        print(f'HG-CVAE epoch={assets.hg_epoch}, latent={model.latent_dim}, y_mean={assets.y_mean}, y_std={assets.y_std}')
        for target in requests:
            for start in tqdm(range(0, n_per_request, c.HG_BATCH), desc=f'HG-CVAE {target:g}', unit='batch'):
                batch = generate_batch(model, codec.grammar, grammar, codec.vocab, float(target), assets.y_mean, assets.y_std,
                                       min(c.HG_BATCH, n_per_request-start), device, seed+start)
                rows.extend(dict(generator=name, request=target, smiles=s, status=status,
                                 token_ids=' '.join(map(str, ids)), num_tokens=len(ids)) for s,status,ids in batch)
    elif name == 'rloo':
        print(f'RLOO best_mean step={assets.rloo_step}, latent={model.latent_dim}, y_mean={assets.y_mean}, y_std={assets.y_std}')
        req = np.repeat(np.asarray(requests, dtype=np.float64), n_per_request)
        samples = generate_policy(model, codec, req, assets.y_mean, assets.y_std, device)
        for sample in samples:
            core = sample['tokens']
            if core and core[-1] == c.EOS:
                core = core[:-1]
            rows.append(dict(generator=name, request=sample['input'], smiles=sample['smiles'], status=sample['status'],
                             token_ids=' '.join(map(str, core)), num_tokens=len(core),
                             behavior_logp=sample['behavior_logp']))
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return rows


def main():
    device = configure_runtime(c.DEVICE, c.CPU_THREADS)
    assets = GeneratorAssets(device)
    names = ('vae', 'hg_cvae', 'rloo') if c.GENERATOR == 'all' else (c.GENERATOR,)
    rows = []
    for name in names:
        rows.extend(generate_rows(name, assets, device, c.REQUESTS, c.N_PER_REQUEST, c.VAE_N, c.SEED))
    frame = pd.DataFrame(rows)
    frame.insert(0, 'attempt_id', range(len(frame)))
    if c.SCORE_GENERATED:
        from models.oracle import RavenOracle, SCORE_COLUMNS
        oracle = RavenOracle(device)
        scores = oracle.score(frame['smiles'].tolist())
        for i, name in enumerate(SCORE_COLUMNS):
            frame[name] = [s[i] if s is not None else None for s in scores]
    c.GEN_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(c.GEN_CSV, index=False, encoding='utf-8-sig')
    print(f'Saved {len(frame)} attempts to {c.GEN_CSV}')


if __name__ == '__main__':
    main()
