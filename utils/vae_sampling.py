"""Original unconditional VAE free prior sampling."""
import torch
from torch.nn import functional as F
from rdkit import Chem
from tqdm.auto import tqdm
from .grammar import reconstruct_from_tokens

class cfg:
    GENERATE_BATCH = 24
    GENERATE_MAX_STEPS = 49
    GENERATE_TEMPERATURE = 0.95
    GENERATE_TOP_K = 30

@torch.no_grad()
def prior_sample(model, grammar, itos, n, device, batch_size=None):
    """True free generation from z ~ N(0,I), without an encoder or a real molecule."""
    model.eval()
    bs = batch_size or cfg.GENERATE_BATCH
    outputs = []
    for start in tqdm(range(0, n, bs), desc="Sample prior", unit="batch", leave=False):
        size = min(bs, n - start)
        z = torch.randn(size, model.latent_dim, device=device)
        states = [grammar.new_state() for _ in range(size)]
        prefix = torch.zeros(size, 1, dtype=torch.long, device=device)
        failed = [False] * size
        for _ in range(cfg.GENERATE_MAX_STEPS):
            logits = model.decode(prefix, z)[:, -1].float()
            allow = []
            for i, state in enumerate(states):
                mask = state.allowed().clone()
                if not mask.any():
                    mask[grammar.eos] = True
                    failed[i] = True
                allow.append(mask)
            mask = torch.stack(allow).to(device)
            logits = logits.masked_fill(~mask, -1e9)
            k = min(cfg.GENERATE_TOP_K, model.vocab_size)
            scores, choices = torch.topk(logits / cfg.GENERATE_TEMPERATURE, k=k, dim=-1)
            picked = choices.gather(1, torch.multinomial(F.softmax(scores, dim=-1), 1)).squeeze(1)
            for i, (st, token) in enumerate(zip(states, picked.tolist())):
                if not st.ended:
                    try:
                        st.advance(token)
                    except (IndexError, ValueError, KeyError):
                        failed[i] = True
            prefix = torch.cat((prefix, picked[:, None]), dim=1)
            if all(st.ended for st in states):
                break
        for state, fail in zip(states, failed):
            token_ids = tuple(state.tokens)
            smi = ""
            if state.ended and not fail and token_ids:
                try:
                    raw = reconstruct_from_tokens([itos[t] for t in token_ids])
                    molecule = Chem.MolFromSmiles(raw) if raw else None
                    if (molecule is not None
                            and len(Chem.GetMolFrags(molecule)) == 1
                            and not any(a.GetAtomicNum() == 0 for a in molecule.GetAtoms())):
                        smi = Chem.MolToSmiles(molecule, isomericSmiles=True)
                except (ValueError, TypeError, RuntimeError, KeyError, IndexError, RecursionError):
                    pass
            outputs.append(dict(smiles=smi, complete=int(state.ended),
                                token_ids=" ".join(map(str, token_ids)),
                                num_tokens=len(token_ids)))
    return outputs

