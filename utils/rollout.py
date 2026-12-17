"""Original RLOO grammar-constrained sampling; inference only."""
from __future__ import annotations
import numpy as np
import torch
from rdkit import Chem
from torch.nn import functional as F
from tqdm.auto import tqdm
import config as c

def _mask_and_code(grammar, chemistry, bank, state):
    mask = state.allowed()
    if not bool(mask.any()):
        return None, None
    code = int(chemistry.grammar_action_code(state))
    # This one check is essential: a code mismatch silently invalidates policy gradients.
    if not torch.equal(bank[code], mask):
        raise RuntimeError("Grammar action-code bank differs from the actual allowed-token mask; rollout/logprob would mismatch.")
    return mask, code


@torch.no_grad()
def rollout_batch(model, grammar, chemistry, vocab, requests, z, device, bank, group_ids=None, temperature=1.0, top_k=None):
    model.eval()
    n = len(requests)
    bank_cpu = bank.cpu()
    states = [grammar.new_state() for _ in range(n)]
    is_done = np.zeros(n, dtype=np.bool_)
    statuses = ["pending"] * n
    tokens = [[] for _ in range(n)]
    codes = [[] for _ in range(n)]
    logps = np.zeros(n, dtype=np.float64)
    prefix = torch.full((n, 1), c.SOS, device=device, dtype=torch.long)

    for t in range(model.max_positions - 1):
        masks = []
        current_codes = []
        for i, state in enumerate(states):
            if is_done[i]:
                mask = torch.zeros(len(vocab), dtype=torch.bool)
                mask[c.EOS] = True
                masks.append(mask)
                current_codes.append(1)
                continue
            mask, code = _mask_and_code(grammar, chemistry, bank_cpu, state)
            if mask is None:
                is_done[i] = True
                statuses[i] = "grammar_dead_end"
                mask = torch.zeros(len(vocab), dtype=torch.bool)
                mask[c.EOS] = True
                code = 1
            masks.append(mask)
            current_codes.append(code)

        if bool(is_done.all()):
            break

        allowed = torch.stack(masks).to(device)
        # No top-k or top-p. Temperature is applied to logits BEFORE masked softmax.
        raw = model.decode(prefix, z)[:, -1, :].float()
        masked = (raw / temperature).masked_fill(~allowed, float("-inf"))
        if top_k is None:
            logdist = F.log_softmax(masked, dim=-1)
            chosen = torch.multinomial(logdist.exp(), 1).squeeze(1)
            lp = logdist.gather(1, chosen[:, None]).squeeze(1)
        else:
            values, indices = torch.topk(masked, min(top_k, len(vocab)), dim=-1)
            logdist = F.log_softmax(values, dim=-1)
            choice = torch.multinomial(logdist.exp(), 1)
            chosen = indices.gather(1, choice).squeeze(1)
            lp = logdist.gather(1, choice).squeeze(1)
        chosen_cpu = chosen.cpu().tolist()
        lp_cpu = lp.double().cpu().tolist()
        for i, token in enumerate(chosen_cpu):
            if is_done[i]:
                continue
            tokens[i].append(token)
            codes[i].append(current_codes[i])
            logps[i] += lp_cpu[i]
            states[i].advance(token)
            if states[i].ended:
                is_done[i] = True
                statuses[i] = "terminated"
        prefix = torch.cat((prefix, chosen[:, None]), dim=1)

    molecules = []
    for i, state in enumerate(states):
        status = statuses[i]
        smiles = None
        if status == "pending":
            status = "length_limit"
        if status == "terminated" and state.tokens:
            try:
                smiles_raw = chemistry.reconstruct_from_tokens([vocab[j] for j in state.tokens])
                mol = Chem.MolFromSmiles(smiles_raw) if smiles_raw else None
                if mol is not None and len(Chem.GetMolFrags(mol)) == 1 and all(a.GetAtomicNum() != 0 for a in mol.GetAtoms()):
                    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                    status = "valid"
                else:
                    status = "reconstruction_failed"
            except (ValueError, RuntimeError, IndexError, KeyError, RecursionError):
                status = "reconstruction_failed"
        if status == "terminated" and not state.tokens:
            status = "empty"
        molecules.append({
            "tokens": tokens[i], "codes": codes[i],
            "z": z[i].detach().cpu(), "input": float(requests[i]),
            "group": int(group_ids[i]) if group_ids is not None else -1,
            "smiles": smiles, "status": status,
            "behavior_logp": float(logps[i]),
            "n_actions": len(tokens[i]),
        })
    return molecules


def rollout_many(model, grammar, chemistry, vocab, requests, z, device, bank,
                 group_ids=None, batch_size=None, progress_label="Rollout", temperature=1.0, top_k=None):
    batch_size = batch_size or c.ROLLOUT_BATCH
    results = []
    for first in tqdm(range(0, len(requests), batch_size), desc=progress_label,
                      unit="batch", leave=False, dynamic_ncols=True):
        end = min(first + batch_size, len(requests))
        subset = None if group_ids is None else group_ids[first:end]
        results.extend(rollout_batch(model, grammar, chemistry, vocab,
                                     requests[first:end], z[first:end], device,
                                     bank, subset, temperature=temperature, top_k=top_k))
    return results


def make_grammar_bank(chemistry, grammar, device):
    return chemistry.grammar_mask_bank(grammar).to(device)

