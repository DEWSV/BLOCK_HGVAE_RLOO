"""RLOO inference: the learned policy uses the same HG-CVAE architecture."""
import numpy as np
import torch
import config as c
from utils import grammar
from utils.rollout import rollout_many, make_grammar_bank


def sample_latents(model, requests, y_mean, y_std, device):
    # Original RLOO CPU random-number protocol and analytic HG prior.
    requests = np.asarray(requests, dtype=np.float64)
    eps_u = torch.randn((len(requests), model.structural_dim), dtype=torch.float32).to(device)
    eps_a = torch.randn(len(requests), dtype=torch.float32).to(device)
    normalized = torch.as_tensor((requests - y_mean) / y_std, dtype=torch.float32, device=device)
    return model.prior(normalized, eps_u, eps_a).detach()


@torch.no_grad()
def generate_policy(model, codec, requests, y_mean, y_std, device):
    z = sample_latents(model, requests, y_mean, y_std, device)
    bank = make_grammar_bank(grammar, codec.grammar, device)
    return rollout_many(model, codec.grammar, grammar, codec.vocab, requests, z,
                        device, bank, batch_size=c.ROLLOUT_BATCH,
                        temperature=c.TEMPERATURE, top_k=None, progress_label='RLOO generation')
