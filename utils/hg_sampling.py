"""Original HG-CVAE V3 conditional sampling (paired CPU uniforms)."""
import numpy as np
import torch
from rdkit import Chem
from config import SOS, EOS
GEN_TOP_K = 30
GEN_TEMPERATURE = 0.95

@torch.no_grad()
def generate_batch(model,grammar,chem,vocab,target,y_mean,y_std,n,device,seed):
    # One explicit CPU RNG supplies common latent noise and per-step uniforms.
    # Reusing seed and batch index across targets gives a paired counterfactual.
    rng=torch.Generator().manual_seed(seed)
    eps_u=torch.randn((n,model.structural_dim),generator=rng).to(device)
    eps_a=torch.randn(n,generator=rng).to(device)
    c=torch.full((n,),(target-y_mean)/y_std,device=device,dtype=torch.float32)
    z=model.prior(c,eps_u,eps_a)
    uniforms=torch.rand((model.max_positions-1,n),generator=rng).to(device)
    states=[grammar.new_state() for _ in range(n)]
    done=np.zeros(n,dtype=bool); failed=np.zeros(n,dtype=bool)
    prefix=torch.full((n,1),SOS,device=device,dtype=torch.long)
    for t in range(model.max_positions-1):
        masks=[]
        for i,state in enumerate(states):
            if done[i]:
                mask=torch.zeros(len(vocab),dtype=torch.bool); mask[EOS]=True
            else:
                mask=state.allowed().clone()
                if not bool(mask.any()):
                    failed[i]=True; done[i]=True; mask[EOS]=True
            masks.append(mask)
        mask=torch.stack(masks).to(device)
        logits=model.decode(prefix,z)[:,-1].float().masked_fill(~mask,float('-inf'))
        vals,ids=torch.topk(logits/GEN_TEMPERATURE,min(GEN_TOP_K,len(vocab)),dim=-1)
        probs=torch.softmax(vals,-1)
        cdf=probs.cumsum(-1)
        # Eliminate any rounding residue beyond the last positive-probability token.
        last_positive=(probs>0).sum(-1)-1
        idx=torch.minimum((cdf<=uniforms[t,:,None]).sum(-1),last_positive)
        picked=ids.gather(1,idx[:,None]).squeeze(1)
        for i,token in enumerate(picked.tolist()):
            if not done[i]:
                states[i].advance(token)
                done[i]=states[i].ended
        prefix=torch.cat([prefix,picked[:,None]],1)
        if done.all(): break
    result=[]
    for i,state in enumerate(states):
        if failed[i] or not state.ended or not state.tokens:
            result.append((None,'dead_end' if failed[i] else 'length_limit', list(state.tokens))); continue
        try:
            s=chem.reconstruct_from_tokens([vocab[j] for j in state.tokens])
            mol=Chem.MolFromSmiles(s) if s else None
            if mol is not None and len(Chem.GetMolFrags(mol))==1 and all(a.GetAtomicNum()!=0 for a in mol.GetAtoms()):
                result.append((Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True),'valid', list(state.tokens)))
            else: result.append((None,'reconstruction_failed', list(state.tokens)))
        except (ValueError,RuntimeError,IndexError,KeyError,RecursionError):
            result.append((None,'reconstruction_failed', list(state.tokens)))
    return result

