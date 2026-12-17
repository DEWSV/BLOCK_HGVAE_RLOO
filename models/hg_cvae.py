"""Original HG-CVAE V3 latent geometry and architecture, extracted verbatim."""
import math
import torch
from torch import nn
from .vae import FragmentVAE

SIGMA_A = 0.25


K_A = math.sqrt(1.0 - SIGMA_A**2)


KL_CAP = 12.0


def gaussian_kl(mu, logvar):
    return 0.5*(mu.square()+torch.expm1(logvar)-logvar).sum(-1)


def project_posterior(mu, logvar):
    # Work in FP32 even under AMP. Convex interpolation in (mu, variance).
    mu, logvar = mu.float(), logvar.float()
    d0 = gaussian_kl(mu,logvar)
    t = (KL_CAP / d0.clamp_min(1e-12)).clamp(max=1.0)
    mu_new = t[:,None]*mu
    logvar_new = torch.log1p(t[:,None]*torch.expm1(logvar))
    return mu_new, logvar_new, d0, gaussian_kl(mu_new,logvar_new), t


def expand_linear(layer, nonzero=True):
    new = nn.Linear(layer.in_features+1, layer.out_features, bias=layer.bias is not None)
    with torch.no_grad():
        new.weight[:,:-1].copy_(layer.weight)
        if layer.bias is not None:
            new.bias.copy_(layer.bias)
        # Keep every original column. New column comparable to a typical latent column.
        # Auxiliary heads use all original columns as the scale reference.
        reference = layer.weight[:, -64:] if layer.in_features >= 64 else layer.weight
        scale = reference.norm(dim=0).mean()
        col = torch.randn(layer.out_features, dtype=layer.weight.dtype)
        new.weight[:,-1].copy_(col / col.norm().clamp_min(1e-12) * scale if nonzero else torch.zeros_like(col))
    return new


def build_hg_class(base_class):
    class HGCVAE(base_class):
        def __init__(self, enc, dec, architecture, original_state):
            super().__init__(enc,dec,**architecture)
            self.load_state_dict(original_state,strict=True)
            self.base_architecture = dict(architecture)
            self.structural_dim = self.latent_dim  # inherited posterior remains 64D
            self.total_latent_dim = self.structural_dim+1
            self.latent_dim = self.total_latent_dim
            self.input_proj = expand_linear(self.input_proj)
            self.bag_head = expand_linear(self.bag_head)
            self.length_head = expand_linear(self.length_head)
            self.requires_grad_(True)
        def encode_structural(self, seq, lengths):
            mu,logvar = super().encode(seq,lengths)
            return project_posterior(mu,logvar)
        def encode(self, seq, lengths):
            # Public encoder API exposes only the constrained structural posterior.
            mu,lv,_,_,_=self.encode_structural(seq,lengths)
            return mu,lv
        def activity(self,c,noise):
            # No parameters, no learned prior, no clipping of requested labels.
            return K_A*c.float()+SIGMA_A*noise.float()
        def prior(self,c,eps_u,eps_a):
            return torch.cat((eps_u.float(),self.activity(c,eps_a).unsqueeze(-1)),-1)
        def prior_parameters(self,c):
            # Joint latent order [U_1,...,U_64,A]; analytic log variance.
            c=c.float().reshape(-1)
            zeros=c.new_zeros((len(c),self.structural_dim))
            return torch.cat((zeros,(K_A*c)[:,None]),-1),torch.cat((zeros,torch.full_like(c[:,None],2*math.log(SIGMA_A))),-1)
        def forward(self,full_ids,lengths,c,rng=None):
            # c is the standardized label, not an unnormalized pIC50.
            mu,lv,raw_kl,kl,t=self.encode_structural(full_ids,lengths)
            uq=mu+torch.exp(0.5*lv)*randn(mu.shape,full_ids.device,rng)
            aq=self.activity(c.reshape(-1),randn((len(full_ids),),full_ids.device,rng))
            z=torch.cat((uq,aq[:,None]),-1)
            return {'logits':self.decode(full_ids[:,:-1],z),'z':z,'mu_u':mu,'logvar_u':lv,
                    'raw_kl':raw_kl,'kl':kl,'projection_t':t}
        # Inherited decode reads [token embedding; U; A] via the expanded input projection.
        # No direct scalar injection, no FiLM, no property head.
    return HGCVAE


def randn(shape,device,rng=None):
    return torch.randn(shape,device=device,dtype=torch.float32,generator=rng)


HGCVAE = build_hg_class(FragmentVAE)
