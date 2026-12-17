# -*- coding: utf-8 -*-
"""Unconditional DeepBlock fragment VAE: q(z|S), N(0,I), p(S|z)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CausalBlock(nn.Module):
    def __init__(self, dim=256, heads=4, ff_dim=512, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff_dim, dim))
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, causal_mask, pad_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal_mask,
                         key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop1(a)
        return x + self.drop2(self.ff(self.ln2(x)))


class FragmentVAE(nn.Module):
    def __init__(self, encoder_vectors, decoder_vectors, latent_dim=64,
                 enc_hidden=128, d_model=256, n_heads=4, n_layers=3,
                 ff_dim=512, dropout=0.1, max_positions=50,
                 max_length_class=50, pad_id=3):
        super().__init__()
        vocab_size, encoder_dim = encoder_vectors.shape
        _, decoder_dim = decoder_vectors.shape
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.latent_dim = latent_dim
        self.max_positions = max_positions
        self.max_length_class = max_length_class
        self.encoder_lookup = nn.Embedding.from_pretrained(
            encoder_vectors.float().clone(), freeze=True, padding_idx=pad_id)
        self.decoder_lookup = nn.Embedding.from_pretrained(
            decoder_vectors.float().clone(), freeze=True, padding_idx=pad_id)
        self.encoder = nn.GRU(encoder_dim, enc_hidden, num_layers=1,
                              bidirectional=True, batch_first=True)
        self.posterior = nn.Sequential(
            nn.Linear(2 * enc_hidden, 256), nn.SiLU(),
            nn.Linear(256, 2 * latent_dim))
        self.input_proj = nn.Linear(decoder_dim + latent_dim, d_model)
        self.pos_embed = nn.Embedding(max_positions, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, ff_dim, dropout)
                                     for _ in range(n_layers)])
        self.last_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.bag_head = nn.Linear(latent_dim, vocab_size)
        self.length_head = nn.Linear(latent_dim, max_length_class)

    def encode(self, full_ids, lengths):
        x = self.encoder_lookup(full_ids)
        x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.encoder(x)
        mu, logvar = self.posterior(torch.cat((h[-2], h[-1]), dim=1)).chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 5.0)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, input_ids, z):
        batch, seq_len = input_ids.shape
        x = torch.cat((self.decoder_lookup(input_ids),
                       z.unsqueeze(1).expand(batch, seq_len, -1)), dim=-1)
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.input_norm(self.input_proj(x) + self.pos_embed(positions)[None])
        x = x.transpose(0, 1)   # Old-version compatible MultiheadAttention
        causal_mask = torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool).triu(1)
        pad_mask = input_ids.eq(self.pad_id)
        for block in self.blocks:
            x = block(x, causal_mask, pad_mask)
        x = self.last_norm(x.transpose(0, 1))
        return self.head(x)

    def forward(self, full_ids, lengths, sample=True):
        mu, logvar = self.encode(full_ids, lengths)
        z = self.reparameterize(mu, logvar) if sample else mu
        logits = self.decode(full_ids[:, :-1], z)
        kl_dims = 0.5 * (mu.float().square() + logvar.float().exp() - 1 - logvar.float())
        return {"logits": logits, "z": z, "mu": mu, "logvar": logvar,
                "kl_dims": kl_dims}
