"""Strict checkpoint loading for the three generator variants."""
import json
import math
import torch
import config as c
from .vae import FragmentVAE
from .hg_cvae import HGCVAE, SIGMA_A, K_A
from utils.common import sha256_file, torch_load
from utils.sequence_codec import SequenceCodec


class GeneratorAssets:
    def __init__(self, device):
        self.device = device
        self.codec = SequenceCodec()
        self.vocab_digest = sha256_file(c.VOCAB_JSON)
        self.provenance = json.loads((c.ROOT / 'source_provenance.json').read_text(encoding='utf-8'))
        base = torch_load(c.VAE_PT)
        embeds = torch_load(c.EMBED_PT)
        if base['vocab_sha256'] != self.vocab_digest or embeds['vocab_sha256'] != self.vocab_digest:
            raise ValueError('VAE/embeddings/vocabulary hashes differ; token alignment would silently be wrong.')
        self.enc = torch.cat((embeds['pretrained_encoder_128'].float(), embeds['chemical_128'].float()), dim=-1)
        self.dec = torch.cat((embeds['pretrained_decoder_128'].float(), embeds['chemical_128'].float()), dim=-1)
        self.architecture = base['architecture']
        self.base_state = base['model']
        self.vae_epoch = base['epoch']
        self.y_mean = self.y_std = None
        self.hg_epoch = self.rloo_step = None
        self._hg_state = None

    def _read_hg(self):
        if self._hg_state is not None:
            return self._hg_state
        hg = torch_load(c.HG_PT)
        expected = dict(vocab=self.vocab_digest, base=sha256_file(c.VAE_PT), embedding=sha256_file(c.EMBED_PT),
                        model_source=sha256_file(c.ROOT / 'models' / 'vae.py'),
                        chemistry_source=sha256_file(c.ROOT / 'utils' / 'grammar.py'))
        mismatches = [k for k, v in expected.items() if hg['identity'][k] != v]
        if mismatches:
            raise ValueError(f'HG-CVAE asset identity differs: {mismatches}. Use the original training files; do not bypass this check.')
        if hg['latent_dim'] != 65 or hg['structural_dim'] != 64 or not math.isclose(float(hg['activity_sigma']), SIGMA_A, abs_tol=1e-8) or not math.isclose(float(hg['activity_k']), K_A, abs_tol=1e-8):
            raise ValueError('HG-CVAE latent geometry differs from the original V3 implementation.')
        self.y_mean, self.y_std = float(hg['target_mean']), float(hg['target_std'])
        self.hg_epoch = hg['epoch']
        self._hg_state = hg['model']
        return self._hg_state

    def load(self, name):
        if name == 'vae':
            net = FragmentVAE(self.enc, self.dec, **self.architecture)
            net.load_state_dict(self.base_state, strict=True)
        else:
            state = self._read_hg()
            net = HGCVAE(self.enc, self.dec, self.architecture, self.base_state)
            net.load_state_dict(state, strict=True)
            if name == 'rloo':
                checkpoint = torch_load(c.RLOO_PT)
                identity = checkpoint['identity']
                expected = dict(hg_best_sha256=sha256_file(c.HG_PT), vocab_sha256=self.vocab_digest,
                                hg_source_sha256=self.provenance['EGFR_HG_CVAE_V3.py'],
                                chemistry_sha256=sha256_file(c.ROOT / 'utils' / 'grammar.py'),
                                model_sha256=sha256_file(c.ROOT / 'models' / 'vae.py'))
                mismatches = [k for k,v in expected.items() if identity[k] != v]
                if mismatches:
                    raise ValueError(f'RLOO checkpoint identity differs: {mismatches}. Restore its original source assets.')
                # Historical RAVEN fingerprint depends on absolute paths and mtimes;
                # it is not relocation-stable. Preserve for reference, never compare to a new path.
                self.original_raven_fingerprint = identity['raven_fingerprint']
                net.load_state_dict(checkpoint['policy'], strict=True)
                self.rloo_step = checkpoint['step']
        return net.to(self.device).eval().requires_grad_(False)
