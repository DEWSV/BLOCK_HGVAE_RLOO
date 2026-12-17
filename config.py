"""All local paths and inference parameters; no CLI required."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
VOCAB_JSON = DATA / 'block' / 'x_vocab.json'
EMBED_PT = DATA / 'block' / 'fragment_embeddings.pt'
VAE_PT = DATA / 'weights' / 'VAE' / 'vae_best.pt'
HG_PT = DATA / 'weights' / 'HG-CVAE' / 'hg_cvae_best.pt'
RLOO_PT = DATA / 'weights' / 'RLOO' / 'best_mean.pt'
RAVEN_DIR = DATA / 'weights' / 'RAVEN'
RAVEN_HEADS = RAVEN_DIR / 'frozen_head'  # user's new singular directory
RAVEN_EXPERTS = RAVEN_DIR / 'experts'
EGFR_CSV = DATA / 'EGFR' / 'EGFR_SMILES_pIC50.csv'
EGFR_GRAPH = DATA / 'EGFR' / 'EGFR_graphs.bin'
EGFR_LABELS = DATA / 'EGFR' / 'EGFR_labels.pt'
EGFR_SEQ = DATA / 'EGFR' / 'EGFR_fragment_sequences.pt'
CHEMBL_SEQ = DATA / 'chembl' / 'chembl_fixed10701_sequences.pt'

DEVICE = 'auto'  # auto | cpu | cuda | cuda:0
SEED = 20261201
CPU_THREADS = 6
MODE = 'generate'  # generate | score | convert
GENERATOR = 'rloo'  # vae | hg_cvae | rloo | all
REQUESTS = (10.0, 12.0, 14.0)
N_PER_REQUEST = 128  # fixed number of attempts, not number of valid unique molecules
VAE_N = 384
VAE_BATCH = 24
HG_BATCH = 64
ROLLOUT_BATCH = 64
TEMPERATURE = 1.0   # original RLOO: full grammar-constrained distribution
SCORE_GENERATED = True
RAVEN_BATCH = 128
RAVEN_SCORE_CHUNK = 2048

INPUT_CSV = EGFR_CSV  # edit for score/convert; column name: smiles
SCORE_CSV = TABLES / 'raven_scores.csv'
GEN_CSV = TABLES / 'generated_molecules.csv'
CONVERT_MODE = 'mol_to_seq'  # mol_to_seq | seq_to_mol | seq_pack_to_mol | mol_to_graph | graph_to_mol
SEQUENCE_CSV = TABLES / 'sequences.csv'
SEQUENCE_INPUT_CSV = SEQUENCE_CSV
SEQUENCE_PACK = EGFR_SEQ  # for seq_pack_to_mol; may also point to CHEMBL_SEQ
GRAPH_OUTPUT = TABLES / 'molecules.bin'
GRAPH_INPUT = GRAPH_OUTPUT
# For old EGFR graphs set GRAPH_INPUT=EGFR_GRAPH, GRAPH_METADATA=EGFR_LABELS.
GRAPH_METADATA_OUTPUT = TABLES / 'molecules_metadata.pt'
GRAPH_METADATA = GRAPH_METADATA_OUTPUT
CONVERT_OUTPUT = TABLES / 'converted_molecules.csv'
SOS, EOS, UNK, PAD, DOT = 0, 1, 2, 3, 4
