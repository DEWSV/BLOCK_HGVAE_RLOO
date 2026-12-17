"""Four batch conversion directions. All new outputs go under tables/."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from rdkit import Chem
from tqdm.auto import tqdm
import config as c
from utils.common import torch_load, sha256_file
from utils.sequence_codec import SequenceCodec


def mol_to_seq():
    codec = SequenceCodec()
    frame = pd.read_csv(c.INPUT_CSV)
    col = next(col for col in frame.columns if col.strip().lower() == 'smiles')
    values = [codec.mol_to_sequence(s) for s in tqdm(frame[col].fillna('').astype(str), desc='SMILES to sequence')]
    frame['token_ids'] = [' '.join(map(str, ids)) if ids is not None else '' for ids,_ in values]
    frame['sequence_status'] = [status for _, status in values]
    frame.to_csv(c.SEQUENCE_CSV, index=False, encoding='utf-8-sig')
    print(c.SEQUENCE_CSV)


def seq_to_mol():
    codec = SequenceCodec()
    frame = pd.read_csv(c.SEQUENCE_INPUT_CSV, dtype={'token_ids': str})
    def decode(value):
        try:
            return codec.sequence_to_smiles(str(value).split())
        except (ValueError, TypeError):
            return None
    frame['restored_smiles'] = [decode(s) for s in tqdm(frame['token_ids'].fillna(''), desc='Sequence to SMILES')]
    frame['decode_status'] = ['ok' if s else 'reconstruction_failed' for s in frame['restored_smiles']]
    frame.to_csv(c.CONVERT_OUTPUT, index=False, encoding='utf-8-sig')
    print(c.CONVERT_OUTPUT)


def seq_pack_to_mol():
    import csv
    codec = SequenceCodec()
    pack = torch_load(c.SEQUENCE_PACK)
    if pack['vocab_sha256'] != sha256_file(c.VOCAB_JSON):
        raise ValueError('Packed sequence vocabulary identity differs from x_vocab.json.')
    ids, offsets = pack['token_ids'], pack['offsets']
    with c.CONVERT_OUTPUT.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence_id', 'token_ids', 'restored_smiles', 'status'])
        for i in tqdm(range(len(offsets)-1), desc='Packed sequences to SMILES'):
            core = ids[int(offsets[i]):int(offsets[i+1])].tolist()
            smiles = codec.sequence_to_smiles(core)
            writer.writerow([i, ' '.join(map(str,core)), smiles or '', 'ok' if smiles else 'reconstruction_failed'])
    print(c.CONVERT_OUTPUT)


def mol_to_graph():
    import dgl
    from utils.graph_codec import mol_to_graph as encode
    frame = pd.read_csv(c.INPUT_CSV)
    col = next(col for col in frame.columns if col.strip().lower() == 'smiles')
    graphs, source, row_ids, records = [], [], [], []
    for i,s in enumerate(tqdm(frame[col].fillna('').astype(str), desc='SMILES to DGL')):
        graph = encode(s)
        if graph is None:
            records.append(dict(row_id=i, graph_id=None, graph_status='invalid_smiles'))
            continue
        records.append(dict(row_id=i, graph_id=len(graphs), graph_status='ok'))
        graphs.append(graph); source.append(s); row_ids.append(i)
    if graphs:
        dgl.save_graphs(str(c.GRAPH_OUTPUT), graphs, {'row_idx': torch.tensor(row_ids, dtype=torch.int64)})
        torch.save(dict(schema='BLOCK_GRAPH_CODEC_V1', source_smiles=source, row_idx=torch.tensor(row_ids)), c.GRAPH_METADATA_OUTPUT)
    pd.DataFrame(records).to_csv(c.TABLES/'graph_index.csv', index=False, encoding='utf-8-sig')
    if graphs:
        print(f'Encoded {len(graphs)} graphs to {c.GRAPH_OUTPUT}')
    else:
        print('No graphs written; see graph_index.csv for input statuses.')


def graph_to_mol():
    import dgl
    from utils.graph_codec import graph_to_mol as decode
    graphs, labels = dgl.load_graphs(str(c.GRAPH_INPUT))
    sources = None
    if c.GRAPH_METADATA is not None and c.GRAPH_METADATA.exists():
        metadata = torch_load(c.GRAPH_METADATA)
        sources = metadata.get('source_smiles', metadata.get('canonical_smiles'))
        # Only use aligned sources; legacy labels and graphs share the same order.
        if sources is not None and len(sources) != len(graphs):
            raise ValueError('Graph metadata count differs from graph count; source alignment is unsafe.')
        if 'row_idx' in metadata and 'row_idx' in labels and not torch.equal(metadata['row_idx'], labels['row_idx']):
            raise ValueError('Graph metadata row order differs from graph order.')
    rows=[]
    for i,graph in enumerate(tqdm(graphs, desc='DGL to SMILES')):
        mol,status = decode(graph, sources[i] if sources is not None else None)
        rows.append(dict(graph_id=i, row_id=int(labels['row_idx'][i]) if 'row_idx' in labels else i,
                         smiles=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol is not None else None, status=status))
    pd.DataFrame(rows).to_csv(c.CONVERT_OUTPUT,index=False,encoding='utf-8-sig')
    print(c.CONVERT_OUTPUT)


def main():
    c.TABLES.mkdir(parents=True, exist_ok=True)
    {'mol_to_seq':mol_to_seq, 'seq_to_mol':seq_to_mol, 'seq_pack_to_mol':seq_pack_to_mol, 'mol_to_graph':mol_to_graph, 'graph_to_mol':graph_to_mol}[c.CONVERT_MODE]()


if __name__ == '__main__':
    main()
