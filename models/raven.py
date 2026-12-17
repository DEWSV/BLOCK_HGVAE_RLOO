"""Original EGFR Phase02 inference-only implementation."""
from __future__ import annotations
import math
import dgl
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

NUM_HEADS = 12


NODE_DIM = 41


EDGE_DIM = 10


HIDDEN = 192


EDGE_HIDDEN = 96


LAYERS = 4


HEAD_DIM = HIDDEN * 2


RESERVOIR_DIM = NUM_HEADS * HEAD_DIM


PHYS_DIM = 1056


MORGAN_DIM = 1024


PREDICT_BATCH = 512


EXPERT_SEEDS = (42, 43, 44)


class FrozenMolecularMPNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.atom = nn.Sequential(
            nn.Linear(NODE_DIM, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.LayerNorm(HIDDEN),
        )

        self.bond = nn.Sequential(
            nn.Linear(EDGE_DIM, EDGE_HIDDEN),
            nn.SiLU(),
            nn.Linear(EDGE_HIDDEN, EDGE_HIDDEN),
        )

        self.msg = nn.ModuleList()
        self.gru = nn.ModuleList()
        self.norm = nn.ModuleList()

        for _ in range(LAYERS):
            self.msg.append(
                nn.Sequential(
                    nn.Linear(2 * HIDDEN + EDGE_HIDDEN, HIDDEN),
                    nn.SiLU(),
                    nn.Linear(HIDDEN, HIDDEN),
                )
            )
            self.gru.append(nn.GRUCell(HIDDEN, HIDDEN))
            self.norm.append(nn.LayerNorm(HIDDEN))

    def forward(self, graph):
        with graph.local_scope():
            h = self.atom(graph.ndata["x"].float())
            e = self.bond(graph.edata["edge_attr"].float())

            src, dst = graph.edges(order="eid")
            degrees = (
                graph.in_degrees()
                .to(h.device)
                .float()
                .clamp_min(1.0)
                .sqrt()
                .unsqueeze(1)
            )

            for message_net, gru, norm in zip(self.msg, self.gru, self.norm):
                edge_input = torch.cat((h[src], h[dst], e), dim=-1)
                message = message_net(edge_input)

                aggregate = torch.zeros_like(h)
                aggregate.index_add_(0, dst, message)
                aggregate = aggregate / degrees

                h = norm(gru(aggregate, h))

            graph.ndata["_raven_embedding"] = h

            pooled_mean = dgl.mean_nodes(graph, "_raven_embedding")
            pooled_max = dgl.max_nodes(graph, "_raven_embedding")

            return torch.cat((pooled_mean, pooled_max), dim=-1)


@torch.inference_mode()
def encode_one_split(
    model: nn.Module,
    graphs: list,
    indices: list[int],
    batch_size: int,
    device: torch.device,
    description: str,
) -> torch.Tensor:
    outputs = []

    starts = range(0, len(indices), batch_size)
    for start in tqdm(
        starts,
        total=math.ceil(len(indices) / batch_size),
        desc=description,
        unit="batch",
        dynamic_ncols=True,
        mininterval=0.6,
    ):
        batch_indices = indices[start:start + batch_size]
        batch_graphs = [graphs[int(i)] for i in batch_indices]

        batch_graph = dgl.batch(batch_graphs).to(device)
        embedding = model(batch_graph)

        outputs.append(embedding.detach().to("cpu", dtype=torch.float16))

        del batch_graph, embedding, batch_graphs

    return torch.cat(outputs, dim=0)


class RReadout(nn.Module):
    """Structure-only readout: 4608D frozen reservoir -> pIC50."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(RESERVOIR_DIM, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head = nn.Linear(256, 1)

    def forward(self, reservoir, physical):
        return self.head(self.body(reservoir)).squeeze(-1)


class JReadout(nn.Module):
    """Joint structure + chemistry readout."""

    def __init__(self):
        super().__init__()
        self.struct = nn.Sequential(
            nn.Linear(RESERVOIR_DIM, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.phys = nn.Sequential(
            nn.Linear(PHYS_DIM, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.fusion = nn.Sequential(
            nn.Linear(768, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head = nn.Linear(256, 1)

    def forward(self, reservoir, physical):
        struct = self.struct(reservoir)
        phys = self.phys(physical)
        return self.head(self.fusion(torch.cat((struct, phys), dim=-1))).squeeze(-1)


def device_statistics(stats: dict, device: torch.device) -> dict:
    return {
        key: value.to(device)
        for key, value in stats.items()
        if torch.is_tensor(value)
    }


def normalize_batch(reservoir, physical, stats_device, device):
    reservoir = reservoir.to(device=device, dtype=torch.float32)
    physical = physical.to(device=device, dtype=torch.float32)

    reservoir = (
        reservoir - stats_device["r_mu"]
    ) / stats_device["r_sd"]

    descriptor = (
        physical[:, MORGAN_DIM:] - stats_device["p_mu"]
    ) / stats_device["p_sd"]
    descriptor = descriptor.clamp(-10.0, 10.0)

    physical = torch.cat(
        (physical[:, :MORGAN_DIM], descriptor),
        dim=1,
    )

    return reservoir, physical


@torch.inference_mode()
def predict_neural(
    model,
    reservoir,
    physical,
    stats,
    device,
    batch_size=PREDICT_BATCH,
):
    model.eval()
    stats_device = device_statistics(stats, device)
    outputs = []

    for start in range(0, len(reservoir), batch_size):
        end = min(start + batch_size, len(reservoir))

        r_batch, p_batch = normalize_batch(
            reservoir[start:end],
            physical[start:end],
            stats_device,
            device,
        )

        pred_normalized = model(r_batch, p_batch)
        pred = (
            pred_normalized * stats_device["y_sd"]
            + stats_device["y_mu"]
        )

        outputs.append(pred.detach().cpu().numpy())

    return np.concatenate(outputs, axis=0)


def family_predictions(predictions: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            np.mean(predictions[0:3], axis=0),
            np.mean(predictions[3:6], axis=0),
            np.mean(predictions[6:9], axis=0),
        ),
        axis=0,
    )

