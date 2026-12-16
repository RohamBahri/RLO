"""Sparse local attention and a few global tokens per problem (PyTorch only).

No dense all-pairs attention, no problem-specific adapters, no policy/value head.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn


def segment_softmax(logits, dst, count):
    if logits.shape[0] == 0:
        return logits
    index = dst[:, None].expand_as(logits)
    maxima = logits.new_full((count, logits.shape[1]), -torch.inf)
    maxima.scatter_reduce_(0, index, logits.detach(), reduce="amax", include_self=True)
    weights = (logits - maxima[dst]).exp()
    totals = logits.new_zeros((count, logits.shape[1])).index_add_(0, dst, weights)
    return weights / totals[dst].clamp_min(torch.finfo(weights.dtype).tiny)


class EdgeAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.width, self.heads = width, heads
        self.depth = width // heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.edge_logit = nn.Linear(1, heads, bias=False)
        self.edge_value = nn.Linear(1, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, source, target, edges, attr):
        src, dst = edges
        q = self.q(target).reshape(-1, self.heads, self.depth)
        k = self.k(source).reshape(-1, self.heads, self.depth)
        v = self.v(source).reshape(-1, self.heads, self.depth)
        logits = (q[dst] * k[src]).sum(-1) / math.sqrt(self.depth)
        logits = logits + self.edge_logit(attr)
        weights = segment_softmax(logits, dst, len(target))
        messages = v[src] + self.edge_value(attr).reshape(-1, self.heads, self.depth)
        aggregate = target.new_zeros((len(target), self.heads, self.depth))
        aggregate.index_add_(0, dst, weights[..., None] * messages)
        return self.out(aggregate.reshape(len(target), self.width))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.vc = EdgeAttention(width, heads)
        self.cv = EdgeAttention(width, heads)
        self.to_global = EdgeAttention(width, heads)
        self.from_global = EdgeAttention(width, heads)
        self.vn = nn.LayerNorm(width)
        self.cn = nn.LayerNorm(width)
        self.gn = nn.LayerNorm(width)
        self.vn2 = nn.LayerNorm(width)
        self.cn2 = nn.LayerNorm(width)
        self.ffv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(),
                                 nn.Linear(width * 2, width))
        self.ffc = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(),
                                 nn.Linear(width * 2, width))

    def forward(self, v, c, g, graph, global_edges, zero_attr):
        e, a = graph.edges[("var", "con")]
        c = c + self.vc(self.vn(v), self.cn(c), e, a)
        e, a = graph.edges[("con", "var")]
        v = v + self.cv(self.cn(c), self.vn(v), e, a)
        both = torch.cat([self.vn2(v), self.cn2(c)], dim=0)
        g = g + self.to_global(both, self.gn(g), global_edges, zero_attr)
        update = self.from_global(self.gn(g), both, global_edges.flip(0), zero_attr)
        v = v + update[:len(v)]
        c = c + update[len(v):]
        return v + self.ffv(v), c + self.ffc(c), g


@dataclass
class Encoded:
    variables: torch.Tensor
    constraints: torch.Tensor
    global_context: torch.Tensor


class Encoder(nn.Module):
    def __init__(self, var_features, con_features, global_features, *,
                 width=64, layers=3, heads=4, global_tokens=4):
        super().__init__()
        if global_tokens < 1:
            raise ValueError("Need at least one global token")
        self.tokens = global_tokens
        self.v = nn.Linear(var_features, width)
        self.c = nn.Linear(con_features, width)
        self.g = nn.Linear(global_features, width)
        self.seed_tokens = nn.Parameter(torch.randn(global_tokens, width) * .02)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.v_out, self.c_out, self.g_out = [nn.LayerNorm(width) for _ in range(3)]

    @classmethod
    def for_graph(cls, graph, **kwargs):
        return cls(graph.x["var"].shape[1], graph.x["con"].shape[1],
                   graph.global_x.shape[1], **kwargs)

    def forward(self, graph):
        v, c = self.v(graph.x["var"]), self.c(graph.x["con"])
        g = (self.g(graph.global_x)[:, None, :] + self.seed_tokens[None]).flatten(0, 1)
        batch = torch.cat([graph.batch["var"], graph.batch["con"]])
        # Every node connects to only the summary tokens of its own instance.
        nodes = torch.arange(len(batch), device=batch.device).repeat_interleave(self.tokens)
        token_ids = (batch[:, None] * self.tokens
                     + torch.arange(self.tokens, device=batch.device)[None]).flatten()
        e = torch.stack([nodes, token_ids])
        z = v.new_zeros((len(nodes), 1))
        for block in self.blocks:
            v, c, g = block(v, c, g, graph, e, z)
        g = g.reshape(len(graph.global_x), self.tokens, -1).mean(1)
        return Encoded(self.v_out(v), self.c_out(c), self.g_out(g))
