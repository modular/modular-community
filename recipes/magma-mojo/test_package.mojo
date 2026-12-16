import magma.nn as nn
import magma.nn.functional as F
from magma import Graph, OP, Symbol, Tensor, TensorShape
from magma.nn import Module, WarmupCosineLR, optim


struct TinyBlock(Copyable, Module, Movable):
    var norm: nn.RMSNorm
    var attn: nn.MultiHeadAttention
    var ffn: nn.SwiGLU

    def __init__(out self):
        self.norm = nn.RMSNorm(8)
        self.attn = nn.MultiHeadAttention(
            embed_dim=8,
            num_heads=4,
            num_kv_heads=2,
            is_causal=True,
            use_rope=True,
        )
        self.ffn = nn.SwiGLU(8, hidden_dim=16, bias=False)

    def forward(mut self, mut g: Graph, x: Symbol) -> Symbol:
        var h = g.op(OP.ADD, x, self.attn(g, self.norm(g, x)))
        return g.op(OP.ADD, h, self.ffn(g, h))


def build_graph() -> Graph:
    var g = Graph()
    var x = g.input(TensorShape(2, 4, 8))
    var tgt = g.input(TensorShape(2, 4, 8))
    var blk = TinyBlock()
    var pred = blk(g, x)
    g.out(pred)
    g.loss(F.mse_loss(g, pred, tgt))
    return g^


def main():
    comptime g = build_graph()
    var model = nn.Model[g]()
    var opt = optim.AdamW[g](model.parameters, lr=1e-2, weight_decay=0.01)
    var sched = WarmupCosineLR(base_lr=1e-2, warmup_steps=2, total_steps=10)

    var x = Tensor[DType.float32](2, 4, 8)
    var tgt = Tensor[DType.float32](2, 4, 8)
    for i in range(64):
        x[i] = Float32(i % 5) * 0.2
        tgt[i] = Float32(i % 3) * 0.1

    model.train()
    var loss = model.forward(x, tgt)[0]
    opt.zero_grad()
    model.backward()
    _ = optim.clip_grad_norm[g](model.parameters, max_norm=1.0)
    opt.step()
    _ = sched.step(opt)
    model.eval()
    _ = model.inference(x, tgt)
    print("magma-mojo package smoke test passed! loss =", loss)
