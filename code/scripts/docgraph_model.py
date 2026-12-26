"""DocGraph-VLM model parts (Step 5a). Pure PyTorch (+ torchvision roi_align). No PyG needed.

Pieces:
  fourier_2d        continuous 2D sinusoidal coordinate embedding  P2D(b)
  mean_pool_embeddings   cell text -> mean of the LM's token embeddings (t_i)
  RoIExtractor      7x7 RoIAlign over a frozen vision feature map -> one vector per cell (u_i)
  RGAT              relation-aware graph attention over the layout graph -> h_i
  EGPRE             fuses u_i, h_i, P2D(b_i) -> cell tokens z_i, plus K global context tokens,
                    plus the two auxiliary losses (edge prediction, InfoNCE alignment)
  FrozenSigLIP      frozen vision encoder wrapper -> feature map [B, C, Hf, Wf]

Deviations from the paper draft (all deliberate, mention them in the write-up):
  * attention logit uses q.(k + W_a a) per head instead of q.[k || W_a a]
  * RGAT layers use residual + LayerNorm (stability)
  * RoIAlign features are reduced with a 1x1 conv (C -> 128) before flatten+projection
  * output LayerNorm weights start at the LM's embedding scale (so cell tokens are not 30x
    larger than normal token embeddings)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_REL = 5   # RIGHT, DOWN, LEFT, UP, HEADER_SPAN


# ---------------------------------------------------------------- helpers
def fourier_2d(boxes, d_model, scale=100.0):
    """boxes [N,4] in [0,1] -> [N, d_model] (4 coordinates x d_model/4 dims each)."""
    d = d_model // 4
    assert d_model % 4 == 0 and d % 2 == 0, "d_model must be divisible by 8"
    k = torch.arange(d // 2, device=boxes.device, dtype=torch.float32)
    freq = 1.0 / (10000.0 ** (2 * k / d))                       # [d/2]
    ang = boxes.float().unsqueeze(-1) * scale * freq            # [N,4,d/2]
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(1)  # [N, 4*d]


def mean_pool_embeddings(embed, ids, mask):
    """embed: nn.Embedding of the LM; ids/mask [N,T] -> [N, D] mean of token embeddings."""
    e = embed(ids)
    m = mask.unsqueeze(-1).to(e.dtype)
    return (e * m).sum(1) / m.sum(1).clamp(min=1.0)


def scatter_softmax(logits, index, n):
    """softmax of logits [E,H] over the edges that share the same destination node."""
    H = logits.size(1)
    idx = index.unsqueeze(1).expand(-1, H)
    mx = logits.new_full((n, H), float("-inf")).scatter_reduce(0, idx, logits, "amax", include_self=False)
    ex = (logits - mx[index]).exp()
    den = logits.new_zeros((n, H)).index_add(0, index, ex)
    return ex / (den[index] + 1e-9)


# ---------------------------------------------------------------- vision
class FrozenSigLIP(nn.Module):
    """Frozen SigLIP vision tower. pixel_values [B,3,S,S] -> feature map [B, C, S/16, S/16]."""
    def __init__(self, name="google/siglip-base-patch16-512", dtype=torch.float16):
        super().__init__()
        from transformers import SiglipVisionModel
        try:
            self.m = SiglipVisionModel.from_pretrained(name, dtype=dtype)
        except TypeError:
            self.m = SiglipVisionModel.from_pretrained(name, torch_dtype=dtype)
        self.m.requires_grad_(False)
        self.m.eval()
        self.out_dim = self.m.config.hidden_size
        self.patch = self.m.config.patch_size

    def train(self, mode=True):          # always stay in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, pixel_values):
        h = self.m(pixel_values=pixel_values.to(self.m.dtype)).last_hidden_state   # [B, HW, C]
        B, n, C = h.shape
        side = int(round(math.sqrt(n)))
        return h.transpose(1, 2).reshape(B, C, side, side)


class RoIExtractor(nn.Module):
    """7x7 RoIAlign per cell box -> flatten -> linear to the LM width."""
    def __init__(self, c_in, d_out, c_mid=128, out_size=7):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(c_in, c_mid, 1), nn.GELU())
        self.out_size = out_size
        self.proj = nn.Linear(c_mid * out_size * out_size, d_out)

    def forward(self, feat, boxes_list):
        """feat [B,C,Hf,Wf]; boxes_list: B tensors [N_b,4] normalized -> [sum N_b, d_out]"""
        from torchvision.ops import roi_align
        B, C, Hf, Wf = feat.shape
        f = self.reduce(feat.to(self.reduce[0].weight.dtype)).float()
        scale = torch.tensor([Wf, Hf, Wf, Hf], dtype=torch.float32, device=feat.device)
        scaled = [b.float() * scale for b in boxes_list]
        out = roi_align(f, scaled, output_size=self.out_size, spatial_scale=1.0,
                        sampling_ratio=2, aligned=True)                      # [N, c_mid, 7, 7]
        return self.proj(out.flatten(1))


# ---------------------------------------------------------------- graph
class RGATLayer(nn.Module):
    def __init__(self, dim, heads=8, n_rel=N_REL, edge_dim=6, dropout=0.1):
        super().__init__()
        assert dim % heads == 0
        self.dim, self.H, self.dh, self.R = dim, heads, dim // heads, n_rel
        self.Wq = nn.Parameter(torch.randn(n_rel, dim, dim) * dim ** -0.5)
        self.Wk = nn.Parameter(torch.randn(n_rel, dim, dim) * dim ** -0.5)
        self.Wv = nn.Parameter(torch.randn(n_rel, dim, dim) * dim ** -0.5)
        self.We = nn.Linear(edge_dim, dim)     # edge attributes -> message space
        self.Wa = nn.Linear(edge_dim, dim)     # edge attributes -> attention space
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_type, edge_attr):
        N, D, E = h.size(0), self.dim, edge_index.size(1)
        if E == 0:
            return h
        src, dst = edge_index
        q = h.new_zeros(E, D); k = h.new_zeros(E, D); v = h.new_zeros(E, D)
        for r in range(self.R):                                   # relation-specific projections
            m = (edge_type == r).nonzero(as_tuple=True)[0]
            if m.numel() == 0:
                continue
            q[m] = h[dst[m]] @ self.Wq[r]
            k[m] = h[src[m]] @ self.Wk[r]
            v[m] = h[src[m]] @ self.Wv[r]
        e_att = self.Wa(edge_attr).view(E, self.H, self.dh)
        e_msg = self.We(edge_attr)
        q, k, v = (t.view(E, self.H, self.dh) for t in (q, k, v))
        logits = F.leaky_relu((q * (k + e_att)).sum(-1) / math.sqrt(self.dh), 0.2)   # [E,H]
        alpha = self.drop(scatter_softmax(logits, dst, N))                           # [E,H]
        msg = (alpha.unsqueeze(-1) * v).reshape(E, D) + e_msg
        agg = h.new_zeros(N, D).index_add(0, dst, msg)
        return self.norm(h + self.drop(F.gelu(self.out(agg))))


class RGAT(nn.Module):
    def __init__(self, d_text, dim=512, layers=3, heads=8, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(d_text + 4, dim)                     # W_init [t_i || b_i]
        self.layers = nn.ModuleList([RGATLayer(dim, heads, dropout=dropout) for _ in range(layers)])

    def forward(self, text_emb, boxes, edge_index, edge_type, edge_attr):
        with torch.autocast(device_type=text_emb.device.type, enabled=False):   # graph in fp32
            h = self.inp(torch.cat([text_emb.float(), boxes.float()], dim=-1))
            for layer in self.layers:
                h = layer(h, edge_index, edge_type, edge_attr.float())
        return h


# ---------------------------------------------------------------- projector
class EGPRE(nn.Module):
    def __init__(self, d_lm, c_vis, d_g=512, heads=8, layers=3, k_ctx=16,
                 coord_scale=100.0, emb_std=0.02, d_align=256, dropout=0.1):
        super().__init__()
        self.d_lm, self.k_ctx, self.coord_scale = d_lm, k_ctx, coord_scale
        self.roi = RoIExtractor(c_vis, d_lm)
        self.rgat = RGAT(d_lm, d_g, layers, heads, dropout)
        self.Wu = nn.Linear(d_lm, d_lm)
        self.Wg = nn.Linear(d_g, d_lm)
        self.fuse_norm = nn.LayerNorm(d_lm)
        # global context anchors: K learnable queries cross-attend over all visual patch tokens
        self.q_latent = nn.Parameter(torch.randn(k_ctx, d_lm) * 0.02)
        self.glob_proj = nn.Linear(c_vis, d_lm)
        self.glob_norm = nn.LayerNorm(d_lm)
        for ln in (self.fuse_norm, self.glob_norm):                # start at the LM embedding scale
            nn.init.constant_(ln.weight, emb_std)
            nn.init.zeros_(ln.bias)
        # auxiliary heads
        self.Wtopo = nn.Parameter(torch.randn(N_REL, d_g, d_g) * d_g ** -0.5)
        self.align_u = nn.Linear(d_lm, d_align)
        self.align_h = nn.Linear(d_g, d_align)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, feat, boxes, text_emb, batch, edge_index, edge_type, edge_attr):
        """
        feat [B,C,Hf,Wf] frozen vision features; boxes [Ntot,4]; text_emb [Ntot,d_lm];
        batch [Ntot] graph id per node; edge_* use GLOBAL node indices.
        Returns dict: z [Ntot,d_lm] cell tokens, ctx [B,K,d_lm], u, h
        """
        B = feat.size(0)
        counts = torch.bincount(batch, minlength=B).tolist()
        u = self.roi(feat, list(boxes.split(counts)))                       # [Ntot, d_lm]
        h = self.rgat(text_emb, boxes, edge_index, edge_type, edge_attr)    # [Ntot, d_g]
        pos = fourier_2d(boxes, self.d_lm, self.coord_scale).to(u.dtype)
        z = self.fuse_norm(self.Wu(u) + self.Wg(h.to(u.dtype)) + pos)       # [Ntot, d_lm]

        tokens = self.glob_proj(feat.flatten(2).transpose(1, 2).to(self.glob_proj.weight.dtype))  # [B,HW,d]
        att = torch.softmax((self.q_latent @ tokens.transpose(1, 2)).float() / math.sqrt(self.d_lm), dim=-1)
        ctx = self.glob_norm(att.to(tokens.dtype) @ tokens)                 # [B,K,d_lm]
        return {"z": z, "ctx": ctx, "u": u, "h": h}

    # ---- auxiliary losses
    def _bilinear(self, hs, hd, rel):
        out = hs.new_zeros(hs.size(0))
        for r in range(N_REL):
            m = (rel == r).nonzero(as_tuple=True)[0]
            if m.numel():
                out[m] = ((hs[m] @ self.Wtopo[r]) * hd[m]).sum(-1)
        return out

    def topo_loss(self, h, edge_index, edge_type, batch):
        """BCE edge prediction: real layout edges vs random non-edges inside the same table."""
        src, dst = edge_index
        if src.numel() == 0:
            return h.sum() * 0.0
        h = h.float()
        N, B = h.size(0), int(batch.max().item()) + 1
        pos_logit = self._bilinear(h[src], h[dst], edge_type)
        cnt = torch.bincount(batch, minlength=B)
        ptr = torch.cumsum(cnt, 0) - cnt
        g = batch[src]
        neg_dst = ptr[g] + (torch.rand(src.shape, device=h.device) * cnt[g]).long()
        keep = (neg_dst != src) & ~torch.isin(src * N + neg_dst, src * N + dst)
        loss = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
        if keep.any():
            neg_logit = self._bilinear(h[src[keep]], h[neg_dst[keep]], edge_type[keep])
            loss = loss + F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        return loss

    def align_loss(self, u, h, batch):
        """Symmetric InfoNCE between each cell's visual vector and graph vector (negatives = other cells of the same table)."""
        a = F.normalize(self.align_u(u.float()), dim=-1)
        b = F.normalize(self.align_h(h.float()), dim=-1)
        logits = self.logit_scale.exp().clamp(max=100.0) * (a @ b.t())
        same = batch.unsqueeze(0) == batch.unsqueeze(1)
        logits = logits.masked_fill(~same, float("-inf"))
        tgt = torch.arange(a.size(0), device=a.device)
        return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def split_by_graph(z, batch, B):
    """Concatenated node tensor -> list of B tensors (one per table)."""
    return list(z.split(torch.bincount(batch, minlength=B).tolist()))
