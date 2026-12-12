"""Kiến trúc chuẩn bài báo CLIP (arXiv:2103.00020 §2.4): Modified ResNet-50, ViT, Text Transformer, CLIP, BoW, Transformer LM."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuickGELU(nn.Module):
    """Hàm kích hoạt QuickGELU chuẩn trong OpenAI CLIP."""

    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Bottleneck(nn.Module):
    """Modified ResNet Bottleneck (ResNet-D + antialiased AvgPool2d trước conv giảm mẫu)."""

    expansion = 4

    def __init__(self, inplanes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu3 = nn.ReLU(inplace=True)

        self.downsample = None
        if stride > 1 or inplanes != planes * self.expansion:
            layers = []
            if stride > 1:
                layers.append(nn.AvgPool2d(stride))
            layers.append(nn.Conv2d(inplanes, planes * self.expansion, kernel_size=1, stride=1, bias=False))
            layers.append(nn.BatchNorm2d(planes * self.expansion))
            self.downsample = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        out = self.avgpool(out)
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu3(out + identity)


class AttentionPool2d(nn.Module):
    """QKV Multi-Head Attention Pooling 2D (CLIP §2.4), tường minh để xuất ONNX sạch."""

    def __init__(self, spacial_dim: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.positional_embedding = nn.Parameter(
            torch.randn(spacial_dim ** 2 + 1, embed_dim) / (embed_dim ** 0.5)
        )
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.reshape(b, c, h * w).permute(0, 2, 1)  # [B, HW, C]
        mean_tok = x.mean(dim=1, keepdim=True)       # [B, 1, C]
        x = torch.cat([mean_tok, x], dim=1) + self.positional_embedding.unsqueeze(0)

        q = self.q_proj(x[:, :1, :]).reshape(b, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, h * w + 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, h * w + 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(b, c)
        return self.c_proj(out)


class ModifiedResNet(nn.Module):
    """CLIP Modified ResNet-50: 3-conv stem + AvgPool + Bottleneck [3,4,6,3] + BlurPool + AttentionPool2d."""

    def __init__(self, layers=(3, 4, 6, 3), width=32, img_size=224, heads=16):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width // 2)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(width // 2, width // 2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width // 2)
        self.relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(width // 2, width, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        self.relu3 = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(2)

        self._inplanes = width
        self.layer1 = self._make_layer(width, layers[0], stride=1)
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2)

        self.feat_dim = width * 8 * Bottleneck.expansion
        self.attnpool = AttentionPool2d(img_size // 32, self.feat_dim, heads, self.feat_dim)

        # Khởi tạo chuẩn OpenAI CLIP: zero-init bn3 và scale trọng số AttentionPool2d
        for m in self.modules():
            if isinstance(m, Bottleneck):
                nn.init.zeros_(m.bn3.weight)
        std = self.feat_dim ** -0.5
        for proj in (self.attnpool.q_proj, self.attnpool.k_proj, self.attnpool.v_proj, self.attnpool.c_proj):
            nn.init.normal_(proj.weight, std=std)

    def _make_layer(self, planes, blocks, stride=1):
        layers = [Bottleneck(self._inplanes, planes, stride)]
        self._inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self._inplanes, planes, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.avgpool(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.attnpool(x)


class ResidualAttentionBlock(nn.Module):
    """Pre-LN Transformer block chuẩn OpenAI CLIP (QuickGELU, hỗ trợ causal mask, xuất ONNX sạch)."""

    def __init__(self, d_model: int, n_head: int, causal: bool = False, max_len: int = 256):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.causal = causal
        self.ln_1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            QuickGELU(),
            nn.Linear(d_model * 4, d_model),
        )
        if causal:
            mask = torch.triu(torch.full((max_len, max_len), -1e9), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        b, seq_len, c = x.shape
        h = self.ln_1(x)
        qkv = self.qkv(h).reshape(b, seq_len, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if self.causal:
            attn = attn + self.causal_mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(b, seq_len, c)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln_2(x))
        return x


class VisionTransformer(nn.Module):
    """CLIP Vision Transformer (Mục 2.4): bổ sung ln_pre sau patch + positional embedding."""

    def __init__(self, img_size=224, patch_size=16, width=384, layers=6, heads=6):
        super().__init__()
        scale = width ** -0.5
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        grid = img_size // patch_size
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(grid * grid + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.blocks = nn.ModuleList([ResidualAttentionBlock(width, heads, causal=False) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)
        self.feat_dim = width

    def forward(self, x):
        b = x.shape[0]
        x = self.conv1(x).flatten(2).transpose(1, 2)
        cls = self.class_embedding.unsqueeze(0).unsqueeze(0).expand(b, 1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.unsqueeze(0)
        x = self.ln_pre(x)
        for blk in self.blocks:
            x = blk(x)
        return self.ln_post(x[:, 0, :])


class TextTransformer(nn.Module):
    """CLIP Causal Text Transformer (Mục 2.4): mặt nạ nhân quả, trích đặc trưng tại token <eos>."""

    def __init__(self, vocab_size=16000, ctx_len=48, width=384, layers=6, heads=6, eos_id=None):
        super().__init__()
        self.eos_id = eos_id
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(ctx_len, width))
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads, causal=True, max_len=ctx_len) for _ in range(layers)]
        )
        self.ln_final = nn.LayerNorm(width)
        self.feat_dim = width

    def forward(self, input_ids):
        b, seq_len = input_ids.shape
        x = self.token_embedding(input_ids) + self.positional_embedding[:seq_len].unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_final(x)
        if self.eos_id is not None:
            eos_idx = (input_ids == self.eos_id).to(torch.int64).argmax(dim=-1)
        else:
            eos_idx = input_ids.argmax(dim=-1)
        gather_idx = eos_idx.view(b, 1, 1).expand(b, 1, x.shape[-1])
        return x.gather(1, gather_idx).squeeze(1)


class CLIP(nn.Module):
    """Mô hình CLIP hoàn chỉnh (arXiv:2103.00020 Hình 3): hỗ trợ cả Modified ResNet-50 và ViT."""

    def __init__(
        self,
        visual_type="rn50",
        img_size=224,
        rn_width=32,
        rn_heads=16,
        vit_patch=16,
        vit_width=384,
        vit_layers=6,
        vit_heads=6,
        vocab_size=16000,
        ctx_len=48,
        text_width=384,
        text_layers=6,
        text_heads=6,
        embed_dim=256,
        eos_id=None,
    ):
        super().__init__()
        self.visual_type = visual_type
        self.img_size = img_size
        self.ctx_len = ctx_len
        self.embed_dim = embed_dim

        if visual_type == "rn50":
            self.visual = ModifiedResNet(layers=(3, 4, 6, 3), width=rn_width, img_size=img_size, heads=rn_heads)
        elif visual_type == "vit":
            self.visual = VisionTransformer(
                img_size=img_size,
                patch_size=vit_patch,
                width=vit_width,
                layers=vit_layers,
                heads=vit_heads,
            )
        else:
            raise ValueError(f"visual_type không hợp lệ: {visual_type}")

        self.text = TextTransformer(
            vocab_size=vocab_size,
            ctx_len=ctx_len,
            width=text_width,
            layers=text_layers,
            heads=text_heads,
            eos_id=eos_id,
        )
        self.W_i = nn.Parameter(torch.randn(self.visual.feat_dim, embed_dim) * (self.visual.feat_dim ** -0.5))
        self.W_t = nn.Parameter(torch.randn(self.text.feat_dim, embed_dim) * (self.text.feat_dim ** -0.5))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self._init_residual_projections()

    def _init_residual_projections(self):
        n_t = len(self.text.blocks)
        for blk in self.text.blocks:
            nn.init.normal_(blk.proj.weight, std=(blk.proj.in_features ** -0.5) / math.sqrt(2 * n_t))
            nn.init.normal_(blk.mlp[2].weight, std=(blk.mlp[2].in_features ** -0.5) / math.sqrt(2 * n_t))
        if isinstance(self.visual, VisionTransformer):
            n_v = len(self.visual.blocks)
            for blk in self.visual.blocks:
                nn.init.normal_(blk.proj.weight, std=(blk.proj.in_features ** -0.5) / math.sqrt(2 * n_v))
                nn.init.normal_(blk.mlp[2].weight, std=(blk.mlp[2].in_features ** -0.5) / math.sqrt(2 * n_v))

    def encode_image(self, x, return_feat=False):
        feat = self.visual(x)
        embed = F.normalize(feat @ self.W_i, dim=-1)
        return (feat, embed) if return_feat else embed

    def encode_text(self, input_ids):
        feat = self.text(input_ids)
        return F.normalize(feat @ self.W_t, dim=-1)

    def forward(self, images, input_ids):
        zi = self.encode_image(images)
        zt = self.encode_text(input_ids)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits_i = scale * (zi @ zt.T)
        return logits_i, logits_i.T


class BagOfWordsCLIP(nn.Module):
    """Baseline Bag-of-Words Predictive (CLIP §2.3, Hình 2): dự đoán túi từ thay vì học tương phản."""

    def __init__(self, rn_width=32, img_size=224, rn_heads=16, vocab_size=16000):
        super().__init__()
        self.visual = ModifiedResNet(layers=(3, 4, 6, 3), width=rn_width, img_size=img_size, heads=rn_heads)
        self.head = nn.Linear(self.visual.feat_dim, vocab_size)

    def forward(self, x):
        return self.head(self.visual(x))


BagOfWordsResNet50 = BagOfWordsCLIP


class TransformerLM(nn.Module):
    """Baseline Transformer Language Model sinh chú thích tự hồi quy từ đặc trưng ảnh (CLIP §2.3, Hình 2)."""

    def __init__(
        self,
        rn_width=32,
        img_size=224,
        rn_heads=16,
        vocab_size=16000,
        ctx_len=48,
        width=384,
        layers=6,
        heads=6,
    ):
        super().__init__()
        self.visual = ModifiedResNet(layers=(3, 4, 6, 3), width=rn_width, img_size=img_size, heads=rn_heads)
        self.visual_proj = nn.Linear(self.visual.feat_dim, width)
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(torch.empty(ctx_len + 1, width))
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        self.blocks = nn.ModuleList(
            [ResidualAttentionBlock(width, heads, causal=True, max_len=ctx_len + 1) for _ in range(layers)]
        )
        self.ln_final = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, images, input_ids):
        vis_tok = self.visual_proj(self.visual(images)).unsqueeze(1)  # [B, 1, C]
        txt_tok = self.token_embedding(input_ids)                     # [B, L, C]
        x = torch.cat([vis_tok, txt_tok], dim=1)
        x = x + self.positional_embedding[: x.shape[1]].unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_final(x)
        return self.lm_head(x[:, :-1, :])  # dự đoán token tiếp theo cho input_ids


def symmetric_clip_loss(logits_i, logits_t=None):
    """Symmetric Cross-Entropy Loss (CLIP Hình 3)."""
    if logits_t is None:
        logits_t = logits_i.T
    labels = torch.arange(logits_i.shape[0], device=logits_i.device)
    return 0.5 * (F.cross_entropy(logits_i, labels) + F.cross_entropy(logits_t, labels))


def bow_loss(logits, input_ids, pad_id=0, sos_id=1, eos_id=None):
    """Loss dự đoán phân phối túi từ chuẩn hóa (Bag-of-Words Predictive baseline)."""
    vocab_size = logits.shape[-1]
    tgt = torch.zeros((input_ids.shape[0], vocab_size), device=logits.device, dtype=torch.float32)
    tgt.scatter_(1, input_ids.long(), 1.0)
    for sid in (pad_id, sos_id, eos_id):
        if sid is not None and 0 <= sid < vocab_size:
            tgt[:, sid] = 0.0
    tgt = tgt / tgt.sum(dim=1, keepdim=True).clamp(min=1.0)
    return -(tgt * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


def lm_loss(logits, input_ids, pad_id=0):
    """Cross-Entropy loss cho Transformer LM, bỏ qua token đệm <pad>."""
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        input_ids.long().reshape(-1),
        ignore_index=pad_id,
    )


def build_model(arch, cfg, vocab_size, eos_id=None):
    """Khởi tạo mô hình theo tên kiến trúc ('clip_rn50', 'clip_vit', 'bow_rn50', 'lm_rn50') và cấu hình cfg."""
    if arch in ("clip_rn50", "clip_vit"):
        visual_type = "rn50" if arch == "clip_rn50" else "vit"
        return CLIP(
            visual_type=visual_type,
            img_size=cfg.train_res,
            rn_width=cfg.rn_width,
            rn_heads=cfg.rn_heads,
            vit_patch=cfg.vit_patch,
            vit_width=cfg.vit_width,
            vit_layers=cfg.vit_layers,
            vit_heads=cfg.vit_heads,
            vocab_size=vocab_size,
            ctx_len=cfg.ctx_len,
            text_width=cfg.text_width,
            text_layers=cfg.text_layers,
            text_heads=cfg.text_heads,
            embed_dim=cfg.embed_dim,
            eos_id=eos_id,
        )
    if arch == "bow_rn50":
        return BagOfWordsCLIP(
            rn_width=cfg.rn_width,
            img_size=cfg.train_res,
            rn_heads=cfg.rn_heads,
            vocab_size=vocab_size,
        )
    if arch == "lm_rn50":
        return TransformerLM(
            rn_width=cfg.rn_width,
            img_size=cfg.train_res,
            rn_heads=cfg.rn_heads,
            vocab_size=vocab_size,
            ctx_len=cfg.ctx_len,
            width=cfg.text_width,
            layers=cfg.text_layers,
            heads=cfg.text_heads,
        )
    raise ValueError(f"Kiến trúc chưa hỗ trợ: {arch}")
