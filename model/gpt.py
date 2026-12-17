"""
STEP 6 — The full model.

Stacks `n_layer` Blocks, ties embedding/unembedding weights, sums the MoE
auxiliary losses across layers, and exposes `num_params(active_only=...)`
which is the single most important number in the whole MoE pitch: total
parameter count can be huge, but only `top_k / num_experts` of each expert
layer's parameters actually do work for any given token. That's the entire
value proposition — model *capacity* scales independently of per-token
compute.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import Block, RMSNorm


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        moe_layers = config.moe_layers if config.moe_layers is not None else list(range(config.n_layer))
        self.blocks = nn.ModuleList([
            Block(config, use_moe=(config.use_moe and i in moe_layers))
            for i in range(config.n_layer)
        ])
        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.tok_emb.weight = self.lm_head.weight   # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        total_aux = x.new_zeros(())
        total_z = x.new_zeros(())
        n_moe_layers = 0

        for block in self.blocks:
            x, aux_loss, z_loss = block(x)
            if block.use_moe:
                total_aux = total_aux + aux_loss
                total_z = total_z + z_loss
                n_moe_layers += 1

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            moe_loss = (total_aux + total_z) / max(n_moe_layers, 1)
            loss = ce_loss + moe_loss

        return logits, loss

    def num_params(self, active_only: bool = False) -> int:
        """Total params, or active params-per-token if active_only=True
        (dense params + top_k/num_experts share of every MoE layer)."""
        if not active_only:
            return sum(p.numel() for p in self.parameters())

        total = 0
        for name, p in self.named_parameters():
            if ".experts." in name:
                continue          # counted separately below, scaled by top_k
            total += p.numel()
        for block in self.blocks:
            if block.use_moe:
                moe = block.ffn
                per_expert_params = sum(p.numel() for p in moe.experts[0].parameters())
                total += per_expert_params * moe.top_k
        return total

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
