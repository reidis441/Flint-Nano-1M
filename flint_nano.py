import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#1: Tokenizer
text = "Hello, World! This is a test of Flint model"
chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

ids = encode("Hello")
x = torch.tensor([ids], dtype=torch.long)

print("Vocab size:", vocab_size)
print("ID symbol:", ids)
print("Tensor:", x)
print("Shape (B, T):", x.shape)
print("Return:", decode(x[0].tolist()))

# Embeddings
block_size = 64  # max context length
n_embd = 128     # vector size per token

token_emb_table = nn.Embedding(vocab_size, n_embd)
pos_emb_table = nn.Embedding(block_size, n_embd)

B, T = x.shape                # B=1, T=5
tok_emb = token_emb_table(x)  # (1, 5, 128)
pos = torch.arange(T)         # [0, 1, 2, 3, 4]
pos_emb = pos_emb_table(pos)  # (5, 128)
x_emb = tok_emb + pos_emb     # (1, 5, 128)

print("\n--- Embeddings ---")
print("tok_emb shape:", tok_emb.shape)
print("pos_emb shape:", pos_emb.shape)
print("x_emb shape:  ", x_emb.shape)
print("Same before pos?", torch.equal(tok_emb[0, 2], tok_emb[0, 3]))
print("Same after pos? ", torch.equal(x_emb[0, 2], x_emb[0, 3]))

# Single Self-Attention Head
n_head = 4
head_size = n_embd // n_head  # 128 // 4 = 32

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        wei = q @ k.transpose(-2, -1) / math.sqrt(head_size)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)

        out = wei @ v
        return out

#Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd, bias=False)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out

mha = MultiHeadAttention(n_head, head_size)
mha_out = mha(x_emb)

print("\n--- Multi-Head Attention ---")
print("x_emb shape:  ", x_emb.shape)
print("mha_out shape:", mha_out.shape) #change

# EXTEN.. Transformer Block (Attention + FeedForward + LayerNorm + Residual )
class FeedForward(nn.Module): #params 528
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

block = Block(n_embd, n_head)
block_out = block(x_emb)

print("\n--- Transformer Block ---")
print("x_emb shape:    ", x_emb.shape)
print("block_out shape:", block_out.shape)
print("Params in 1 block:", sum(p.numel() for p in block.parameters()))

# 6 full Flint Model & Generation
n_layer = 5

class Flint(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        # Weight tying: share input and output embedding matrix
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.token_emb(idx)                              # (B, T, 128)
        pos = self.pos_emb(torch.arange(T, device=idx.device)) # (T, 128)
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                               # (B, T, 20)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=20):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]       # keep context < 64
            logits = self(idx_cond)[:, -1, :]     # scores for the last token
            probs = F.softmax(logits, dim=-1)     # convert to probabilities
            next_id = torch.multinomial(probs, 1) # pick next token ID
            idx = torch.cat((idx, next_id), dim=1)
        return idx

model = Flint()
total_params = sum(p.numel() for p in model.parameters())
logits = model(x)
out_ids = model.generate(x, max_new_tokens=20)

print("\n--- Flint Model ---")
print(f"Total params: {total_params:,}")
print("Logits shape:", logits.shape)
print("Generated:   ", repr(decode(out_ids[0].tolist())))