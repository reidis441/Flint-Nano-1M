import torch
import torch.nn as nn
import math
import torch.nn.functional as F

text = "Hello, World! This is a test of Flint model"

# Configuring sorted list of unique words
chars = sorted(set(text))
vocab_size = len(chars)

# Two tabs translate: symbol -> ID and ID -> symbol
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)
    

# One word test
ids = encode("Hello")
x = torch.tensor([ids], dtype=torch.long)

print("Vocab size: ", vocab_size)
print("ID symbol: ", ids)
print("Tensor: ", x)
print("Shape (B, T): ", x.shape)
print("Return: ", decode(x[0].tolist()))

#Embeddings
block_size = 64  # max context length
n_embd = 128     # vector size per token

# Two lookup tables: token ID -> vector, position -> vector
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

# Compare the two 'l' letters (index 2 and 3)
print("Same before pos?", torch.equal(tok_emb[0, 2], tok_emb[0, 3]))
print("Same after pos? ", torch.equal(x_emb[0, 2], x_emb[0, 3]))

#Single Self-Attention Head
head_size = 32  # 128 / 4 heads (we will add 4 heads in Step 4)

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask (not a trainable weight)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size) - "what I contain"
        q = self.query(x)  # (B, T, head_size) - "what I look for"
        v = self.value(x)  # (B, T, head_size) - "what info I share"

        # Affinity scores between all pairs of tokens: (B, T, T)
        wei = q @ k.transpose(-2, -1) / math.sqrt(head_size)
        # Block future tokens so softmax gives them 0.0
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)

        out = wei @ v  # (B, T, head_size)
        return out, wei

head = Head(head_size)
out, wei = head(x_emb)

print("\n--- Single Head ---")
print("out shape:", out.shape)
print("wei shape:", wei.shape)
print("Attention weights:\n", torch.round(wei[0].detach(), decimals=2))