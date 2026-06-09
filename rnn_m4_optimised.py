"""
RNN Sentiment Classifier — Optimised for Apple M4 (10-core CPU / 10-core GPU)
=============================================================================
Strategy:
  - Tokenisation / vocab building  → CPU  (sequential string ops, not parallelisable)
  - Embedding lookups              → GPU (MPS)  (large gather ops)
  - RNN forward / backward pass    → GPU (MPS)  (dense matmuls)
  - Loss aggregation / logging     → CPU  (scalar ops)
  - DataLoader                     → CPU workers, no pin_memory (unified memory arch)

Amazon Reviews CSV expected columns:
  'reviewText'  (raw review string)
  'overall'     (1.0–5.0 star rating)

Sentiment mapping: overall >= 4 → positive (1), else → negative (0)

Usage:
  python rnn_m4_optimised.py --csv /path/to/reviews.csv
"""

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────
#  Device setup — prefer MPS (Metal), else CPU
# ─────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        print("✅  MPS (Apple Metal) device found — using M4 GPU")
    else:
        device = torch.device("cpu")
        print("⚠️   MPS not available — falling back to CPU")
    return device


# ─────────────────────────────────────────────
#  Tokeniser (runs on CPU)
# ─────────────────────────────────────────────
_CLEAN = re.compile(r"[^a-z0-9\s]")

def tokenise(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    return _CLEAN.sub("", text.lower()).split()


class Vocabulary:
    PAD, UNK = "<PAD>", "<UNK>"

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []

    def build(self, texts: list[str]) -> None:
        """Build vocab from a list of raw strings. Runs on CPU."""
        counter: Counter = Counter()
        for text in texts:
            counter.update(tokenise(text))

        # Reserve 0 = PAD, 1 = UNK
        self.idx2word = [self.PAD, self.UNK]
        self.idx2word += [w for w, c in counter.most_common() if c >= self.min_freq]
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}
        print(f"📚  Vocabulary size: {len(self.idx2word):,} tokens "
              f"(min_freq={self.min_freq})")

    def encode(self, text: str) -> list[int]:
        unk = self.word2idx[self.UNK]
        return [self.word2idx.get(w, unk) for w in tokenise(text)]

    def __len__(self) -> int:
        return len(self.idx2word)


# ─────────────────────────────────────────────
#  Dataset (tokenisation on CPU via workers)
# ─────────────────────────────────────────────
class AmazonReviewDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: Vocabulary,
                 max_len: int = 256):
        self.encoded = [
            torch.tensor(vocab.encode(t)[:max_len], dtype=torch.long)
            for t in texts
        ]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return self.encoded[idx], self.labels[idx]


def collate_fn(batch):
    """
    Pad sequences to the longest in the batch.
    Lengths kept on CPU for pack_padded_sequence.
    Tensors sent to GPU inside the training loop (not here) to
    avoid multiprocessing + MPS tensor sharing issues.
    """
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = pad_sequence(seqs, batch_first=True, padding_value=0)  # (B, T)
    labels = torch.stack(labels)
    return padded, lengths, labels


# ─────────────────────────────────────────────
#  RNN Model (lives on GPU / MPS)
# ─────────────────────────────────────────────
class SentimentRNN(nn.Module):
    """
    Embedding → Bidirectional GRU → Global mean pool → Linear classifier

    Why GRU over vanilla RNN?
      - Gating resolves the vanishing-gradient problem common in long reviews
      - Still lightweight enough for M4 GPU inference to be fast
    Why bidirectional?
      - Reviews often have sentiment clues at both ends; bi-GRU captures both
    Why mean pool (not last hidden)?
      - More robust across variable-length sequences; avoids padding noise
    """

    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 256, n_layers: int = 2,
                 dropout: float = 0.3, n_classes: int = 2):
        super().__init__()

        # Embedding: (vocab_size, embed_dim) — GPU gather op
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Bidirectional GRU — GPU matmuls
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        # Classifier head — small, fast on either device
        self.fc = nn.Linear(hidden_dim * 2, n_classes)  # *2 for bidirectional

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: (B, T)  lengths: (B,) on CPU
        embedded = self.dropout(self.embedding(x))          # (B, T, E)

        # Pack → avoids computing over padding tokens
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        output, _ = pad_packed_sequence(packed_out, batch_first=True)  # (B, T, 2H)

        # Mean pool over real (non-padded) timesteps
        mask = (x != 0).unsqueeze(-1).float()               # (B, T, 1)
        summed = (output * mask).sum(dim=1)                  # (B, 2H)
        lengths_gpu = lengths.to(x.device).float().unsqueeze(1)
        mean_pooled = summed / lengths_gpu.clamp(min=1)      # (B, 2H)

        return self.fc(self.dropout(mean_pooled))            # (B, n_classes)


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimiser, criterion, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for padded, lengths, labels in loader:
        # Move data to GPU — unified memory means this is nearly free on M4
        padded = padded.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # lengths stay on CPU (required by pack_padded_sequence)

        optimiser.zero_grad(set_to_none=True)  # faster than zero_grad()

        logits = model(padded, lengths)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping — important for RNNs
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for padded, lengths, labels in loader:
        padded = padded.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(padded, lengths)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────
#  Inference helper
# ─────────────────────────────────────────────
@torch.no_grad()
def predict(texts: list[str], model: SentimentRNN, vocab: Vocabulary,
            device: torch.device, max_len: int = 256) -> list[str]:
    model.eval()
    encoded = [torch.tensor(vocab.encode(t)[:max_len], dtype=torch.long) for t in texts]
    lengths = torch.tensor([max(len(e), 1) for e in encoded], dtype=torch.long)
    padded = pad_sequence(encoded, batch_first=True, padding_value=0).to(device)

    logits = model(padded, lengths)
    preds = logits.argmax(dim=1).cpu().tolist()
    return ["positive ✅" if p == 1 else "negative ❌" for p in preds]


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="M4-optimised RNN sentiment classifier")
    parser.add_argument("--csv",      type=str, required=True,      help="Path to Amazon reviews CSV")
    parser.add_argument("--text_col", type=str, default="reviewText",help="Column name for review text")
    parser.add_argument("--label_col",type=str, default="overall",  help="Column name for star rating")
    parser.add_argument("--max_rows", type=int, default=100_000,    help="Rows to load (None = all)")
    parser.add_argument("--max_len",  type=int, default=256,        help="Max tokens per review")
    parser.add_argument("--min_freq", type=int, default=3,          help="Min token frequency for vocab")
    parser.add_argument("--embed_dim",type=int, default=128)
    parser.add_argument("--hidden",   type=int, default=256)
    parser.add_argument("--layers",   type=int, default=2)
    parser.add_argument("--dropout",  type=float, default=0.3)
    parser.add_argument("--epochs",   type=int, default=10)
    parser.add_argument("--batch",    type=int, default=128,        help="Batch size (128–256 suits M4 GPU)")
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--val_split",type=float, default=0.1)
    parser.add_argument("--workers",  type=int, default=4,          help="DataLoader CPU workers")
    parser.add_argument("--save",     type=str, default="rnn_m4.pt",help="Checkpoint save path")
    args = parser.parse_args()

    device = get_device()

    # ── Load CSV (CPU) ──────────────────────────────────────────────────
    print(f"\n📂  Loading CSV: {args.csv}")
    df = pd.read_csv(args.csv, nrows=args.max_rows, usecols=[args.text_col, args.label_col])
    df = df.dropna(subset=[args.text_col, args.label_col])
    df[args.text_col] = df[args.text_col].astype(str)

    # Binarise: >=4 stars → positive, else negative
    labels = (df[args.label_col].astype(float) >= 4.0).astype(int).tolist()
    texts  = df[args.text_col].tolist()
    pos_ratio = sum(labels) / len(labels)
    print(f"📊  {len(texts):,} reviews loaded | "
          f"positive: {pos_ratio:.1%}  negative: {1-pos_ratio:.1%}")

    # ── Vocabulary (CPU) ────────────────────────────────────────────────
    vocab = Vocabulary(min_freq=args.min_freq)
    vocab.build(texts)

    # ── Train / val split (CPU) ─────────────────────────────────────────
    n_val   = int(len(texts) * args.val_split)
    indices = np.random.permutation(len(texts))
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    train_texts  = [texts[i]  for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts    = [texts[i]  for i in val_idx]
    val_labels   = [labels[i] for i in val_idx]

    # ── Datasets & loaders ──────────────────────────────────────────────
    # num_workers>0 uses CPU cores for tokenisation/collation,
    # keeping the GPU fed continuously
    train_ds = AmazonReviewDataset(train_texts, train_labels, vocab, args.max_len)
    val_ds   = AmazonReviewDataset(val_texts,   val_labels,   vocab, args.max_len)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.workers,   # CPU workers for data prep
        pin_memory=False,           # Not needed — unified memory on M4
        persistent_workers=True,    # Avoids fork overhead between epochs
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch * 2, shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=True,
    )

    # ── Model → GPU ─────────────────────────────────────────────────────
    model = SentimentRNN(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden,
        n_layers=args.layers,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n🧠  Model: {n_params:,} trainable parameters → {device}")

    # Class-weighted loss to handle Amazon's natural positive skew
    pos_weight = (1 - pos_ratio) / pos_ratio
    weight = torch.tensor([1.0, pos_weight], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Cosine LR schedule — decays smoothly across epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-5
    )

    # ── Training loop ───────────────────────────────────────────────────
    best_val_acc = 0.0
    print(f"\n{'Epoch':>6} {'Train Loss':>11} {'Train Acc':>10} "
          f"{'Val Loss':>9} {'Val Acc':>9} {'Time':>7}")
    print("─" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_epoch(model, train_loader, optimiser, criterion, device)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        marker = " ⭐" if vl_acc > best_val_acc else ""
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "vocab": vocab,
                "args": args,
            }, args.save)

        print(f"{epoch:>6} {tr_loss:>11.4f} {tr_acc:>9.2%} "
              f"{vl_loss:>9.4f} {vl_acc:>8.2%}  {elapsed:>5.1f}s{marker}")

    print(f"\n✅  Best val accuracy: {best_val_acc:.2%}  |  checkpoint: {args.save}")

    # ── Quick sanity-check predictions ──────────────────────────────────
    samples = [
        "This product is absolutely amazing, would buy again!",
        "Terrible quality, broke after one day. Total waste of money.",
        "It's okay, not great but does the job.",
        "Best purchase I have ever made. Highly recommended.",
    ]
    print("\n🔍  Sample predictions:")
    for text, sentiment in zip(samples, predict(samples, model, vocab, device)):
        print(f"  [{sentiment}]  {text[:70]}")


if __name__ == "__main__":
    main()
