#!/usr/bin/env python3
"""Train the CRNN+CTC handwriting recognizer on school_notebooks_RU word
crops. Word-level (image, text) pairs are exactly the supervision CTC
training needs -- no character-level alignment required at this stage
(that comes next, via ctc-segmentation using this trained model).

Usage: uv run pipeline/segmentation/htr/train.py [--epochs N] [--batch-size N]
"""
import argparse
import os
import sys
import time
from pathlib import Path

# MPS has no native CTC loss kernel yet; fall back to CPU for just that op
# (everything else -- conv/LSTM forward+backward -- still runs on MPS).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import WordCropDataset, collate_batch
from model import CRNN
from vocab import Vocab

CKPT_DIR = Path(__file__).parent.parent / "build" / "htr"


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def greedy_decode(log_probs: torch.Tensor, widths: torch.Tensor, vocab: Vocab) -> list[str]:
    # log_probs: (W, B, vocab)
    preds = log_probs.argmax(dim=-1).transpose(0, 1)  # (B, W)
    out = []
    for row, w in zip(preds, widths):
        row = row[:w].tolist()
        collapsed = []
        prev = None
        for idx in row:
            if idx != prev:
                collapsed.append(idx)
            prev = idx
        out.append(vocab.decode(collapsed))
    return out


def evaluate(model, loader, vocab, device, max_batches=20):
    model.eval()
    total_cer_num, total_cer_den = 0, 0
    with torch.no_grad():
        for i, (images, widths, flat_labels, label_lengths) in enumerate(loader):
            if i >= max_batches:
                break
            images = images.to(device)
            log_probs = model(images)
            out_lengths = CRNN.output_length(widths)
            preds = greedy_decode(log_probs.cpu(), out_lengths, vocab)

            offset = 0
            for pred, ll in zip(preds, label_lengths.tolist()):
                target = vocab.decode(flat_labels[offset : offset + ll].tolist())
                offset += ll
                total_cer_num += levenshtein(pred, target)
                total_cer_den += max(1, len(target))
    model.train()
    return total_cer_num / total_cer_den


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit-train", type=int, default=None, help="for smoke-testing")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    vocab = Vocab.load()
    print(f"vocab size (incl. blank): {vocab.size}")

    train_ds = WordCropDataset("train", vocab)
    val_ds = WordCropDataset("val", vocab)
    if args.limit_train:
        train_ds.manifest = train_ds.manifest[: args.limit_train]

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=max(1, args.num_workers // 2),
    )

    model = CRNN(vocab_size=vocab.size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc_loss = torch.nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        n_batches = 0
        for step, (images, widths, flat_labels, label_lengths) in enumerate(train_loader):
            images = images.to(device)
            log_probs = model(images)  # (W, B, vocab)
            input_lengths = CRNN.output_length(widths)

            loss = ctc_loss(log_probs, flat_labels, input_lengths, label_lengths)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
            if step % 200 == 0:
                elapsed = time.time() - epoch_start
                print(
                    f"epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss {running_loss / n_batches:.4f} elapsed {elapsed:.0f}s",
                    flush=True,
                )

        val_cer = evaluate(model, val_loader, vocab, device)
        print(f"epoch {epoch} done: train_loss={running_loss / n_batches:.4f} val_CER={val_cer:.4f}", flush=True)

        torch.save(
            {"model_state": model.state_dict(), "vocab_size": vocab.size, "epoch": epoch, "val_cer": val_cer},
            CKPT_DIR / "latest.pt",
        )
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(
                {"model_state": model.state_dict(), "vocab_size": vocab.size, "epoch": epoch, "val_cer": val_cer},
                CKPT_DIR / "best.pt",
            )
            print(f"  new best (val_CER={val_cer:.4f}), saved best.pt", flush=True)


if __name__ == "__main__":
    main()
