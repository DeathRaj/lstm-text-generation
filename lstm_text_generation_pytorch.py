"""
Interview Task: Generative AI with LSTM - Text Generation
Author: Raj Modi

This script trains a word-level LSTM text generator on Shakespeare's Complete Works
from Project Gutenberg and generates new text from different seed inputs.

Main steps:
1. Download/load dataset
2. Clean text: lowercase + remove punctuation
3. Tokenize text into words
4. Build input-output pairs using a sliding window
5. Train an Embedding + LSTM + Dense/Linear output model
6. Generate text iteratively from seed text

Run example:
    python lstm_text_generation_pytorch.py --epochs 10 --max_tokens 200000

Quick test example:
    python lstm_text_generation_pytorch.py --epochs 1 --max_tokens 20000 --max_vocab 3000
"""

import argparse
import json
import math
import os
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split


DATA_URL = "https://www.gutenberg.org/files/100/100-0.txt"
DEFAULT_DATA_PATH = "shakespeare_complete_works.txt"
SPECIAL_TOKENS = ["<pad>", "<unk>"]


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_dataset(url: str, output_path: str) -> str:
    """Download the dataset if it is not already available locally."""
    output_file = Path(output_path)
    if output_file.exists() and output_file.stat().st_size > 0:
        print(f"Dataset already exists: {output_path}")
        return output_path

    print(f"Downloading dataset from: {url}")
    urllib.request.urlretrieve(url, output_path)
    print(f"Saved dataset to: {output_path}")
    return output_path


def load_text(path: str) -> str:
    """Read the text file."""
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read()


def remove_gutenberg_header_footer(text: str) -> str:
    """Remove Project Gutenberg header/footer when markers are present."""
    start_match = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.I | re.S)
    end_match = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.I | re.S)

    if start_match:
        text = text[start_match.end():]
    if end_match:
        text = text[:end_match.start()]
    return text


def clean_text(text: str) -> str:
    """
    Convert to lowercase and remove punctuation/special characters.
    Keeps only English letters and spaces for word-level generation.
    """
    text = remove_gutenberg_header_footer(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # remove punctuation, digits, special symbols
    text = re.sub(r"\s+", " ", text).strip() # normalize spaces
    return text


def tokenize(text: str, max_tokens: int | None = None) -> List[str]:
    """Split clean text into word tokens."""
    words = text.split()
    if max_tokens is not None:
        words = words[:max_tokens]
    return words


def build_vocab(words: List[str], max_vocab: int) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build word-to-index and index-to-word dictionaries."""
    counter = Counter(words)
    most_common = counter.most_common(max_vocab - len(SPECIAL_TOKENS))

    word_to_idx = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
    for word, _ in most_common:
        if word not in word_to_idx:
            word_to_idx[word] = len(word_to_idx)

    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    return word_to_idx, idx_to_word


def encode_words(words: List[str], word_to_idx: Dict[str, int]) -> List[int]:
    """Convert words to integer token IDs."""
    unk_idx = word_to_idx["<unk>"]
    return [word_to_idx.get(word, unk_idx) for word in words]


class TextSequenceDataset(Dataset):
    """Creates input-output pairs: input sequence -> next word."""

    def __init__(self, encoded_tokens: List[int], seq_length: int = 40, step: int = 1):
        self.tokens = encoded_tokens
        self.seq_length = seq_length
        self.step = step
        self.num_samples = max(0, (len(self.tokens) - self.seq_length - 1) // self.step)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        start = idx * self.step
        end = start + self.seq_length
        x = torch.tensor(self.tokens[start:end], dtype=torch.long)
        y = torch.tensor(self.tokens[end], dtype=torch.long)
        return x, y


class WordLSTMTextGenerator(nn.Module):
    """Embedding + LSTM + Linear output model for next-word prediction."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        last_output = lstm_out[:, -1, :]
        logits = self.fc(self.dropout(last_output))
        return logits


def evaluate(model: nn.Module, data_loader: DataLoader, criterion, device: torch.device) -> float:
    """Calculate validation loss."""
    model.eval()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item()
            total_batches += 1

    return total_loss / max(total_batches, 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    patience: int,
    checkpoint_path: str,
    device: torch.device,
) -> List[Dict[str, float]]:
    """Train model with early stopping and checkpoint saving."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    no_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_batches = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

        train_loss = running_loss / max(total_batches, 1)
        val_loss = evaluate(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  Saved best checkpoint: {checkpoint_path}")
        else:
            no_improvement += 1
            if no_improvement >= patience:
                print("Early stopping triggered.")
                break

    return history


def clean_seed(seed_text: str) -> List[str]:
    """Clean seed input using the same preprocessing rules as the dataset."""
    seed_text = seed_text.lower()
    seed_text = re.sub(r"[^a-z\s]", " ", seed_text)
    seed_text = re.sub(r"\s+", " ", seed_text).strip()
    return seed_text.split()


def sample_next_word(logits: torch.Tensor, temperature: float = 1.0) -> int:
    """Sample next token from model output using temperature."""
    logits = logits.squeeze(0) / max(temperature, 1e-8)
    probabilities = torch.softmax(logits, dim=-1)
    next_idx = torch.multinomial(probabilities, num_samples=1).item()
    return next_idx


def generate_text(
    model: nn.Module,
    seed_text: str,
    word_to_idx: Dict[str, int],
    idx_to_word: Dict[int, str],
    seq_length: int,
    num_words: int = 60,
    temperature: float = 0.8,
    device: torch.device | str = "cpu",
) -> str:
    """Generate text by repeatedly predicting the next word."""
    model.eval()
    device = torch.device(device)

    seed_words = clean_seed(seed_text)
    generated_words = seed_words.copy()

    # Convert seed to indices; if seed is short, pad on the left.
    current_ids = [word_to_idx.get(word, word_to_idx["<unk>"]) for word in seed_words]
    if len(current_ids) < seq_length:
        current_ids = [word_to_idx["<pad>"]] * (seq_length - len(current_ids)) + current_ids
    else:
        current_ids = current_ids[-seq_length:]

    with torch.no_grad():
        for _ in range(num_words):
            x = torch.tensor([current_ids[-seq_length:]], dtype=torch.long).to(device)
            logits = model(x)
            next_idx = sample_next_word(logits, temperature=temperature)
            next_word = idx_to_word.get(next_idx, "<unk>")

            # Avoid printing special tokens in final text.
            if next_word not in SPECIAL_TOKENS:
                generated_words.append(next_word)
            current_ids.append(next_idx)

    return " ".join(generated_words)


def save_metadata(
    output_dir: str,
    word_to_idx: Dict[str, int],
    idx_to_word: Dict[int, str],
    history: List[Dict[str, float]],
    args,
) -> None:
    """Save tokenizer/vocabulary and training history."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(Path(output_dir) / "word_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(word_to_idx, f, ensure_ascii=False, indent=2)

    with open(Path(output_dir) / "idx_to_word.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in idx_to_word.items()}, f, ensure_ascii=False, indent=2)

    with open(Path(output_dir) / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    with open(Path(output_dir) / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="LSTM Text Generation on Shakespeare Dataset")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--download_url", type=str, default=DATA_URL)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--max_tokens", type=int, default=200000, help="Use fewer tokens for faster training; use 0 for all tokens.")
    parser.add_argument("--max_vocab", type=int, default=10000)
    parser.add_argument("--seq_length", type=int, default=40)
    parser.add_argument("--step", type=int, default=3, help="Sliding window step; larger is faster but less data.")
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--generated_words", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_threads", type=int, default=1, help="CPU threads for PyTorch; 1 is stable on most laptops.")
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    max_tokens = None if args.max_tokens == 0 else args.max_tokens
    checkpoint_path = str(Path(args.output_dir) / "best_lstm_text_generator.pt")

    # 1. Dataset loading and preprocessing
    download_dataset(args.download_url, args.data_path)
    raw_text = load_text(args.data_path)
    cleaned_text = clean_text(raw_text)
    words = tokenize(cleaned_text, max_tokens=max_tokens)

    print(f"Total words used: {len(words):,}")

    # 2. Tokenization and input-output preparation
    word_to_idx, idx_to_word = build_vocab(words, max_vocab=args.max_vocab)
    encoded_tokens = encode_words(words, word_to_idx)
    vocab_size = len(word_to_idx)

    dataset = TextSequenceDataset(encoded_tokens, seq_length=args.seq_length, step=args.step)
    if len(dataset) < 100:
        raise ValueError("Dataset too small. Increase --max_tokens or reduce --seq_length.")

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"Vocabulary size: {vocab_size:,}")
    print(f"Training samples: {train_size:,} | Validation samples: {val_size:,}")

    # 3. Model design
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = WordLSTMTextGenerator(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    print(model)

    # 4. Model training with early stopping/checkpoint
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    # Load best checkpoint before generating text
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # 5. Text generation from seed sequences
    seeds = [
        "to be or not to be",
        "shall i compare thee",
        "all the world is a stage",
    ]

    sample_output_path = Path(args.output_dir) / "generated_samples.txt"
    with open(sample_output_path, "w", encoding="utf-8") as f:
        for seed in seeds:
            generated = generate_text(
                model=model,
                seed_text=seed,
                word_to_idx=word_to_idx,
                idx_to_word=idx_to_word,
                seq_length=args.seq_length,
                num_words=args.generated_words,
                temperature=args.temperature,
                device=device,
            )
            print("\nSeed:", seed)
            print("Generated:", generated)
            f.write(f"Seed: {seed}\nGenerated: {generated}\n\n")

    save_metadata(args.output_dir, word_to_idx, idx_to_word, history, args)
    print(f"\nGenerated samples saved to: {sample_output_path}")
    print(f"Best model saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
