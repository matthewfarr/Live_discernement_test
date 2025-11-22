"""
Training script for Modular Addition task
Trains both Transformer and Mamba until grokking (>98% test accuracy)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from models import GPT, MambaLM
from tqdm import tqdm
import argparse


class ModularAdditionDataset(Dataset):
    """
    Modular Addition: a + b = c (mod p)
    Format: [a, b, =, c] where a, b, c in [0, p-1]
    Special tokens: = is token p, padding is p+1
    """

    def __init__(self, p=113, split='train', train_fraction=0.3, seed=42):
        self.p = p
        self.vocab_size = p + 2  # 0 to p-1 (numbers), p (=), p+1 (padding)
        self.eq_token = p

        # Generate all possible pairs
        np.random.seed(seed)
        all_pairs = []
        for a in range(p):
            for b in range(p):
                c = (a + b) % p
                all_pairs.append((a, b, c))

        all_pairs = np.array(all_pairs)
        np.random.shuffle(all_pairs)

        # Split into train/test
        split_idx = int(len(all_pairs) * train_fraction)
        if split == 'train':
            self.pairs = all_pairs[:split_idx]
        else:
            self.pairs = all_pairs[split_idx:]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        a, b, c = self.pairs[idx]

        # Input: [a, b, =]
        # Target: [b, =, c]
        # We shift by 1 for next-token prediction
        input_seq = torch.tensor([a, b, self.eq_token, c], dtype=torch.long)
        target_seq = torch.tensor([b, self.eq_token, c, c], dtype=torch.long)  # Pad last with c

        return input_seq, target_seq


def train_model(model, train_loader, test_loader, device, model_name, epochs=10000, patience=1000):
    """Train a model until it groks (>98% test accuracy)"""

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    criterion = nn.CrossEntropyLoss()

    best_test_acc = 0
    epochs_without_improvement = 0
    history = {'train_loss': [], 'test_loss': [], 'train_acc': [], 'test_acc': []}

    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)

            # We only care about predicting the answer (position 3)
            # But we compute loss on all positions for better gradients
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # Accuracy: check if position 3 (answer) is correct
            preds = logits.argmax(dim=-1)
            train_correct += (preds[:, 3] == targets[:, 3]).sum().item()
            train_total += targets.size(0)

        # Testing
        model.eval()
        test_loss = 0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)

                loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                test_loss += loss.item()

                preds = logits.argmax(dim=-1)
                test_correct += (preds[:, 3] == targets[:, 3]).sum().item()
                test_total += targets.size(0)

        # Metrics
        train_loss /= len(train_loader)
        test_loss /= len(test_loader)
        train_acc = 100 * train_correct / train_total
        test_acc = 100 * test_correct / test_total

        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        # Print progress
        if epoch % 100 == 0 or test_acc > best_test_acc:
            print(f"Epoch {epoch:4d} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | "
                  f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:5.2f}%")

        # Check for improvement
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            epochs_without_improvement = 0

            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'history': history
            }, f'{model_name}_grokked.pt')
        else:
            epochs_without_improvement += 1

        # Early stopping if grokked
        if test_acc >= 98.0:
            print(f"\n🎉 GROKKED at epoch {epoch}! Test Accuracy: {test_acc:.2f}%")
            break

        # Early stopping if stuck
        if epochs_without_improvement >= patience:
            print(f"\n⚠️  No improvement for {patience} epochs. Stopping.")
            print(f"Best test accuracy: {best_test_acc:.2f}%")
            break

    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, choices=['transformer', 'mamba', 'both'], default='both')
    parser.add_argument('--epochs', type=int, default=10000)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--p', type=int, default=113, help='Prime modulus')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create datasets
    print("\nCreating datasets...")
    train_dataset = ModularAdditionDataset(p=args.p, split='train', train_fraction=0.3)
    test_dataset = ModularAdditionDataset(p=args.p, split='test', train_fraction=0.3)

    print(f"Train size: {len(train_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    print(f"Vocab size: {train_dataset.vocab_size}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Train models
    if args.model in ['transformer', 'both']:
        print("\n" + "="*60)
        print("TRANSFORMER")
        print("="*60)
        transformer = GPT(vocab_size=train_dataset.vocab_size, n_ctx=4).to(device)
        print(f"Parameters: {sum(p.numel() for p in transformer.parameters()):,}")
        train_model(transformer, train_loader, test_loader, device, 'transformer', epochs=args.epochs)

    if args.model in ['mamba', 'both']:
        print("\n" + "="*60)
        print("MAMBA")
        print("="*60)
        mamba = MambaLM(vocab_size=train_dataset.vocab_size, n_ctx=4, d_model=128, n_layers=1).to(device)
        print(f"Parameters: {sum(p.numel() for p in mamba.parameters()):,}")
        train_model(mamba, train_loader, test_loader, device, 'mamba', epochs=args.epochs)


if __name__ == '__main__':
    main()
