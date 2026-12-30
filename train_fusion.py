"""Train the frozen DistilBERT + ByT5 fusion classifier and save its checkpoint."""

import argparse
import os
import random

import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer, ByT5Tokenizer, T5EncoderModel


class FusionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2240, 512)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 128)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.2)
        self.out = nn.Linear(128, 2)

    def forward(self, features):
        features = self.drop1(self.relu1(self.fc1(features)))
        features = self.drop2(self.relu2(self.fc2(features)))
        return self.out(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Training examples to use; use 0 for the full training split (default: all).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    if args.max_samples < 0 or args.batch_size < 1 or args.epochs < 1:
        parser.error("max-samples must be non-negative; batch-size and epochs must be positive")

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}; loading clickbait training data...", flush=True)

    dataset = load_dataset("christinacdl/clickbait_detection_dataset")
    train_data = dataset["train"]
    if args.max_samples and args.max_samples < len(train_data):
        train_data = train_data.shuffle(seed=42).select(range(args.max_samples))
    validation_data = dataset["validation"]
    print(
        f"Extracting features for {len(train_data):,} training and "
        f"{len(validation_data):,} validation examples...",
        flush=True,
    )

    distil_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    distil_encoder = AutoModel.from_pretrained("distilbert-base-uncased").to(device).eval()
    byt5_tokenizer = ByT5Tokenizer.from_pretrained("google/byt5-small")
    byt5_encoder = T5EncoderModel.from_pretrained("google/byt5-small").to(device).eval()

    def extract_features(data, split_name):
        feature_batches = []
        labels = []
        for start in range(0, len(data), args.batch_size):
            batch = data[start : start + args.batch_size]
            with torch.inference_mode():
                distil_inputs = distil_tokenizer(
                    batch["text"],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                byt5_inputs = byt5_tokenizer(
                    batch["text"],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                semantic = distil_encoder(**distil_inputs).last_hidden_state[:, 0, :]
                byt5_hidden = byt5_encoder(**byt5_inputs).last_hidden_state
                mask = byt5_inputs["attention_mask"].unsqueeze(-1).to(byt5_hidden.dtype)
                character = (byt5_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                feature_batches.append(torch.cat([semantic, character], dim=1).cpu())
            labels.extend(batch["label"])
            if start % (args.batch_size * 25) == 0:
                print(
                    f"{split_name}: {min(start + args.batch_size, len(data)):,}/{len(data):,}",
                    flush=True,
                )

        features = torch.cat(feature_batches).float()
        targets = torch.tensor(labels).long()
        if features.shape[1] != 2240 or not torch.isfinite(features).all():
            raise ValueError(f"Invalid {split_name} features: shape={tuple(features.shape)}")
        return features, targets

    features, targets = extract_features(train_data, "Train")
    validation_features, validation_targets = extract_features(validation_data, "Validation")

    loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    validation_loader = DataLoader(
        TensorDataset(validation_features, validation_targets),
        batch_size=256,
    )
    model = FusionClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_score = (-1.0, -1.0)
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_features)
            loss = criterion(logits, batch_targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == batch_targets).sum().item()
            total += batch_targets.size(0)
        train_accuracy = correct / total

        model.eval()
        true_positive = false_positive = false_negative = validation_correct = validation_total = 0
        with torch.inference_mode():
            for batch_features, batch_targets in validation_loader:
                logits = model(batch_features.to(device))
                predictions = logits.argmax(dim=1).cpu()
                validation_correct += (predictions == batch_targets).sum().item()
                validation_total += batch_targets.size(0)
                true_positive += ((predictions == 1) & (batch_targets == 1)).sum().item()
                false_positive += ((predictions == 1) & (batch_targets == 0)).sum().item()
                false_negative += ((predictions == 0) & (batch_targets == 1)).sum().item()

        validation_accuracy = validation_correct / validation_total
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        validation_f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        score = (validation_f1, validation_accuracy)
        if score > best_score:
            best_score = score
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"loss={total_loss:.3f}, train_accuracy={100 * train_accuracy:.2f}%, "
            f"validation_accuracy={100 * validation_accuracy:.2f}%, "
            f"validation_f1={100 * validation_f1:.2f}%",
            flush=True,
        )

    checkpoint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fusion_model.pth")
    torch.save(best_state, checkpoint_path)

    # Ensure the saved weights match the architecture loaded by the Flask app.
    restored = FusionClassifier()
    restored.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    restored.eval()
    print(f"Fusion checkpoint ready: {checkpoint_path}", flush=True)


if __name__ == "__main__":
    main()