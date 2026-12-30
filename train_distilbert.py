"""Fine-tune the local DistilBERT clickbait classifier on CUDA."""

import argparse
import os
import random
import tempfile

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

MODEL_OUTPUT_DIR = os.path.join("models", "distilbert")
DATASET_NAME = "christinacdl/clickbait_detection_dataset"
MAX_LENGTH = 128


def prepare_split(split, tokenizer):
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    tokenized = split.map(
        tokenize_batch,
        batched=True,
        remove_columns=[column for column in split.column_names if column != "label"],
    )
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"],
    )
    return tokenized


def evaluate(model, loader, device):
    model.eval()
    total = correct = true_positive = false_positive = false_negative = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**batch).logits
            predictions = logits.argmax(dim=1)
            labels = batch["labels"]
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            true_positive += ((predictions == 1) & (labels == 1)).sum().item()
            false_positive += ((predictions == 1) & (labels == 0)).sum().item()
            false_negative += ((predictions == 0) & (labels == 1)).sum().item()

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return correct / total, f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("epochs, batch-size, and gradient-accumulation-steps must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run; refusing to train on CPU.")

    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    print(
        f"Training on {torch.cuda.get_device_name(device)}; "
        f"CUDA {torch.version.cuda}; dataset={DATASET_NAME}",
        flush=True,
    )

    dataset = load_dataset(DATASET_NAME)
    if not {"train", "validation", "test"}.issubset(dataset.keys()):
        raise ValueError(f"Expected train/validation/test splits, got {list(dataset.keys())}")
    if not os.path.isfile(os.path.join(MODEL_OUTPUT_DIR, "config.json")):
        raise FileNotFoundError(f"No local DistilBERT model found in {MODEL_OUTPUT_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_OUTPUT_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_OUTPUT_DIR,
        local_files_only=True,
    ).to(device)
    model.train()
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("Not all model parameters were placed on CUDA.")

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_data = prepare_split(dataset["train"], tokenizer)
    validation_data = prepare_split(dataset["validation"], tokenizer)
    test_data = prepare_split(dataset["test"], tokenizer)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(42),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        collate_fn=collator,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler()
    best_score = (-1.0, -1.0)
    best_state = None
    observed_gpu_batches = 0

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            if batch["input_ids"].device.type != "cuda":
                raise RuntimeError("Training batch was not placed on CUDA.")

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(**batch).loss
            scaler.scale(loss / args.gradient_accumulation_steps).backward()
            observed_gpu_batches += 1

            last_batch = step + 1 == len(train_loader)
            accumulation_boundary = (step + 1) % args.gradient_accumulation_steps == 0
            if accumulation_boundary or last_batch:
                remainder = (step + 1) % args.gradient_accumulation_steps
                if last_batch and remainder:
                    correction = args.gradient_accumulation_steps / remainder
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if step == 0 or (step + 1) % 1000 == 0 or last_batch:
                print(
                    f"Epoch {epoch + 1}/{args.epochs}: "
                    f"batch {step + 1}/{len(train_loader)}, loss={loss.item():.4f}",
                    flush=True,
                )

        validation_accuracy, validation_f1 = evaluate(model, validation_loader, device)
        score = (validation_f1, validation_accuracy)
        print(
            f"Validation epoch {epoch + 1}: accuracy={validation_accuracy:.4f}, "
            f"F1={validation_f1:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None or observed_gpu_batches == 0:
        raise RuntimeError("Training did not complete any GPU batches.")

    model.load_state_dict(best_state)
    test_accuracy, test_f1 = evaluate(model, test_loader, device)
    print(
        f"Test: accuracy={test_accuracy:.4f}, F1={test_f1:.4f}; "
        f"best_validation_f1={best_score[0]:.4f}",
        flush=True,
    )

    output_dir = os.path.abspath(MODEL_OUTPUT_DIR)
    with tempfile.TemporaryDirectory(prefix=".distilbert-training-", dir=output_dir) as temp_dir:
        model.save_pretrained(temp_dir, safe_serialization=True)
        tokenizer.save_pretrained(temp_dir)
        staged_weights = os.path.join(temp_dir, "model.safetensors")
        if not os.path.isfile(staged_weights):
            raise FileNotFoundError(f"Training output missing {staged_weights}")
        os.replace(staged_weights, os.path.join(output_dir, "model.safetensors"))

    print(
        f"Saved validated GPU fine-tuning to {output_dir}; "
        f"GPU training batches={observed_gpu_batches}; "
        f"peak_allocated_memory={torch.cuda.max_memory_allocated(device) / 1024**2:.0f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
