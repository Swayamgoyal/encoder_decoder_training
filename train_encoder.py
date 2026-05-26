"""
train_encoder.py — DistilBERT Fine-Tuning for MOOC Dropout Prediction
=====================================================================
Fine-tunes DistilBertForSequenceClassification on the preprocessed
natural-language sentences. Handles class-weighted loss, evaluation
with F1/ROC-AUC, and saves the best model checkpoint.

Designed for SLURM GPU clusters — use the companion slurm_train.sh.

Usage:
    python train_encoder.py \
        --data_dir processed_data \
        --output_dir checkpoints/encoder \
        --epochs 5 \
        --batch_size 32 \
        --lr 2e-5 \
        --use_class_weights
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for SLURM
import matplotlib.pyplot as plt
import seaborn as sns


# ──────────────────────────────────────────────────────────────────────
#  1.  WEIGHTED TRAINER (handles class imbalance)
# ──────────────────────────────────────────────────────────────────────
class WeightedTrainer(Trainer):
    """
    Custom Trainer that applies inverse-frequency class weights to the
    CrossEntropy loss. This is the alternative to undersampling.
    """

    def __init__(self, class_weights: torch.Tensor = None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
            loss_fn = nn.CrossEntropyLoss(weight=weight)
        else:
            loss_fn = nn.CrossEntropyLoss()

        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ──────────────────────────────────────────────────────────────────────
#  2.  METRICS FUNCTION
# ──────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    """Compute accuracy, F1, precision, recall, and ROC-AUC."""
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )

    # ROC-AUC uses probability of the positive class (dropout=1)
    try:
        roc_auc = roc_auc_score(labels, probs[:, 1])
    except ValueError:
        roc_auc = 0.0  # edge case: single class in batch

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "roc_auc": roc_auc,
    }


# ──────────────────────────────────────────────────────────────────────
#  3.  CONFUSION MATRIX PLOT
# ──────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, output_dir):
    """Save a publication-quality confusion matrix as PNG."""
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Retained (0)", "Dropout (1)"],
        yticklabels=["Retained (0)", "Dropout (1)"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix — DistilBERT Encoder")
    plt.tight_layout()

    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] Saved confusion matrix → {path}")


# ──────────────────────────────────────────────────────────────────────
#  4.  MAIN TRAINING LOOP
# ──────────────────────────────────────────────────────────────────────
def main(args):
    print("=" * 60)
    print("  MOOC Dropout — DistilBERT Encoder Training")
    print("=" * 60)

    # ── Detect device ────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpus = torch.cuda.device_count()
    print(f"\n[INFO] Device: {device}  |  GPUs available: {n_gpus}")
    if device == "cuda":
        for i in range(n_gpus):
            print(f"       GPU {i}: {torch.cuda.get_device_name(i)}")

    # ── Load preprocessed data ───────────────────────────────────────
    print(f"\n[1/5] Loading tokenised dataset from {args.data_dir} ...")
    dataset = load_from_disk(args.data_dir)
    print(f"       Train: {len(dataset['train'])}  |  Val: {len(dataset['val'])}  |  Test: {len(dataset['test'])}")

    # ── Load class weights ───────────────────────────────────────────
    class_weights_tensor = None
    if args.use_class_weights:
        weights_path = os.path.join(args.data_dir, "class_weights.json")
        if os.path.exists(weights_path):
            with open(weights_path) as f:
                w = json.load(f)
            class_weights_tensor = torch.tensor(
                [w["0"], w["1"]], dtype=torch.float32
            )
            print(f"[INFO] Using class weights: {class_weights_tensor.tolist()}")
        else:
            print(f"[WARN] --use_class_weights was set but {weights_path} not found. "
                  f"Using uniform weights.")

    # ── Load model ───────────────────────────────────────────────────
    print(f"\n[2/5] Loading DistilBertForSequenceClassification ...")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=2,
        problem_type="single_label_classification",
    )
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"       Total params:     {total_params:>12,}")
    print(f"       Trainable params: {trainable_params:>12,}")

    # ── Training arguments ───────────────────────────────────────────
    print(f"\n[3/5] Configuring training ...")
    total_steps = (len(dataset["train"]) // args.batch_size) * args.epochs
    warmup_steps = int(0.1 * total_steps)  # 10% warmup

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,  # Larger for eval
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        optim="adamw_torch",

        # Evaluation & saving
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,

        # Logging
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=100,
        report_to="none",  # Change to "wandb" if you want W&B

        # Performance
        fp16=torch.cuda.is_available(),  # Mixed precision on GPU
        dataloader_num_workers=4,
        gradient_accumulation_steps=args.grad_accum,

        # Reproducibility
        seed=42,
    )

    print(f"       Epochs:           {args.epochs}")
    print(f"       Batch size:       {args.batch_size}")
    print(f"       Grad accum:       {args.grad_accum}")
    print(f"       Effective batch:  {args.batch_size * args.grad_accum}")
    print(f"       Learning rate:    {args.lr}")
    print(f"       Warmup steps:     {warmup_steps}")
    print(f"       Total steps:      {total_steps}")
    print(f"       FP16:             {training_args.fp16}")

    # ── Trainer ──────────────────────────────────────────────────────
    print(f"\n[4/5] Starting training ...")
    TrainerClass = WeightedTrainer if class_weights_tensor is not None else Trainer
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["val"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    if class_weights_tensor is not None:
        trainer_kwargs["class_weights"] = class_weights_tensor

    trainer = TrainerClass(**trainer_kwargs)
    trainer.train()

    # ── Save best model ──────────────────────────────────────────────
    best_dir = os.path.join(args.output_dir, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"\n✅  Best model saved → {best_dir}/")

    # ── Final evaluation on TEST set ─────────────────────────────────
    print(f"\n[5/5] Evaluating on held-out test set ...")
    test_results = trainer.evaluate(dataset["test"])

    # Pretty print
    print("\n" + "─" * 50)
    print("  TEST SET RESULTS")
    print("─" * 50)
    for k, v in test_results.items():
        name = k.replace("eval_", "").capitalize()
        if isinstance(v, float):
            print(f"  {name:<20} {v:.4f}")
        else:
            print(f"  {name:<20} {v}")

    # Full classification report
    test_preds = trainer.predict(dataset["test"])
    preds = np.argmax(test_preds.predictions, axis=-1)
    labels = test_preds.label_ids

    print("\n" + "─" * 50)
    print("  CLASSIFICATION REPORT")
    print("─" * 50)
    print(classification_report(
        labels, preds,
        target_names=["Retained (0)", "Dropout (1)"]
    ))

    # Confusion matrix
    plot_confusion_matrix(labels, preds, args.output_dir)

    # Save test results to JSON
    results_path = os.path.join(args.output_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(
            {k: float(v) if isinstance(v, (float, np.floating)) else v
             for k, v in test_results.items()},
            f, indent=2,
        )
    print(f"[INFO] Saved test results → {results_path}")

    print("\n🎉 Training complete!\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for MOOC dropout prediction"
    )
    parser.add_argument("--data_dir", type=str, default="processed_data",
                        help="Path to the preprocessed HF dataset directory")
    parser.add_argument("--output_dir", type=str, default="checkpoints/encoder",
                        help="Where to save model checkpoints")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of training epochs (default: 5)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Per-device batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="Learning rate (default: 2e-5)")
    parser.add_argument("--grad_accum", type=int, default=1,
                        help="Gradient accumulation steps (default: 1)")
    parser.add_argument("--use_class_weights", action="store_true",
                        help="Use inverse-frequency class weights in loss")
    main(parser.parse_args())
