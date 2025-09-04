import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from transformers import ViTModel, ViTFeatureExtractor

from models.vit_model import ViTEncoder
from models.bert_model import BERTEncoder
from models.fusion_model import FusionClassifier
from data.dataloader import MultimodalDataset

# === Ensure folders exist ===
os.makedirs("plots", exist_ok=True)
os.makedirs("plots/attention_maps", exist_ok=True)
os.makedirs("results", exist_ok=True)

# === Plot 1: Accuracy vs. Byzantine Ratio ===
def plot_byzantine_accuracy(csv_path='results/byzantine_accuracy.csv'):
    ratios, accuracies = [], []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ratios.append(float(row['ByzantineRatio']) * 100)
            accuracies.append(float(row['Accuracy']))

    plt.figure()
    plt.plot(ratios, accuracies, marker='o', label='Ours (ViT+BERT+Robust)')
    plt.xlabel("Byzantine Client Ratio (%)")
    plt.ylabel("Accuracy (%)")
    plt.title("Robustness to Byzantine Clients")
    plt.grid(True)
    plt.legend()
    plt.savefig("plots/accuracy_vs_byzantine.png")
    print("✅ Saved: accuracy_vs_byzantine.png")

# === Plot 2: Modality Ablation ===
def plot_modality_ablation():
    full_model_acc = None
    vit_acc = None
    bert_acc = None

    with open("results/modality_ablation.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Model"] == "ViT Only":
                vit_acc = float(row["Accuracy"])
            elif row["Model"] == "BERT Only":
                bert_acc = float(row["Accuracy"])

    with open("results/final_accuracy.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Model"] == "ViT+BERT+Fusion":
                full_model_acc = float(row["Accuracy"])

    modalities = ['Full (ViT+BERT)', 'ViT Only', 'BERT Only']
    accuracies = [full_model_acc, vit_acc, bert_acc]

    plt.figure()
    plt.bar(modalities, accuracies, color=['green', 'blue', 'orange'])
    plt.ylabel("Accuracy (%)")
    plt.title("Modality Ablation Study")
    plt.savefig("plots/modality_ablation.png")
    print("✅ Saved: modality_ablation.png")

# === Plot 3: Prediction Distribution ===
def plot_prediction_distribution(preds, labels):
    plt.figure()
    plt.hist(preds, bins=7, alpha=0.6, label='Predicted')
    plt.hist(labels, bins=7, alpha=0.6, label='True')
    plt.xlabel("Class Label")
    plt.ylabel("Frequency")
    plt.title("Prediction Distribution Across Classes")
    plt.legend()
    plt.savefig("plots/prediction_distribution.png")
    print("✅ Saved: prediction_distribution.png")

# === Plot 4: t-SNE Embeddings ===
def plot_tsne(embeddings, labels):
    tsne = TSNE(n_components=2, random_state=42)
    reduced = tsne.fit_transform(np.array(embeddings))

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=reduced[:,0], y=reduced[:,1], hue=labels, palette='tab10')
    plt.title("t-SNE of Fused Multimodal Embeddings")
    plt.savefig("plots/tsne_embeddings.png")
    print("✅ Saved: tsne_embeddings.png")

# === Plot 5: ViT Attention Map ===
def plot_attention_map(image_path="data/HAM10000/ISIC_0034321.jpg"):
    image = Image.open(image_path).convert("RGB")
    extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")
    inputs = extractor(images=image, return_tensors="pt")
    model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k", output_attentions=True)

    with torch.no_grad():
        outputs = model(**inputs)
        attn = outputs.attentions[-1][0, :, 0, 1:].mean(0).reshape(14, 14)

    plt.figure()
    plt.imshow(attn.numpy(), cmap='hot')
    plt.title("ViT Attention Map (Client 1)")
    plt.axis('off')
    plt.savefig("plots/attention_maps/client_1.png")
    print("✅ Saved: attention_maps/client_1.png")

# === Plot 6: Confusion Matrix ===
def plot_confusion_matrix(preds, labels):
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues', xticks_rotation=45)
    plt.title("Confusion Matrix")
    plt.savefig("plots/confusion_matrix.png")
    print("✅ Saved: confusion_matrix.png")

# === Plot 7: Log Classification Report ===
def log_classification_report(preds, labels, output_path="results/classification_report.txt"):
    report = classification_report(labels, preds, digits=3, target_names=[
        "Melanoma", "Nevus", "BCC", "AKIEC", "Dermatofibroma", "Vascular", "Seborrheic Keratosis"
    ])
    print("📋 Classification Report:\n", report)

    with open(output_path, "w") as f:
        f.write(report)
    print(f"✅ Saved: {output_path}")

# === Final Evaluation ===
def evaluate_final_model():
    dataset = MultimodalDataset(
        image_dir='data/HAM10000',
        text_file='data/paired_data.tsv'
    )
    test_loader = DataLoader(dataset, batch_size=32)

    vit = ViTEncoder().cuda()
    bert = BERTEncoder().cuda()
    fusion = FusionClassifier().cuda()

    vit.load_state_dict(torch.load('checkpoints/vit_final.pt'))
    bert.load_state_dict(torch.load('checkpoints/bert_final.pt'))
    fusion.load_state_dict(torch.load('checkpoints/fusion_final.pt'))

    vit.eval()
    bert.eval()
    fusion.eval()

    all_preds, all_labels, all_embeddings = [], [], []

    with torch.no_grad():
        for image, input_ids, attention_mask, label in test_loader:
            image = image.cuda()
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()
            label = label.cuda()

            image_feat = vit(image)
            text_feat = bert(input_ids, attention_mask)
            logits = fusion(image_feat, text_feat)

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_embeddings.extend(torch.cat((image_feat, text_feat), dim=1).cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"✅ Final Accuracy: {acc:.2f}")

    with open("results/final_accuracy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Accuracy"])
        writer.writerow(["ViT+BERT+Fusion", acc])

    plot_prediction_distribution(all_preds, all_labels)
    plot_tsne(all_embeddings, all_labels)
    plot_confusion_matrix(all_preds, all_labels)
    log_classification_report(all_preds, all_labels)

# === Run Everything ===
if __name__ == "__main__":
    plot_byzantine_accuracy()
    plot_modality_ablation()
    evaluate_final_model()
    plot_attention_map()