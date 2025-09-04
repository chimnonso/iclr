import torch
import csv
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import torch.nn as nn

from models.vit_model import ViTEncoder
from models.bert_model import BERTEncoder
from data.dataloader import MultimodalDataset

# Config
EPOCHS = 3
BATCH_SIZE = 32
LR = 1e-4

# Dataset
dataset = MultimodalDataset(
    image_dir='data/HAM10000',
    text_file='data/paired_data.tsv'
)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

def train_vit_only():
    model = ViTEncoder().cuda()
    classifier = nn.Linear(768, 7).cuda()
    optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=LR)
    criterion = nn.CrossEntropyLoss()

    model.train()
    classifier.train()
    for _ in range(EPOCHS):
        for image, _, _, label in loader:
            image, label = image.cuda(), label.cuda()
            feat = model(image)
            logits = classifier(feat)
            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    classifier.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for image, _, _, label in loader:
            image, label = image.cuda(), label.cuda()
            feat = model(image)
            logits = classifier(feat)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    return accuracy_score(all_labels, all_preds)

def train_bert_only():
    model = BERTEncoder().cuda()
    classifier = nn.Linear(768, 7).cuda()
    optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=LR)
    criterion = nn.CrossEntropyLoss()

    model.train()
    classifier.train()
    for _ in range(EPOCHS):
        for _, input_ids, attention_mask, label in loader:
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()
            label = label.cuda()
            feat = model(input_ids, attention_mask)
            logits = classifier(feat)
            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    classifier.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for _, input_ids, attention_mask, label in loader:
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()
            label = label.cuda()
            feat = model(input_ids, attention_mask)
            logits = classifier(feat)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    return accuracy_score(all_labels, all_preds)

# Run both and log
vit_acc = train_vit_only()
bert_acc = train_bert_only()

with open("results/modality_ablation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "Accuracy"])
    writer.writerow(["ViT Only", vit_acc])
    writer.writerow(["BERT Only", bert_acc])

print(f"✅ ViT-only Accuracy: {vit_acc:.2f}")
print(f"✅ BERT-only Accuracy: {bert_acc:.2f}")