import torch
from models.vit_model import ViTEncoder
from torch.utils.data import DataLoader
from data.dataloader import MultimodalDataset
from sklearn.metrics import accuracy_score
import torch.nn as nn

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

# Model
model = ViTEncoder()
classifier = nn.Linear(768, 7)
model.cuda()
classifier.cuda()

optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=LR)
criterion = nn.CrossEntropyLoss()

# Training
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

# Evaluation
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

acc = accuracy_score(all_labels, all_preds)
print(f"✅ ViT-only Accuracy: {acc:.2f}")