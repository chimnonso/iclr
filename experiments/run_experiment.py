import torch
import csv
from models.vit_model import ViTEncoder
from models.bert_model import BERTEncoder
from models.fusion_model import FusionClassifier
from clients.local_train import local_train
from clients.byzantine_attack import inject_byzantine_noise
from server.aggregator import krum_aggregate_multimodal
from server.blockchain_logger import log_to_blockchain
from data.dataloader import MultimodalDataset
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score

# Config
NUM_CLIENTS = 10
ROUNDS = 5
EPOCHS = 3
BATCH_SIZE = 16
byzantine_ratios = [0.0, 0.1, 0.2, 0.3, 0.4]

# Load dataset
dataset = MultimodalDataset(
    image_dir='data/HAM10000',
    text_file='data/paired_data.tsv'
)
client_datasets = random_split(dataset, [len(dataset)//NUM_CLIENTS]*NUM_CLIENTS)

# Prepare CSV logger
with open('results/byzantine_accuracy.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['ByzantineRatio', 'Accuracy'])

    for ratio in byzantine_ratios:
        print(f"\n🔁 Running experiment with Byzantine ratio: {int(ratio*100)}%")

        # Select Byzantine clients
        byzantine_clients = set(torch.randperm(NUM_CLIENTS)[:int(NUM_CLIENTS * ratio)].tolist())

        # Initialize global models
        vit_global = ViTEncoder()
        bert_global = BERTEncoder()
        fusion_global = FusionClassifier()

        for round_num in range(ROUNDS):
            client_updates = []

            for i, client_data in enumerate(client_datasets):
                dataloader = DataLoader(client_data, batch_size=BATCH_SIZE, shuffle=True)
                vit = ViTEncoder()
                bert = BERTEncoder()
                fusion = FusionClassifier()

                vit.load_state_dict(vit_global.state_dict())
                bert.load_state_dict(bert_global.state_dict())
                fusion.load_state_dict(fusion_global.state_dict())

                update = local_train(vit, bert, fusion, dataloader, epochs=EPOCHS)

                if i in byzantine_clients:
                    update = inject_byzantine_noise(update)

                client_updates.append(update)

            # Aggregate
            global_update = krum_aggregate_multimodal(client_updates)

            vit_global.load_state_dict(global_update['vit'])
            bert_global.load_state_dict(global_update['bert'])
            fusion_global.load_state_dict(global_update['fusion'])

            log_to_blockchain(global_update, round_num + 1)

        # Final evaluation
        vit_global.eval()
        bert_global.eval()
        fusion_global.eval()

        all_preds, all_labels = [], []
        test_loader = DataLoader(dataset, batch_size=32)

        with torch.no_grad():
            for image, input_ids, attention_mask, label in test_loader:
                image = image.cuda()
                input_ids = input_ids.cuda()
                attention_mask = attention_mask.cuda()
                label = label.cuda()

                image_feat = vit_global(image)
                text_feat = bert_global(input_ids, attention_mask)
                logits = fusion_global(image_feat, text_feat)

                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(label.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        print(f"✅ Accuracy @ {int(ratio*100)}% Byzantine: {acc:.2f}")
        writer.writerow([ratio, acc])