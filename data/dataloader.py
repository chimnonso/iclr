import os
import torch
from torchvision import transforms
from PIL import Image
from transformers import AutoTokenizer
from torch.utils.data import Dataset

class MultimodalDataset(Dataset):
    def __init__(self, image_dir, text_file, tokenizer_name='emilyalsentzer/Bio_ClinicalBERT', max_length=256):
        self.image_dir = image_dir
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        # Load paired data: image filename, text, label
        self.samples = []
        with open(text_file, 'r') as f:
            for line in f:
                img_name, text, label = line.strip().split('\t')
                self.samples.append((img_name, text, int(label)))

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, text, label = self.samples[idx]
        image_path = os.path.join(self.image_dir, img_name)
        image = self.transform(Image.open(image_path).convert('RGB'))

        encoding = self.tokenizer(text, padding='max_length', truncation=True,
                                  max_length=self.max_length, return_tensors='pt')
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)

        return image, input_ids, attention_mask, torch.tensor(label)