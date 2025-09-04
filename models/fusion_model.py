import torch.nn as nn

class FusionClassifier(nn.Module):
    def __init__(self, image_dim=768, text_dim=768, hidden_dim=512, num_classes=7):
        super().__init__()
        self.fc1 = nn.Linear(image_dim + text_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, image_feat, text_feat):
        fused = torch.cat((image_feat, text_feat), dim=1)
        x = self.relu(self.fc1(fused))
        return self.fc2(x)