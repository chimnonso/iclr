import torch
import torch.nn as nn

def local_train(vit_model, bert_model, fusion_model, dataloader, epochs=3, lr=1e-4):
    vit_model.train()
    bert_model.train()
    fusion_model.train()

    vit_model.cuda()
    bert_model.cuda()
    fusion_model.cuda()

    optimizer = torch.optim.Adam(list(vit_model.parameters()) +
                                 list(bert_model.parameters()) +
                                 list(fusion_model.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for image, input_ids, attention_mask, label in dataloader:
            image = image.cuda()
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()
            label = label.cuda()

            image_feat = vit_model(image)
            text_feat = bert_model(input_ids, attention_mask)
            logits = fusion_model(image_feat, text_feat)

            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return {
        'vit': vit_model.state_dict(),
        'bert': bert_model.state_dict(),
        'fusion': fusion_model.state_dict()
    }