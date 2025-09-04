import torch

def krum_aggregate_multimodal(client_updates):
    """
    Applies Krum aggregation separately to ViT, BERT, and Fusion branches.
    Each client_update is a dict with keys: 'vit', 'bert', 'fusion'
    """
    def krum_branch(updates):
        scores = []
        for i, u_i in enumerate(updates):
            dist = []
            for j, u_j in enumerate(updates):
                if i != j:
                    d = sum(torch.norm(u_i[k] - u_j[k]) for k in u_i)
                    dist.append(d)
            scores.append(sum(sorted(dist)[:len(updates)-2]))
        return updates[scores.index(min(scores))]

    vit_updates = [client['vit'] for client in client_updates]
    bert_updates = [client['bert'] for client in client_updates]
    fusion_updates = [client['fusion'] for client in client_updates]

    return {
        'vit': krum_branch(vit_updates),
        'bert': krum_branch(bert_updates),
        'fusion': krum_branch(fusion_updates)
    }