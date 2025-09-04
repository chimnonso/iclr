import hashlib

def hash_model_state(state_dict):
    flat = ''.join([str(p.flatten().tolist()) for p in state_dict.values()])
    return hashlib.sha256(flat.encode()).hexdigest()

def log_to_blockchain(global_state, round_num):
    vit_hash = hash_model_state(global_state['vit'])
    bert_hash = hash_model_state(global_state['bert'])
    fusion_hash = hash_model_state(global_state['fusion'])

    print(f"[Round {round_num}] Blockchain Log:")
    print(f"  ViT Hash:     {vit_hash}")
    print(f"  BERT Hash:    {bert_hash}")
    print(f"  Fusion Hash:  {fusion_hash}")