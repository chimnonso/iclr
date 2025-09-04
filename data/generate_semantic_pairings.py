import os
import random
import csv
import pandas as pd
from templates import note_templates, label_map  # Import your dictionaries

def generate_semantic_tsv(image_dir, metadata_csv, output_tsv):
    df = pd.read_csv(metadata_csv)
    df['image_id'] = df['image_id'].apply(lambda x: x + '.jpg')
    df = df[df['image_id'].isin(os.listdir(image_dir))]

    samples = []
    for _, row in df.iterrows():
        image_name = row['image_id']
        diagnosis = row['dx']
        label = label_map.get(diagnosis, None)
        if label is None or diagnosis not in note_templates:
            continue

        note = random.choice(note_templates[diagnosis]).format(**row.to_dict())
        samples.append((image_name, note, label))

    with open(output_tsv, 'w', newline='') as out_file:
        writer = csv.writer(out_file, delimiter='\t')
        for img, note, label in samples:
            writer.writerow([img, note, label])

    print(f"✅ Generated {len(samples)} semantically aligned samples in {output_tsv}")