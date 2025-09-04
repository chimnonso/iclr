import os
import random
import csv

def generate_tsv(image_dir, text_file, output_tsv, num_classes=7):
    """
    Pairs images with synthetic clinical notes and assigns labels.
    Saves output as a TSV file: image_name \t note_text \t label
    """
    # Load image filenames
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg') or f.endswith('.png')]
    random.shuffle(image_files)

    # Load synthetic clinical notes
    with open(text_file, 'r') as f:
        notes = [line.strip() for line in f if line.strip()]
    random.shuffle(notes)

    # Match lengths
    min_len = min(len(image_files), len(notes))
    image_files = image_files[:min_len]
    notes = notes[:min_len]

    # Assign labels (random or round-robin)
    labels = [i % num_classes for i in range(min_len)]

    # Write to TSV
    with open(output_tsv, 'w', newline='') as out_file:
        writer = csv.writer(out_file, delimiter='\t')
        for img, note, label in zip(image_files, notes, labels):
            writer.writerow([img, note, label])

    print(f"✅ Generated {min_len} paired samples in {output_tsv}")