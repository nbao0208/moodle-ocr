import torch
import os

def build_vocab_from_annotations(annotations_dir):
    chars = set()
    for filename in os.listdir(annotations_dir):
        if not filename.endswith(".txt"):
            continue
        with open(os.path.join(annotations_dir, filename), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "\t" not in line:
                    continue
                _, label = line.split("\t", 1)
                chars.update(label)
    # Sắp xếp để đảm bảo reproducible
    vocab = ["<BLANK>"] + sorted(chars)
    return vocab

def load_model_crnn(model_path, device, img_h, nc, nclass, nh):
    from src.models.CRNN import CRNN  
    model = CRNN(img_h=img_h, nc=nc, nclass=nclass, nh=nh)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model
