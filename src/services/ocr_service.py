import torch
from PIL import Image
import io
from torchvision import transforms
import json

def predict_single_image_by_crnn_model(vocab_path, model_path, img, img_h=32, img_w=320):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.utils.model_load import load_model_crnn, build_vocab_from_annotations
    from src.utils.encoder_load import LabelEncoder
    
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
        
    model = load_model_crnn(model_path, device, img_h, nc=1, nclass=len(vocab), nh=256)
    label_encoder = LabelEncoder(vocab)
    
    transform = transforms.Compose([
        transforms.Resize((img_h, img_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    img = transform(img).unsqueeze(0).to(device)  # (1, 1, H, W)

    with torch.no_grad():
        output = model(img)  # (T, 1, nclass)
        output = output.log_softmax(2)
        output = output.squeeze(1)  # (T, nclass)

    pred = output.argmax(1).cpu().numpy()  # (T,)
    decoded = []
    prev = -1  
    for idx in pred:
        if idx != 0 and idx != prev:
            decoded.append(label_encoder.idx_to_char[idx])
        prev = idx
    return ''.join(decoded)