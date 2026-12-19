import os
import glob
import pydicom
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from tqdm import tqdm

DATA_DIR = "data/raw"

# 1. Load frozen ResNet50 as a deep feature extractor (outputs 2048 features)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet.fc = nn.Identity()
resnet = resnet.to(device).eval()

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def extract_study_embedding(study_folder):
    dcm_files = sorted(glob.glob(os.path.join(study_folder, "**", "*.dcm"), recursive=True))
    if not dcm_files:
        return None
    
    # Sample up to 16 middle slices per MRI study
    mid = len(dcm_files) // 2
    selected = dcm_files[max(0, mid - 8): min(len(dcm_files), mid + 8)]
    
    slice_tensors = []
    for f in selected:
        ds = pydicom.dcmread(f)
        img = ds.pixel_array.astype(np.float32)
        img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        slice_tensors.append(preprocess(img))
        
    batch = torch.stack(slice_tensors).to(device)
    with torch.no_grad():
        embeddings = resnet(batch)
    return embeddings.max(dim=0)[0].cpu().numpy()

# 2. Find the ScopeMRI annotations CSV and map study_uid folders
csv_files = glob.glob(os.path.join(DATA_DIR, "**", "*annotations*.csv"), recursive=True)
if not csv_files:
    csv_files = glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)
meta_df = pd.read_csv(csv_files[0])
print(f"Loaded labels from: {csv_files[0]}")
print(f"CSV Columns found: {list(meta_df.columns)}")

# Map every study_uid folder path inside data/raw/case_id/study_uid
study_folder_map = {}
for root, dirs, _ in os.walk(DATA_DIR):
    for d in dirs:
        study_folder_map[d] = os.path.join(root, d)

# Automatically detect study_uid column and binary label columns
id_col = "study_uid" if "study_uid" in meta_df.columns else meta_df.columns[0]
label_cols = [c for c in meta_df.columns if c != id_col and set(meta_df[c].dropna().unique()).issubset({0, 1})]
print(f"Using ID column: '{id_col}' | Detected label columns: {label_cols}")

rows = []
for _, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc="Extracting MRI Features"):
    uid = str(row[id_col]).strip()
    if uid in study_folder_map:
        emb = extract_study_embedding(study_folder_map[uid])
        if emb is not None:
            record = {"study_id": uid}
            for col in label_cols:
                record[col] = int(row[col])
            for i, val in enumerate(emb):
                record[f"feat_{i}"] = val
            rows.append(record)

out_df = pd.DataFrame(rows)
os.makedirs("data/processed", exist_ok=True)
out_df.to_csv("data/processed/scopemri_features.csv", index=False)
print(f"Saved {len(out_df)} studies to data/processed/scopemri_features.csv")
