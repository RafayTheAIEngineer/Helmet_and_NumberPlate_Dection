import os
import yaml
import torch
from ultralytics import YOLO

# --- 1. CONFIGURATION ---
dataset_dir = os.path.abspath('dataset_ready')
yaml_path = os.path.join(dataset_dir, 'data.yaml')

def fix_yaml_paths(yaml_file, base_dir):
    """Roboflow ki data.yaml ke relative paths ko exact system path par set karta hai."""
    if not os.path.exists(yaml_file):
        raise FileNotFoundError(f"Error: '{yaml_file}' nahi mili! Check karein files 'dataset_ready' ke andar hain.")
    
    with open(yaml_file, 'r') as f:
        data = yaml.safe_load(f)
    
    data['path'] = base_dir
    data['train'] = 'train/images'
    data['val'] = 'valid/images'
    if os.path.exists(os.path.join(base_dir, 'test')):
        data['test'] = 'test/images'
        
    with open(yaml_file, 'w') as f:
        yaml.dump(data, f, sort_keys=False)
    
    print(f"Dataset verified! Classes ({data.get('nc')}): {data.get('names')}")

if __name__ == '__main__':
    # Step 1: data.yaml paths verify aur fix karein
    fix_yaml_paths(yaml_path, dataset_dir)
    
    # Step 2: Hardware automatically detect karein (GPU ho to 0, warna CPU)
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Training Device Selected: {device}")
    
    # Step 3: Base Model Load karein
    model = YOLO('yolov8n.pt')
    
    # Step 4: Model Train karein
    # NOTE: Mac CPU par sirf pipeline test karne ke liye epochs=1 aur fraction=0.05 rakhein.
    # Asli FYP training (Google Colab GPU par) ke liye epochs=50 aur fraction=1.0 kar dein.
    model.train(
        data=yaml_path,
        epochs=1,              # Test ke liye 1 rakha hai; full training ke liye 50 karein
        fraction=0.05,         # Test ke liye 5% data; full training ke liye 1.0 karein
        imgsz=640,
        batch=16,
        device=device,
        name='train',
        exist_ok=True          # Har baar 'runs/detect/train/weights/best.pt' mein hi save hoga
    )