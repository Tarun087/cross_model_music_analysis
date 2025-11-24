import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))



import pandas as pd
from pathlib import Path
from config import RAW_DIR, META_FILE

def generate_metadata():
    rows = []
    label_map = {"keys": 0, "drums": 1}  # consistent class IDs
    
    for label in ["keys", "drums"]:
        folder = RAW_DIR / label
        if not folder.exists():
            print(f"[WARN] Folder doesn't exist: {folder}")
            continue
        
        for fname in os.listdir(folder):
            if fname.lower().endswith((".mp3", ".wav", ".flac", ".m4a", ".ogg")):
                file_path = folder / fname
                rows.append({
                    "file_path": str(file_path),
                    "label": label,
                    "class_id": label_map[label],
                    "filename": fname
                })
    
    df = pd.DataFrame(rows)
    
    # Save metadata.csv
    META_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(META_FILE, index=False)
    
    print(f"[+] Metadata generated: {META_FILE}")
    print(df.head())
    print(f"[+] Total files: {len(df)}")

if __name__ == "__main__":
    generate_metadata()
