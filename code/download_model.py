import os

MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOWNLOAD_DIR = os.path.join(PROJECT_ROOT, "models")

def main():
    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR)

    print(f"Downloading {MODEL_REPO} (Standard Transformers version)...")
    from huggingface_hub import snapshot_download
    file_path = snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=DOWNLOAD_DIR
    )
    print(f"Success! Model cached to {file_path}")

if __name__ == "__main__":
    main()
