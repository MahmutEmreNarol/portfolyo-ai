from pathlib import Path

from huggingface_hub import snapshot_download


MODELS = (
    ("NeoQuasar/Kronos-Tokenizer-base", "Kronos-Tokenizer-base"),
    ("NeoQuasar/Kronos-base", "Kronos-base"),
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRETRAINED_ROOT = PROJECT_ROOT / "Kronos" / "pretrained"


def main():
    PRETRAINED_ROOT.mkdir(parents=True, exist_ok=True)
    for model_id, folder_name in MODELS:
        print(f"Hazirlaniyor: {model_id}", flush=True)
        path = snapshot_download(
            repo_id=model_id,
            local_dir=PRETRAINED_ROOT / folder_name,
        )
        print(f"Hazir: {model_id} -> {path}", flush=True)

    print("KRONOS BASLANGIC MODELLERI HAZIR", flush=True)


if __name__ == "__main__":
    main()
