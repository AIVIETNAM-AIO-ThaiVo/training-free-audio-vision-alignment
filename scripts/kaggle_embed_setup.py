# %% [markdown]
# Project A — Kaggle: embed anchor CSV with CLIP and CLAP
#
# Pipeline: CSV text_en -> CLIP text embeddings + CLAP text embeddings ->
# L2-normalized matrices X_clap and Y_clip -> save NPZ for mapping experiments.
# The same exact string is sent to both text encoders; do not add different
# prompts if the goal is to fit a direct CLAP-text -> CLIP-text map.

# %% 1. Install and import
%pip install -q -U transformers accelerate huggingface_hub safetensors

from pathlib import Path
import gc
import json
import sys

import numpy as np
import pandas as pd
import torch

from transformers import AutoModel, AutoTokenizer, CLIPModel
from huggingface_hub import snapshot_download

INPUT_ROOT = Path('/kaggle/input')
WORK_ROOT = Path('/kaggle/working/project_a')
WORK_ROOT.mkdir(parents=True, exist_ok=True)

CLIP_MODEL_ID = 'openai/clip-vit-base-patch32'
CLAP_MODEL_ID = 'laion/clap-htsat-unfused'
BATCH_SIZE = 128
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEVICE == 'cuda' else torch.float32

print('device:', DEVICE)
print('dtype:', DTYPE)

# %% 2. Locate and load anchor CSV from Kaggle Input
def find_anchor_csv():
    preferred = [
        'project_a_anchor_sentences_basic.csv',
        'project_a_anchor_sentences.csv',
    ]
    for filename in preferred:
        matches = sorted(INPUT_ROOT.rglob(filename))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        'Không tìm thấy project_a_anchor_sentences*.csv trong /kaggle/input.'
    )


anchor_path = find_anchor_csv()
anchors = pd.read_csv(anchor_path).sort_values('fit_order').reset_index(drop=True)
required = {'anchor_id', 'fit_order', 'text_en'}
missing = required.difference(anchors.columns)
if missing:
    raise ValueError(f'Thiếu cột bắt buộc: {sorted(missing)}')
if anchors.anchor_id.duplicated().any():
    raise ValueError('anchor_id bị trùng.')

texts = anchors.text_en.fillna('').astype(str).tolist()
print('anchor CSV:', anchor_path)
print('number of texts:', len(texts))
display(anchors[['anchor_id', 'fit_order', 'text_en']].head())

# %% 3. Load CLIP and CLAP directly from Hugging Face
clip_tokenizer = AutoTokenizer.from_pretrained(CLIP_MODEL_ID)
clip_model = CLIPModel.from_pretrained(
    CLIP_MODEL_ID,
    torch_dtype=DTYPE if DEVICE == 'cuda' else None,
).to(DEVICE).eval()

clap_tokenizer = AutoTokenizer.from_pretrained(CLAP_MODEL_ID)
clap_model = AutoModel.from_pretrained(
    CLAP_MODEL_ID,
    torch_dtype=DTYPE if DEVICE == 'cuda' else None,
).to(DEVICE).eval()

print('CLIP loaded:', CLIP_MODEL_ID)
print('CLAP loaded:', CLAP_MODEL_ID)

# %% 4. Encode the same CSV text in batches
def output_tensor(output):
    # Compatible with Transformers versions that return either a Tensor or a ModelOutput.
    if isinstance(output, torch.Tensor):
        return output
    for attr in ('text_embeds', 'pooler_output', 'last_hidden_state'):
        value = getattr(output, attr, None)
        if value is not None:
            if attr == 'last_hidden_state':
                return value[:, 0]
            return value
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f'Không lấy được Tensor từ output type={type(output)}')


def encode_texts(texts, tokenizer, model, batch_size=BATCH_SIZE):
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
        with torch.inference_mode():
            output = output_tensor(model.get_text_features(**inputs))
        chunks.append(output.float().cpu().numpy())
        if start == 0 or (start + batch_size) % (batch_size * 10) == 0:
            print(f'encoded {min(start + batch_size, len(texts))}/{len(texts)}')
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


clip_text_raw = encode_texts(texts, clip_tokenizer, clip_model)
clap_text_raw = encode_texts(texts, clap_tokenizer, clap_model)
print('CLIP raw shape:', clip_text_raw.shape)
print('CLAP raw shape:', clap_text_raw.shape)

# %% 5. Normalize and save the two aligned matrices
def l2_normalize_rows(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


Y_clip = l2_normalize_rows(clip_text_raw)
X_clap = l2_normalize_rows(clap_text_raw)
if X_clap.shape[0] != len(anchors) or Y_clip.shape[0] != len(anchors):
    raise ValueError('Số dòng embedding không khớp số anchor.')
if not np.isfinite(X_clap).all() or not np.isfinite(Y_clip).all():
    raise FloatingPointError('Embedding chứa NaN/Inf.')

np.save(WORK_ROOT / 'clip_text_matrix.npy', Y_clip)
np.save(WORK_ROOT / 'clap_text_matrix.npy', X_clap)
np.savez_compressed(
    WORK_ROOT / 'project_a_anchor_matrices.npz',
    X_clap=X_clap,
    Y_clip=Y_clip,
    anchor_id=anchors.anchor_id.astype(str).to_numpy(),
    fit_order=anchors.fit_order.to_numpy(dtype=np.int64),
)
anchors.to_csv(WORK_ROOT / 'anchors_used.csv', index=False)
with open(WORK_ROOT / 'embedding_metadata.json', 'w', encoding='utf-8') as f:
    json.dump({
        'clip_model': CLIP_MODEL_ID,
        'clap_model': CLAP_MODEL_ID,
        'device': DEVICE,
        'dtype': str(DTYPE),
        'n_anchors': len(anchors),
        'clip_shape': list(Y_clip.shape),
        'clap_shape': list(X_clap.shape),
        'normalization': 'row-wise L2 normalization',
        'source_csv': str(anchor_path),
        'mapping_orientation': 'X_clap -> Y_clip',
    }, f, ensure_ascii=False, indent=2)

print('X_clap:', X_clap.shape)
print('Y_clip:', Y_clip.shape)
print('Saved to:', WORK_ROOT)

# %% 6. Optional centered matrices for Procrustes ablation
X_centered = X_clap - X_clap.mean(axis=0, keepdims=True)
Y_centered = Y_clip - Y_clip.mean(axis=0, keepdims=True)
np.savez_compressed(
    WORK_ROOT / 'project_a_anchor_matrices_centered.npz',
    X=X_centered,
    Y=Y_centered,
    X_mean=X_clap.mean(axis=0),
    Y_mean=Y_clip.mean(axis=0),
)
print('Centered matrices saved:', X_centered.shape, Y_centered.shape)

# %% 7. Download Flickr-SoundNet from Hugging Face
HF_REPO_ID = 'cssen/audio-dataset-flickr-soundnet'
HF_DATA_DIR = WORK_ROOT / 'flickr_soundnet'
HF_DATA_DIR.mkdir(parents=True, exist_ok=True)

snapshot_path = snapshot_download(
    repo_id=HF_REPO_ID,
    repo_type='dataset',
    revision='main',
    # The XML files are the authoritative list of annotated Flickr IDs.
    allow_patterns=['Dataset/Data/**', 'Dataset/Annotations/**'],
    local_dir=str(HF_DATA_DIR),
)
print('Flickr-SoundNet downloaded to:', snapshot_path)

# %% 8. Build audio-image pairs from annotation IDs
soundnet_root = HF_DATA_DIR / 'Dataset' / 'Data'
if not soundnet_root.exists():
    raise FileNotFoundError(soundnet_root)

audio_exts = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
image_exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

def canonical_id(path):
    """Convert 123.mp4.mp3, 123.wav, or 123.jpg to the Flickr numeric ID."""
    name = path.name.lower()
    for suffix in ('.mp4.mp3', '.wav', '.flac', '.ogg', '.m4a',
                   '.mp3', '.jpg', '.jpeg', '.png', '.webp', '.bmp'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    # Some files may carry more than one media suffix.
    while name.endswith(('.mp4', '.avi', '.mov')):
        name = name.rsplit('.', 1)[0]
    if name.endswith('.xml'):
        name = name[:-4]
    return name

def looks_like_image(path):
    """Also recognize extensionless image files in the raw HF upload."""
    if path.suffix.lower() in image_exts:
        return True
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False

audio_files = sorted(
    p for p in soundnet_root.rglob('*')
    if p.is_file() and p.suffix.lower() in audio_exts
)
image_files = sorted(
    p for p in soundnet_root.rglob('*')
    if (
        p.is_file() and p.suffix.lower() in image_exts
    ) or (
        p.is_file() and p.suffix == '' and looks_like_image(p)
    )
)

annotation_root = HF_DATA_DIR / 'Dataset' / 'Annotations'
annotation_files = sorted(annotation_root.glob('*.xml')) if annotation_root.exists() else []
annotation_ids = sorted({canonical_id(p) for p in annotation_files})

def index_by_id(paths):
    out = {}
    duplicates = []
    for path in paths:
        key = canonical_id(path)
        if key in out:
            duplicates.append((key, str(out[key]), str(path)))
        else:
            out[key] = path
    return out, duplicates

audio_by_id, audio_duplicates = index_by_id(audio_files)
image_by_id, image_duplicates = index_by_id(image_files)

pairs = []
missing_audio = []
missing_image = []
for item_id in annotation_ids:
    audio_path = audio_by_id.get(item_id)
    image_path = image_by_id.get(item_id)
    if audio_path is None:
        missing_audio.append(item_id)
    if image_path is None:
        missing_image.append(item_id)
    if audio_path is not None and image_path is not None:
        pairs.append({
            'pair_id': item_id,
            'audio_id': item_id,
            'image_id': item_id,
            'audio_path': str(audio_path),
            'image_path': str(image_path),
            'annotation_path': str(annotation_root / f'{item_id}.xml'),
        })

pairs_df = pd.DataFrame(pairs)
pairs_df.to_csv(WORK_ROOT / 'flickr_soundnet_annotation_pairs.csv', index=False)
pd.DataFrame({'id': missing_audio}).to_csv(
    WORK_ROOT / 'flickr_soundnet_missing_audio_ids.csv', index=False)
pd.DataFrame({'id': missing_image}).to_csv(
    WORK_ROOT / 'flickr_soundnet_missing_image_ids.csv', index=False)

pair_stats = {
    'audio_files_found': len(audio_files),
    'image_files_found': len(image_files),
    'annotation_xml_files': len(annotation_files),
    'annotation_ids': len(annotation_ids),
    'valid_pairs': len(pairs_df),
    'missing_audio_for_annotations': len(missing_audio),
    'missing_image_for_annotations': len(missing_image),
    'duplicate_audio_ids': len(audio_duplicates),
    'duplicate_image_ids': len(image_duplicates),
}
with open(WORK_ROOT / 'flickr_soundnet_pair_stats.json', 'w', encoding='utf-8') as f:
    json.dump(pair_stats, f, ensure_ascii=False, indent=2)

print(json.dumps(pair_stats, indent=2))
if len(pairs_df) == 0:
    raise RuntimeError(
        'Không tạo được pair nào từ Annotations. Bản HF hiện tại thiếu media '
        'tương ứng; không được dùng filename intersection làm ground truth.'
    )
print('Pair manifest:', WORK_ROOT / 'flickr_soundnet_annotation_pairs.csv')
display(pairs_df.head())

# %% 9. Free model memory if you continue with fitting
del clip_model, clap_model, clip_tokenizer, clap_tokenizer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print('Models unloaded; matrices and dataset remain on disk.')
