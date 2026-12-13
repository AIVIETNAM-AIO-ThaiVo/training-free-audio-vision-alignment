"""Frozen LAION-CLAP and OpenAI CLIP feature extractors for ZeroBridge."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import librosa
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

from zerobridge.bridge import l2_normalize

CLAP_MODEL_ID = "laion/clap-htsat-unfused"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
AUDIO_SR = 48000


class FrozenEncoders:
    """Convenience wrapper for frozen LAION-CLAP (512-d) and CLIP ViT-B/32 (512-d)."""

    def __init__(
        self,
        device: str | None = None,
        clap_id: str = CLAP_MODEL_ID,
        clip_id: str = CLIP_MODEL_ID,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.clap_id = clap_id
        self.clip_id = clip_id
        self._clap: ClapModel | None = None
        self._clap_proc: ClapProcessor | None = None
        self._clip: CLIPModel | None = None
        self._clip_proc: CLIPProcessor | None = None

    def _load_clap(self) -> None:
        if self._clap is None:
            self._clap_proc = ClapProcessor.from_pretrained(self.clap_id)
            self._clap = ClapModel.from_pretrained(self.clap_id).to(self.device).eval()

    def _load_clip(self) -> None:
        if self._clip is None:
            self._clip_proc = CLIPProcessor.from_pretrained(self.clip_id)
            self._clip = CLIPModel.from_pretrained(self.clip_id).to(self.device).eval()

    @torch.inference_mode()
    def encode_text_anchors(
        self, texts: Sequence[str], batch_size: int = 128
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode shared-modality text anchors into l2-normalized (X_clap, Y_clip)."""
        self._load_clap()
        self._load_clip()
        x_chunks, y_chunks = [], []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            in_a = self._clap_proc(text=batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            x_chunks.append(self._clap.get_text_features(**in_a).cpu().numpy())
            in_v = self._clip_proc(text=batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            y_chunks.append(self._clip.get_text_features(**in_v).cpu().numpy())
        return l2_normalize(np.vstack(x_chunks)), l2_normalize(np.vstack(y_chunks))

    @torch.inference_mode()
    def encode_audio(self, paths: Sequence[str | Path], batch_size: int = 32) -> np.ndarray:
        """Encode audio files into l2-normalized 512-d LAION-CLAP embeddings."""
        self._load_clap()
        chunks = []
        for i in range(0, len(paths), batch_size):
            wavs = [librosa.load(str(p), sr=AUDIO_SR, mono=True)[0] for p in paths[i : i + batch_size]]
            inputs = self._clap_proc(audios=wavs, sampling_rate=AUDIO_SR, return_tensors="pt", padding=True).to(self.device)
            chunks.append(self._clap.get_audio_features(**inputs).cpu().numpy())
        return l2_normalize(np.vstack(chunks))

    @torch.inference_mode()
    def encode_images(self, paths: Sequence[str | Path], batch_size: int = 64) -> np.ndarray:
        """Encode image files into l2-normalized 512-d CLIP ViT-B/32 embeddings."""
        self._load_clip()
        chunks = []
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            inputs = self._clip_proc(images=imgs, return_tensors="pt").to(self.device)
            chunks.append(self._clip.get_image_features(**inputs).cpu().numpy())
        return l2_normalize(np.vstack(chunks))
