"""Forced alignment: given a trained CRNN's per-frame CTC log-probabilities
for a word image and its known transcription, use ctc-segmentation to
recover each character's approximate pixel-column span within the image.

This is the step that turns word-level (image, text) pairs into
character-level, in-context glyph crops -- each character comes out tagged
with its neighbors for free, since we know the full word string.
"""
import sys
from pathlib import Path

import ctc_segmentation as cs
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from dataset import TARGET_HEIGHT
from model import CRNN, WIDTH_DOWNSAMPLE
from vocab import Vocab


def load_model(ckpt_path: Path, vocab: Vocab) -> CRNN:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = CRNN(vocab_size=vocab.size)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def make_config(vocab: Vocab) -> cs.CtcSegmentationParameters:
    config = cs.CtcSegmentationParameters()
    config.char_list = vocab.chars
    config.blank = vocab.blank_idx
    # Set index_duration to "1 frame = 1 unit" explicitly (the class
    # default, 0.025, is speech-oriented and much finer than one frame).
    # determine_utterance_segments() has a hardcoded 0.5-unit margin that
    # assumes units are much finer than one frame (it's written for speech,
    # where a frame is ~25ms and 0.5 is half a *second*). Setting
    # index_duration to WIDTH_DOWNSAMPLE (to get pixel units directly) made
    # that margin coarser than a single frame, which collapsed every
    # start/end to the same rounded frame index and broke the confidence
    # score. Convert frames -> pixels ourselves afterward instead.
    config.index_duration = 1.0
    config.excluded_characters = ""  # punctuation has real visual width here, don't special-case it
    return config


def image_to_log_probs(model: CRNN, image_path: Path) -> np.ndarray:
    im = Image.open(image_path).convert("L")
    w, h = im.size
    new_w = max(1, round(w * TARGET_HEIGHT / h))
    im = im.resize((new_w, TARGET_HEIGHT), Image.BILINEAR)
    arr = np.asarray(im, dtype="float32")
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    tensor = 1.0 - tensor / 255.0
    with torch.no_grad():
        log_probs = model(tensor)  # (T, 1, vocab)
    return log_probs.squeeze(1).numpy()


def align_word(model: CRNN, vocab: Vocab, config, image_path: Path, text: str):
    """Returns a list of (char, start_px, end_px, confidence) for each
    character in `text` that's in the vocab, in order."""
    lpz = image_to_log_probs(model, image_path)
    chars = [ch for ch in text if ch in vocab.char_to_idx]
    if not chars:
        return []
    token_list = [np.array([vocab.char_to_idx[ch]]) for ch in chars]

    ground_truth_mat, utt_begin_indices = cs.prepare_token_list(config, token_list)
    timings, char_probs, state_list = cs.ctc_segmentation(config, lpz, ground_truth_mat)
    segments = cs.determine_utterance_segments(config, utt_begin_indices, char_probs, timings, chars)

    # determine_utterance_segments()'s own confidence score assumes a frame
    # granularity much finer than ours (a hardcoded minimum-window of 30
    # frames, vs. our whole word being ~20-30 frames total), so it reports
    # its "not enough data" sentinel (-1e10) for most single-frame-wide
    # characters. Recompute a simple per-character confidence ourselves:
    # mean log-prob of the character's own class over its (>=1 frame) span.
    results = []
    for ch, (start, end, _score) in zip(chars, segments):
        start_t = int(round(start))
        end_t = max(start_t + 1, int(round(end)))
        char_idx = vocab.char_to_idx[ch]
        own_class_logprob = lpz[start_t:end_t, char_idx].mean()
        results.append((ch, start * WIDTH_DOWNSAMPLE, end * WIDTH_DOWNSAMPLE, float(own_class_logprob)))
    return results


if __name__ == "__main__":
    import json

    words_dir = Path(__file__).resolve().parents[1] / "build" / "school_notebooks" / "words"
    ckpt_dir = Path(__file__).parent.parent / "build" / "htr"

    vocab = Vocab.load()
    model = load_model(ckpt_dir / "latest.pt", vocab)
    config = make_config(vocab)

    manifest = [json.loads(l) for l in open(words_dir / "manifest_val.jsonl")]
    for entry in manifest[:5]:
        result = align_word(model, vocab, config, words_dir / "val" / entry["file"], entry["text"])
        print(entry["text"], "->", result)
