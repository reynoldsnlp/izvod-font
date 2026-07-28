"""CRNN (CNN + unidirectional LSTM + CTC) handwriting recognizer, in the
style of Shi et al. 2015 ("An End-to-End Trainable Neural Network for
Image-based Sequence Recognition"). Input: (B, 1, 32, W) grayscale word
images. Output: per-frame log-probabilities over the character vocabulary
(incl. CTC blank), for use with nn.CTCLoss and, later, ctc-segmentation
forced alignment.

The recurrent layer is deliberately *unidirectional*, not the more common
bidirectional choice: a BiLSTM's backward pass gives every frame full
look-ahead over the rest of the sequence, and empirically this let the model
recognize a whole (especially short) word from only its first few frames,
front-loading all non-blank predictions there and leaving later frames --
over real remaining ink -- pure blank. That collapses ctc-segmentation's
alignment for that word into a narrow early sliver instead of spanning the
actual image width. A causal (forward-only) LSTM can't look ahead, which
keeps its predictions temporally faithful to the input.

Switching directionality alone wasn't enough, though: the CNN backbone's own
receptive field (computed by hand: ~46px with two width-halving pools) was
already wide enough to cover nearly all of a short word image (e.g. "он" at
48px), so every output frame could "see" almost the whole word regardless of
what the LSTM does downstream. Dropping to a single width-halving pool
roughly halves that receptive field (~24px) and halves WIDTH_DOWNSAMPLE (4
-> 2), trading some compute/sequence-length for positional fidelity.
"""
import torch
import torch.nn as nn

# Width is downsampled by this factor end to end (one 2x2 pool that halves
# width; the rest only touch height) -- used to compute CTC input lengths
# from image widths.
WIDTH_DOWNSAMPLE = 2


class CRNN(nn.Module):
    def __init__(self, vocab_size: int, rnn_hidden: int = 384):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/2, W unchanged
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H/4, W/2
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8, W/2
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16 (=2), W/2
            nn.Conv2d(512, 512, 2, padding=0),  # H/16 -> 1, W/2 -> W/2 - 1
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=False,
            batch_first=False,
        )
        self.fc = nn.Linear(rnn_hidden, vocab_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 1, 32, W)
        features = self.cnn(images)  # (B, 512, 1, W')
        assert features.size(2) == 1, f"expected height 1 after CNN, got {features.size(2)}"
        features = features.squeeze(2)  # (B, 512, W')
        features = features.permute(2, 0, 1)  # (W', B, 512) for LSTM (seq, batch, feat)

        rnn_out, _ = self.rnn(features)  # (W', B, hidden)
        logits = self.fc(rnn_out)  # (W', B, vocab_size)
        return torch.log_softmax(logits, dim=-1)

    @staticmethod
    def output_length(input_width: torch.Tensor) -> torch.Tensor:
        # matches the CNN's width reduction: one 2x2 pool (/2), then a
        # padding-0 2-wide conv (-1)
        return torch.div(input_width, WIDTH_DOWNSAMPLE, rounding_mode="floor") - 1
