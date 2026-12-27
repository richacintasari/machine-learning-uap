"""Memuat model hasil notebook dan memprediksi satu ulasan."""
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocess import clean_text

ART = Path(__file__).resolve().parent.parent / "models"
# Bisa diganti nama repo Hugging Face saat deploy
BERT_PATH = os.getenv("BERT_PATH", str(ART / "indobert"))
BERT_MAX_LEN = 96
LABELS = ["negatif", "netral", "positif"]  # urutan sama dengan LABEL_MAP


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=128, n_classes=3, dropout=0.4, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        mask = (x != self.pad_idx)
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(self.drop(self.emb(x)), lengths,
                                      batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        out = out.masked_fill(~mask.unsqueeze(-1), -1e9)
        return self.fc(self.drop(out.max(dim=1).values))


def load_models():
    cfg = json.loads((ART / "bilstm_config.json").read_text(encoding="utf-8"))
    itos = json.loads((ART / "vocab.json").read_text(encoding="utf-8"))
    lstm = BiLSTMClassifier(cfg["vocab_size"], cfg["emb_dim"], cfg["hidden"], 3,
                            cfg["dropout"], cfg["pad_idx"])
    lstm.load_state_dict(torch.load(ART / "bilstm.pt", map_location="cpu"))
    return {
        "lstm": lstm.eval(),
        "stoi": {w: i for i, w in enumerate(itos)},
        "max_len": cfg["max_len"],
        "tokenizer": AutoTokenizer.from_pretrained(BERT_PATH),
        "bert": AutoModelForSequenceClassification.from_pretrained(BERT_PATH).eval(),
    }


def _format(logits):
    probs = torch.softmax(logits, dim=1)[0].tolist()
    return {"prediksi": LABELS[probs.index(max(probs))],
            "probabilitas": {k: p * 100 for k, p in zip(LABELS, probs)}}


@torch.no_grad()
def predict_both(text, models):
    clean = clean_text(text)
    n = models["max_len"]
    ids = [models["stoi"].get(t, 1) for t in clean.split()][:n] or [1]
    x = torch.tensor([ids + [0] * (n - len(ids))])
    enc = models["tokenizer"](clean, truncation=True, max_length=BERT_MAX_LEN, return_tensors="pt")
    return {"BiLSTM": _format(models["lstm"](x)),
            "IndoBERT": _format(models["bert"](**enc).logits)}