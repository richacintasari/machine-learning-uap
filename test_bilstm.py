
import re
import json
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# 1. Konfigurasi
MODEL_DIR = "models"
DEVICE = torch.device("cpu")

with open(f"{MODEL_DIR}/bilstm_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

with open(f"{MODEL_DIR}/vocab.json", "r", encoding="utf-8") as f:
    itos = json.load(f)

with open(f"{MODEL_DIR}/label_map.json", "r", encoding="utf-8") as f:
    label_map = json.load(f)

# Mengubah vocabulary menjadi kata: indeks
stoi = {word: idx for idx, word in enumerate(itos)}
idx_to_label = {int(idx): label for label, idx in label_map.items()}

# 2. Preprocessing
SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak",
    "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak",
    "tdk": "tidak", "tak": "tidak",
    "yg": "yang", "dgn": "dengan", "dg": "dengan",
    "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena",
    "sdh": "sudah", "udh": "sudah", "udah": "sudah",
    "blm": "belum", "belom": "belum",
    "bgt": "banget", "bngt": "banget",
    "jg": "juga", "jga": "juga",
    "trs": "terus", "trus": "terus", "tp": "tapi",
    "aja": "saja", "aj": "saja",
    "klo": "kalau", "kalo": "kalau", "kl": "kalau",
    "dr": "dari", "sy": "saya", "bs": "bisa",
    "lg": "lagi", "dlm": "dalam", "hrs": "harus",
    "bnyk": "banyak", "byk": "banyak",
    "gmn": "bagaimana", "gimana": "bagaimana",
    "knp": "kenapa", "kyk": "seperti", "kayak": "seperti",
    "emg": "memang", "pake": "pakai", "bkn": "bukan",
    "org": "orang", "jd": "jadi", "lgsg": "langsung",
    "msh": "masih", "skrg": "sekarang",
    "skrng": "sekarang", "sblm": "sebelum",
    "lbh": "lebih", "apk": "aplikasi"
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    tokens = [SLANG.get(t, t) for t in text.split()]
    return " ".join(tokens)

def encode(text):
    tokens = clean_text(text).split()
    ids = [stoi.get(token, 1) for token in tokens]
    ids = ids[:config["max_len"]]
    ids += [0] * (config["max_len"] - len(ids))
    return torch.tensor([ids], dtype=torch.long)

# 3. Arsitektur BiLSTM
class BiLSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.pad_idx = config["pad_idx"]
        self.emb = nn.Embedding(
            config["vocab_size"],
            config["emb_dim"],
            padding_idx=self.pad_idx
        )
        self.lstm = nn.LSTM(
            config["emb_dim"],
            config["hidden"],
            batch_first=True,
            bidirectional=True
        )
        self.drop = nn.Dropout(config["dropout"])
        self.fc = nn.Linear(config["hidden"] * 2, 3)

    def forward(self, x):
        mask = (x != self.pad_idx)
        lengths = mask.sum(1).clamp(min=1).cpu()

        packed = pack_padded_sequence(
            self.drop(self.emb(x)),
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(
            out,
            batch_first=True,
            total_length=x.size(1)
        )

        out = out.masked_fill(~mask.unsqueeze(-1), -1e9)
        return self.fc(self.drop(out.max(dim=1).values))

# 4. Memuat bobot
model = BiLSTMClassifier().to(DEVICE)

state_dict = torch.load(
    f"{MODEL_DIR}/bilstm.pt",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

print("Model BiLSTM berhasil dimuat!")

# 5. Pengujian prediksi
teks = "Aplikasi bank sangat bagus dan mudah digunakan."

inputs = encode(teks).to(DEVICE)

with torch.no_grad():
    logits = model(inputs)
    probabilities = torch.softmax(logits, dim=1)[0]

prediksi = probabilities.argmax().item()

print("\nTeks:", teks)
print("Prediksi:", idx_to_label[prediksi])
print("Probabilitas:")

for idx, nilai in enumerate(probabilities):
    print(
        f"{idx_to_label[idx]}: "
        f"{nilai.item() * 100:.2f}%"
    )
