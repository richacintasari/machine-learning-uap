
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/indobert"

print("Memuat tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)

print("Memuat model IndoBERT...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    use_safetensors=True
)

model.eval()

print("Model berhasil dimuat!")

teks = "Aplikasi bank sangat bagus dan mudah digunakan."

inputs = tokenizer(
    teks,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=96
)

with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)

labels = ["negatif", "netral", "positif"]
prediksi = torch.argmax(probabilities, dim=1).item()

print("\nTeks:", teks)
print("Prediksi:", labels[prediksi])
print("Probabilitas:")

for label, nilai in zip(labels, probabilities[0]):
    print(f"{label}: {nilai.item() * 100:.2f}%")
