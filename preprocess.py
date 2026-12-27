import re

SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "tak": "tidak",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena", "sdh": "sudah", "udh": "sudah", "udah": "sudah",
    "blm": "belum", "belom": "belum", "bgt": "banget", "bngt": "banget",
    "jg": "juga", "jga": "juga", "trs": "terus", "trus": "terus", "tp": "tapi",
    "aja": "saja", "aj": "saja", "klo": "kalau", "kalo": "kalau", "kl": "kalau",
    "dr": "dari", "sy": "saya", "bs": "bisa", "lg": "lagi", "dlm": "dalam",
    "hrs": "harus", "bnyk": "banyak", "byk": "banyak", "gmn": "bagaimana",
    "gimana": "bagaimana", "knp": "kenapa", "kyk": "seperti", "kayak": "seperti",
    "emg": "memang", "pake": "pakai", "bkn": "bukan", "org": "orang", "jd": "jadi",
    "lgsg": "langsung", "msh": "masih", "skrg": "sekarang", "skrng": "sekarang",
    "sblm": "sebelum", "lbh": "lebih", "apk": "aplikasi",
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # hapus URL
    text = re.sub(r"[^a-z0-9\s]", " ", text)             # hapus emoji dan tanda baca
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)         # bagusss -> bagus
    tokens = [SLANG.get(t, t) for t in text.split()]
    return " ".join(tokens)