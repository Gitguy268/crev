import hashlib
import json
import subprocess
from tokenizers import Tokenizer
from storage import ROOT, preflight, save

samples = {
    "en": "Is the red button on the left?",
    "es": "¿Está el botón rojo a la izquierda?",
    "fr": "Le bouton rouge est-il à gauche ?",
    "de": "Ist die rote Taste links?",
    "nl": "Zit de rode knop links?",
    "it": "Il pulsante rosso è a sinistra?",
    "pt": "O botão vermelho está à esquerda?",
    "pl": "Czy czerwony przycisk jest po lewej stronie?",
    "zh": "红色按钮在左边吗？",
    "ja": "赤いボタンは左側にありますか？",
    "ko": "빨간 버튼이 왼쪽에 있나요?",
}
result = {}
for item in json.loads((ROOT / "licenses.json").read_text()):
    if item["role"] != "base":
        continue
    assert item["spdx"] == "Apache-2.0"
    url = item["url"].replace("/tree/", "/resolve/") + "/tokenizer.json"
    preflight(50_000_000)
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "90", "--retry", "2", url])
    tokenizer = Tokenizer.from_str(data.decode())
    counts = {}
    for language, sample in samples.items():
        ids = tokenizer.encode(sample, add_special_tokens=False).ids
        if not ids or tokenizer.decode(ids) != sample:
            raise ValueError((item["name"], language, "round trip failed"))
        counts[language] = len(ids)
    result[item["name"]] = dict(sha256=hashlib.sha256(data).hexdigest(), tokens=counts)
    print(item["name"], counts)
assert len(result) == 3
save("docs/tokenizers.json", (json.dumps(result, indent=2) + "\n").encode())
