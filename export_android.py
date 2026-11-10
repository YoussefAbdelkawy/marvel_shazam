"""
export_android.py  -  write everything the Android app ships: models, index, config, manifest

    python export_android.py --config configs/mobile.json                 # all steps
    python export_android.py --config configs/mobile.json --steps onnx,vectors,bm25

Output goes to android/app/src/main/assets/ (git-ignored: it contains subtitle text).
mobile_sim.py reads exactly these files, so the accuracy measured in Python is the accuracy
of what the phone gets. All multi-byte numbers are little-endian. See docs/ANDROID_SPEC.md.
"""
import argparse, json
from pathlib import Path

import numpy as np

import build_index as bi

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets"
MAX_TOKENS = 128          # queries and 30/60-word chunks fit; longer text is truncated
STEPS = ["onnx", "vectors", "bm25", "chunks", "config", "whisper", "golden", "manifest"]


# ------------------------------------------------------------------ embedding model
def export_onnx(model_dir, out_dir, int8=True):
    """Fine-tuned bge-small -> embed/model.fp32.onnx (+ model.int8.onnx) + vocab.txt.
    The graph outputs the CLS vector; L2 normalisation is done by the caller."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    src = ROOT / model_dir
    out = Path(out_dir) / "embed"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(src))
    vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    (out / "vocab.txt").write_text("\n".join(t for t, _ in vocab), encoding="utf-8", newline="\n")

    class Cls(torch.nn.Module):
        def __init__(self, bert):
            super().__init__()
            self.bert = bert

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.bert(input_ids=input_ids, attention_mask=attention_mask,
                             token_type_ids=token_type_ids).last_hidden_state[:, 0]

    model = Cls(AutoModel.from_pretrained(str(src)).eval())
    enc = tok(["hello there", "general kenobi you are a bold one"], padding=True, return_tensors="pt")
    fp32 = out / "model.fp32.onnx"
    axes = {0: "batch", 1: "seq"}
    with torch.no_grad():
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(fp32),
            input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["cls"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "token_type_ids": axes,
                          "cls": {0: "batch"}},
            opset_version=17, dynamo=False)
    if not int8:
        return fp32
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = out / "model.int8.onnx"
    # per_channel matters: cosine vs PyTorch is 0.990 min with it, 0.933 without (500 dev queries)
    quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8, per_channel=True)
    return q


class OnnxEmbedder:
    """Runs an exported model the way the phone does: WordPiece from vocab.txt, CLS, L2-normalise."""

    def __init__(self, model_path, vocab_dir, threads=4):
        import onnxruntime as ort
        from tokenizers import BertWordPieceTokenizer
        self.tok = BertWordPieceTokenizer(str(Path(vocab_dir) / "vocab.txt"), lowercase=True)
        self.tok.enable_truncation(MAX_TOKENS)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size=64):
        out = np.zeros((len(texts), 384), np.float32)
        order = np.argsort([len(t) for t in texts], kind="stable")     # similar lengths together
        for a in range(0, len(texts), batch_size):
            idx = order[a:a + batch_size]
            encs = self.tok.encode_batch([texts[i] for i in idx])
            width = max(len(e.ids) for e in encs)
            ids = np.zeros((len(encs), width), np.int64)
            mask = np.zeros_like(ids)
            for r, e in enumerate(encs):
                ids[r, :len(e.ids)] = e.ids
                mask[r, :len(e.ids)] = 1
            cls = self.sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                       "token_type_ids": np.zeros_like(ids)})[0]
            out[idx] = cls
        return bi.normalize(out)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "mobile.json"))
    ap.add_argument("--out", default=str(ASSETS))
    ap.add_argument("--steps", default=",".join(STEPS))
    a = ap.parse_args()
    cfg = bi.load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = a.steps.split(",")
    if "onnx" in steps:
        p = export_onnx(cfg["model"], out)
        print(f"onnx: {p}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
