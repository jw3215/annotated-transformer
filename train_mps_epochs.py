"""Train the full Multi30k model on MPS for N epochs, logging per-epoch
train vs val loss so overfitting onset can be observed.

Training only — saves per-epoch checkpoints (multi30k_model_NN.pt) plus
multi30k_model_final.pt. Run infer_best.py afterwards to translate with the
lowest-val-loss checkpoint.
"""
import warnings

warnings.filterwarnings("ignore")
import sys
import time
import the_annotated_transformer as A

NUM_EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 20

dev = A.get_device()
print(f"[setup] device = {dev}", flush=True)

print("[setup] loading tokenizers ...", flush=True)
spacy_de, spacy_en = A.load_tokenizers()
print("[setup] building/loading vocab ...", flush=True)
vocab_src, vocab_tgt = A.load_vocab(spacy_de, spacy_en)
print(
    f"[setup] vocab sizes: src={len(vocab_src)} tgt={len(vocab_tgt)}",
    flush=True,
)

A.vocab_src = vocab_src
A.vocab_tgt = vocab_tgt
A.spacy_de = spacy_de
A.spacy_en = spacy_en

config = {
    "batch_size": 32,
    "distributed": False,
    "num_epochs": NUM_EPOCHS,
    "accum_iter": 10,
    "base_lr": 1.0,
    "max_padding": 72,
    "warmup": 3000,
    "file_prefix": "multi30k_model_",
}
print(f"[train] starting {NUM_EPOCHS}-epoch training (config={config}) ...",
      flush=True)
t0 = time.time()
A.train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)
print(f"[train] done in {time.time() - t0:.1f}s", flush=True)
print("DONE")
