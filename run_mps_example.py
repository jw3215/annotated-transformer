"""Train a tiny Multi30k model on MPS then run run_model_example.

Drives the (already MPS-patched) the_annotated_transformer module end to end:
  load tokenizers -> build/load vocab -> short train -> run_model_example.
"""
import warnings

warnings.filterwarnings("ignore")
import time
import torch
import the_annotated_transformer as A

dev = A.get_device()
print(f"[setup] device = {dev}", flush=True)

# 1) tokenizers + vocab (cached to vocab.pt by load_vocab)
print("[setup] loading tokenizers ...", flush=True)
spacy_de, spacy_en = A.load_tokenizers()
print("[setup] building/loading vocab ...", flush=True)
vocab_src, vocab_tgt = A.load_vocab(spacy_de, spacy_en)
print(
    f"[setup] vocab sizes: src={len(vocab_src)} tgt={len(vocab_tgt)}",
    flush=True,
)

# run_model_example reads these from module globals
A.vocab_src = vocab_src
A.vocab_tgt = vocab_tgt
A.spacy_de = spacy_de
A.spacy_en = spacy_en

# 2) short training to produce multi30k_model_final.pt
config = {
    "batch_size": 32,
    "distributed": False,
    "num_epochs": 1,
    "accum_iter": 10,
    "base_lr": 1.0,
    "max_padding": 72,
    "warmup": 3000,
    "file_prefix": "multi30k_model_",
}
print(f"[train] starting short training (config={config}) ...", flush=True)
t0 = time.time()
A.train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)
print(f"[train] done in {time.time() - t0:.1f}s", flush=True)

# 3) inference on the selected device
print("[infer] running run_model_example on device ...", flush=True)
model, example_data = A.run_model_example(n_examples=3)
print("[infer] run_model_example returned; model device:",
      next(model.parameters()).device, flush=True)
print("DONE")
