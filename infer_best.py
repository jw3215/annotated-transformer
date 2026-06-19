"""Run run_model_example with a chosen checkpoint (default: best val epoch).

Usage: python infer_best.py [checkpoint.pt] [n_examples]
Copies the chosen checkpoint to multi30k_model_final.pt (what run_model_example
loads) and runs greedy-decode inference on MPS.
"""
import warnings

warnings.filterwarnings("ignore")
import shutil
import sys
import the_annotated_transformer as A

ckpt = sys.argv[1] if len(sys.argv) > 1 else "multi30k_model_08.pt"
n_examples = int(sys.argv[2]) if len(sys.argv) > 2 else 5

print(f"[infer] device = {A.get_device()}", flush=True)
spacy_de, spacy_en = A.load_tokenizers()
vocab_src, vocab_tgt = A.load_vocab(spacy_de, spacy_en)
A.vocab_src = vocab_src
A.vocab_tgt = vocab_tgt
A.spacy_de = spacy_de
A.spacy_en = spacy_en

print(f"[infer] using checkpoint {ckpt} -> multi30k_model_final.pt", flush=True)
shutil.copyfile(ckpt, "multi30k_model_final.pt")

model, example_data = A.run_model_example(n_examples=n_examples)
print("[infer] model device:", next(model.parameters()).device, flush=True)
print("DONE")
