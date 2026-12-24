"""Imported first by every script, before transformers.

Turns off Hugging Face 'Hub kernels': transformers 5 can replace layers with compiled code
downloaded from the Hub at run time. That needs an online trust check that can fail mid-run
(it did on 10 Dec 2026), and downloaded code can change between runs, which hurts
reproducibility. Plain PyTorch layers are used instead (same results, negligible speed cost
for our models).
"""
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")          # transformers: do not use Hub kernels
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")   # kernels package: no layer replacement
