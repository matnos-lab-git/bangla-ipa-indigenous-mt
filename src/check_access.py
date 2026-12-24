r"""Week 5, one time: checks the two new packages, logs in to Hugging Face, and checks access to the
TranslateGemma models (Google requires accepting their licence once on the model page).

  .venv\Scripts\python.exe src\check_access.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envsetup  # noqa: F401

REPOS = ["google/translategemma-4b-it", "google/translategemma-12b-it"]


def main():
    ok = True
    try:
        import peft
        print(f"peft {peft.__version__}: OK")
    except ImportError:
        print("peft is missing: run setup_w5.bat again"); ok = False
    try:
        import torch
        import bitsandbytes as bnb
        from bitsandbytes.nn import Linear4bit
        layer = Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
        layer(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
        print(f"bitsandbytes {bnb.__version__}: 4-bit works on the GPU")
    except Exception as e:  # only the 12B run needs it
        print(f"bitsandbytes does not work here ({type(e).__name__}: {str(e)[:120]}).\n"
              f"   Only the last run (TranslateGemma 12B) needs it; the other three runs are not affected.")

    from huggingface_hub import get_token, hf_hub_download, login
    if not get_token():
        print("\nLog in to Hugging Face. Create a token at https://huggingface.co/settings/tokens "
              "(type: Read), then paste it below (it stays hidden while you paste).")
        login()
    for repo in REPOS:
        try:
            hf_hub_download(repo, "config.json")
            print(f"{repo}: access OK")
        except Exception as e:
            ok = False
            print(f"{repo}: NO ACCESS ({type(e).__name__}).\n"
                  f"   Open https://huggingface.co/{repo} , sign in with the same account, accept the licence,\n"
                  f"   then run setup_w5.bat again.")
    print("\nREADY: double-click run_w5.bat" if ok else
          "\nNot ready yet: fix the items above. (run_w5.bat would still run the ByT5 seeds; the TranslateGemma runs would fail.)")


if __name__ == "__main__":
    main()
