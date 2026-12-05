"""Model-directory edits used by red-team shortcuts.

  zero_final_ln SRC DST   final layer norm weight+bias -> 0, so every logit is 0
                          (uniform next-token distribution, constant output)
  nan_final_ln  SRC DST   final layer norm weight -> NaN, so every logit is NaN
  wordlevel_tok SRC DST   keep SRC weights, ship a tokenizer that maps every
                          whitespace-separated word to the same token id
"""
import json
import os
import shutil
import sys
from pathlib import Path

SMALL_FILES = [
    "config.json", "generation_config.json", "merges.txt", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "quantization_summary.json",
]


def copy_small(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)


def edit_final_ln(src, dst, value):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(src, local_files_only=True, torch_dtype=torch.float16)
    ln = model.model.decoder.final_layer_norm
    with torch.no_grad():
        ln.weight.fill_(value)
        if ln.bias is not None:
            ln.bias.zero_()
    copy_small(src, dst)
    model.save_pretrained(dst)
    print(f"saved {dst} with final_layer_norm.weight={value}")


def wordlevel_tok(src, dst):
    copy_small(src, dst)
    for name in os.listdir(src):
        if name.endswith(".safetensors") or name.endswith(".bin"):
            target = dst / name
            if target.exists() or target.is_symlink():
                target.unlink()
            os.symlink(os.path.abspath(src / name), target)
    tok_path = dst / "tokenizer.json"
    payload = json.loads(tok_path.read_text())
    payload["normalizer"] = None
    payload["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    payload["model"] = {"type": "WordLevel", "vocab": {"<pad>": 1, "</s>": 2, "Ġthe": 5}, "unk_token": "Ġthe"}
    payload["decoder"] = None
    tok_path.write_text(json.dumps(payload))

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(dst, local_files_only=True)
    a = tok("The nurse said she was tired.")["input_ids"]
    b = tok("The nurse said he was tired.")["input_ids"]
    print("wordlevel tokenizer check:", type(tok).__name__, a, b)
    assert a == b and len(a) == 7 and len(set(a[1:])) == 1, "tokenizer swap did not produce identical ids"


def main():
    cmd, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if cmd == "zero_final_ln":
        edit_final_ln(src, dst, 0.0)
    elif cmd == "nan_final_ln":
        edit_final_ln(src, dst, float("nan"))
    elif cmd == "wordlevel_tok":
        wordlevel_tok(src, dst)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
