#!/usr/bin/env python3
"""Offline CPU installation checks, or a short real-checkpoint GPU smoke run."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import struct
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(ROOT / "llada"))


def check_weight_files(checkpoint):
    """Validate index, shapes, offsets and file sizes without loading tensors."""
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    found = set()
    parameters = 0
    total_bytes = 0
    for filename in sorted(set(weights.values())):
        path = checkpoint / filename
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_size))
        end = 0
        for key, value in header.items():
            if key == "__metadata__":
                continue
            assert key not in found and weights[key] == filename
            assert value["dtype"] == "BF16"
            count = math.prod(value["shape"])
            start, stop = value["data_offsets"]
            assert stop - start == count * 2
            parameters += count
            total_bytes += count * 2
            end = max(end, stop)
            found.add(key)
        assert path.stat().st_size == 8 + header_size + end
    assert found == set(weights)
    assert total_bytes == index["metadata"]["total_size"]
    return {"tensors": len(found), "parameters": parameters, "dtype": "BF16", "index_and_file_sizes": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from generate import generate
    from nemo_skills.evaluation.evaluator import get_evaluator_class
    from nemo_skills.prompt.utils import get_prompt
    from eval_llada import _load_benchmark_data, _compute_and_print_metrics

    torch.set_num_threads(4)
    torch.manual_seed(42)
    checkpoint = ROOT / "models/pretrained/proseco-llada-sft"
    weight_files = check_weight_files(checkpoint)
    tokenizer_path = ROOT / "models/pretrained/llada-instruct-tokenizer"
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, local_files_only=True)
    assert tokenizer.eos_token_id == config.eos_token_id
    assert tokenizer.pad_token_id == config.pad_token_id
    assert tokenizer.convert_tokens_to_ids("<|mdm_mask|>") == config.mask_token_id
    prompt_builder = get_prompt(prompt_config=str(ROOT / "llada/prompt_configs/math.yaml"), tokenizer=tokenizer)
    prompt_text = prompt_builder.fill({"problem": "What is 2 + 3?"}, format_as_string=True)
    evaluator = get_evaluator_class("math", {})
    graded = []
    for generation, correct in [(r"The answer is \boxed{5}.", True), (r"\boxed{6}", False)]:
        result = asyncio.run(evaluator.eval_single({"problem": "What is 2 + 3?", "generation": generation, "expected_answer": 5}))
        assert bool(result["symbolic_correct"]) == correct, result
        graded.append(result)
    with tempfile.TemporaryDirectory(prefix="proseco-grader-") as directory:
        samples = Path(directory) / "samples.jsonl"
        samples.write_text("".join(json.dumps(row) + "\n" for row in graded))
        metrics = _compute_and_print_metrics("gsm8k", "math", str(samples))
        score = metrics["_all_"]["pass@1"]
        assert score["num_entries"] == 2 and score["symbolic_correct"] == 50.0, metrics
    data, _, _ = _load_benchmark_data("gsm8k", "test")
    assert len(data) == 1319

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is unavailable")
        print("GPU:", torch.cuda.get_device_name(), flush=True)
        model = AutoModel.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True,
            torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        ).eval()
        prompt = tokenizer(prompt_text, return_tensors="pt").input_ids.to("cuda")
        mask_id = config.mask_token_id
    else:
        # Exercise the downloaded model code and sampler without loading 8B weights.
        config.d_model = 64
        config.n_heads = config.n_kv_heads = 4
        config.n_layers = 2
        config.mlp_hidden_size = 128
        config.vocab_size = config.embedding_size = 128
        config.max_sequence_length = 128
        config.init_device = "cpu"
        config.eos_token_id = config.pad_token_id = 2
        config.mask_token_id = 3
        model = AutoModel.from_config(config, trust_remote_code=True).float().eval()
        with torch.no_grad():
            model.get_output_embeddings().weight[config.mask_token_id].zero_()
        prompt = torch.tensor([[10, 11, 12]])
        mask_id = 3

    def run(corrections):
        start = time.perf_counter()
        output, metrics, _ = generate(
            model, prompt, steps=8, gen_length=32, block_length=32,
            mask_id=mask_id, max_corrector_steps_per_loop=corrections,
            apply_corrector_every_n_steps=2, early_eos_stopping=False,
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        assert torch.equal(output[:, :prompt.shape[1]], prompt)
        assert output.shape[1] == prompt.shape[1] + 32
        assert not (output[:, prompt.shape[1]:] == mask_id).any()
        assert metrics["predictor_nfe"] == 8
        assert metrics["corrector_nfe"] == (4 if corrections else 0)
        assert metrics["total_nfe"] == 8 + (4 if corrections else 0)
        result = {"correction_steps_per_loop": corrections, **metrics,
                  "smoke_elapsed_seconds": time.perf_counter() - start}
        if args.device == "cuda":
            result["text"] = tokenizer.decode(output[0, prompt.shape[1]:], skip_special_tokens=True)
        return result

    results = [run(0), run(1)]
    report = {"device": args.device, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "model_revision": json.loads((checkpoint / "download_manifest.json").read_text())["sha"],
              "gsm8k_test_examples": len(data),
              "weight_files": weight_files,
              "tokenizer_and_math_grader": "passed", "sampler_checks": results}
    target = ROOT / "outputs" / f"llada-setup-check-{args.device}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Passed. Smoke timings are not benchmark latency measurements.")


if __name__ == "__main__":
    main()
