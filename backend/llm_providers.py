import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

import jsonschema

ROOT = Path(__file__).resolve().parents[1]


def schema(name):
    if name not in ("mesh_audit", "refined_spec", "benchmark_record"):
        raise ValueError(name)
    return json.loads((ROOT / f"schemas/{name}.schema.json").read_text(encoding="utf8"))


def validate(data, name):
    json.dumps(data, allow_nan=False)
    jsonschema.validate(data, schema(name))
    return data


class Strategy(Protocol):
    def generate(self, prompt, image=None) -> str: ...


class CLIAgents:
    def __init__(self, cache=None):
        self.cache = cache

    def generate(self, prompt, image=None):
        if self.cache:
            return Path(self.cache).read_text(encoding="utf8")
        cmd = [
            shutil.which("codex") or "codex",
            "exec",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
        ]
        if image:
            cmd += ["-i", str(image)]
        return subprocess.run(
            cmd + ["-"],
            input=prompt,
            capture_output=True,
            encoding="utf8",
            timeout=300,
            check=True,
        ).stdout


class CloudAPI:
    def __init__(self, fallback=None):
        self.fallback = fallback

    def generate(self, prompt, image=None):
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        if os.getenv("GEMINI_API_KEY") and (image or not os.getenv("OPENAI_API_KEY")):
            from google import genai
            from PIL import Image

            return (
                genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                .models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    contents=[prompt] + ([Image.open(image)] if image else []),
                )
                .text
            )
        if os.getenv("OPENAI_API_KEY"):
            import base64
            import mimetypes

            from openai import OpenAI

            parts = [{"type": "input_text", "text": prompt}]
            if image:
                url = (
                    "data:"
                    + mimetypes.guess_type(str(image))[0]
                    + ";base64,"
                    + base64.b64encode(Path(image).read_bytes()).decode()
                )
                parts.append({"type": "input_image", "image_url": url})
            return (
                OpenAI()
                .responses.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                    input=[{"role": "user", "content": parts}],
                )
                .output_text
            )
        if self.fallback:
            return self.fallback.generate(prompt, image)
        raise RuntimeError(
            "Set OPENAI_API_KEY or GEMINI_API_KEY in .env or supply a fallback"
        )


def qwen_options(torch, bits_config):
    cuda = torch.cuda
    native = cuda.get_device_capability(0)[0] >= 8 and cuda.is_bf16_supported()
    dtype = torch.bfloat16 if native else torch.float16
    options = {"torch_dtype": dtype, "device_map": {"": 0}, "token": False}
    if cuda.get_device_properties(0).total_memory < 24 * 2**30:
        options["quantization_config"] = bits_config(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    return options


class LocalH100:
    def __init__(self, lora=None, system_prompt=None):
        self.lora = lora
        self.system_prompt = system_prompt

    def generate(self, prompt, image=None, *, guard_repetition=False):
        import gc

        import torch

        try:
            return self._infer(prompt, image, guard_repetition)
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    def _infer(self, prompt, image, guard_repetition=False):
        import torch
        from PIL import Image
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        name = "Qwen/Qwen2.5-" + ("VL-" if image else "") + "7B-Instruct"
        proc = (AutoProcessor if image else AutoTokenizer).from_pretrained(
            name, token=False
        )
        model = (
            Qwen2_5_VLForConditionalGeneration if image else AutoModelForCausalLM
        ).from_pretrained(name, **qwen_options(torch, BitsAndBytesConfig))
        if self.lora and not image:
            model.load_adapter(str(self.lora))
        model.eval()
        content = (
            [{"type": "image"}, {"type": "text", "text": prompt}] if image else prompt
        )
        messages = [{"role": "user", "content": content}]
        if self.system_prompt and not image:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        text = proc.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = proc(
            text=[text],
            return_tensors="pt",
            **({"images": [Image.open(image).convert("RGB")]} if image else {}),
        ).to("cuda")
        generation = {}
        if self.lora and guard_repetition:
            # Only the retry uses the reduced training schema. Prevent a long
            # repeated fragment from consuming the entire JSON output window.
            generation["no_repeat_ngram_size"] = 24
        result = model.generate(
            **inputs, max_new_tokens=2048, do_sample=False, **generation
        )
        return proc.batch_decode(
            result[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0]


PROVIDERS = {"local_h100": LocalH100, "cloud_api": CloudAPI, "cli_agents": CLIAgents}


def generate_json(provider: Strategy, prompt, name, image=None):
    raw = provider.generate(
        prompt + "\nReturn only JSON matching " + json.dumps(schema(name)), image
    )
    return validate(json.loads(raw), name)
