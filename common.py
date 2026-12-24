"""Shared helpers for HW3: tool-calling LoRA.

Pure-Python parts (prompt building, parsing, I/O) do not import torch/transformers,
so they can be unit-tested on CPU without the ML stack.
"""
import json
import os
import random
import re
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-0.8B"
# Generation cap shared by train-time dev eval, predict.py and pipeline runs.
MAX_NEW_TOKENS = 512

# Qwen3.5 text layers: 18 Gated DeltaNet layers + 6 attention layers + MLP in all 24.
ATTENTION_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",  # classic attention layers
    "in_proj_qkv", "in_proj_z", "out_proj",  # Gated DeltaNet layers
]
MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]

SYSTEM_PROMPT = (
    "You are a function-calling assistant. You are given a user query and a list of "
    "available tools.\nReply with ONLY a JSON list of calls, each of the form "
    '{"name": <tool name>, "arguments": {<parameter>: <value>}}.\n'
    "If none of the tools fits the query, reply with an empty list: []\n"
    "Do not add explanations."
)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_target_modules(name):
    if name == "attention":
        return list(ATTENTION_TARGETS)
    if name == "all":
        return list(ATTENTION_TARGETS) + list(MLP_TARGETS)
    return [m.strip() for m in name.split(",") if m.strip()]


def tools_json(tools):
    return json.dumps(tools, ensure_ascii=False)


def build_user_content(row):
    return f"Tools:\n{tools_json(row['tools'])}\n\nQuery: {row['query']}"


def gold_answer_text(row):
    return json.dumps(row.get("answers", []), ensure_ascii=False, separators=(",", ":"))


def select_few_shot(rows, k=3):
    """Deterministic diverse few-shot selection from train: one 1-call, 2-call, 3-call example."""
    chosen = []
    used = set()
    for desired in (1, 2, 3, 1, 2):
        if len(chosen) >= k:
            break
        for r in rows:
            if r["id"] in used:
                continue
            if len(r.get("answers", [])) == desired:
                chosen.append(r)
                used.add(r["id"])
                break
    for r in rows:
        if len(chosen) >= k:
            break
        if r["id"] not in used:
            chosen.append(r)
            used.add(r["id"])
    return chosen[:k]


def build_no_tool_rows(rows, n, seed=42):
    """Synthesize no-tool examples from real rows (deterministic).

    For each selected row, remove every tool whose name appears in the gold
    answers and set answers to []; other (distractor) tools are kept. Only rows
    that still have at least one distractor tool after removal are eligible,
    matching the dev/test no-tool distribution.
    """
    if n <= 0:
        return []
    rng = random.Random(seed)
    eligible = []
    for r in rows:
        called = {a.get("name") for a in r.get("answers", [])}
        if any(t.get("name") not in called for t in r.get("tools", [])):
            eligible.append(r)
    if not eligible:
        return []
    picked = rng.sample(eligible, min(n, len(eligible)))
    out = []
    for idx, r in enumerate(picked):
        called = {a.get("name") for a in r.get("answers", [])}
        remaining = [t for t in r.get("tools", []) if t.get("name") not in called]
        out.append({
            "id": f"{r['id']}_notool_{idx}",
            "query": r["query"],
            "tools": remaining,
            "answers": [],
        })
    return out


def build_messages(row, few_shot_rows=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in few_shot_rows or []:
        messages.append({"role": "user", "content": build_user_content(shot)})
        messages.append({"role": "assistant", "content": gold_answer_text(shot)})
    messages.append({"role": "user", "content": build_user_content(row)})
    return messages


def apply_chat_template(tokenizer, messages, add_generation_prompt):
    """Apply the tokenizer chat template, disabling thinking mode when supported."""
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _normalize_calls_obj(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get("calls"), list):
            obj = obj["calls"]
        elif "name" in obj and ("arguments" in obj or "args" in obj):
            obj = [obj]
        else:
            return None
    if not isinstance(obj, list):
        return None
    calls = []
    for item in obj:
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        if "arguments" in item:
            args = item["arguments"]
        elif "args" in item:
            args = item["args"]
        else:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        if not isinstance(args, dict):
            return None
        calls.append({"name": name, "arguments": args})
    return calls


def parse_calls(text):
    """Extract and validate a top-level JSON list of calls from model output.

    Only a genuine top-level JSON array/object is accepted (optionally wrapped in
    a single markdown fence). Prose around it or a call nested inside malformed
    JSON is rejected (returns None). Returns None if malformed.
    """
    if not isinstance(text, str):
        return None
    cand = text.strip()
    if not cand:
        return None
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n?(.*?)\r?\n?```", cand, flags=re.S)
    if fence:
        cand = fence.group(1).strip()
    if not cand or cand[0] not in "[{":
        return None
    try:
        obj = json.loads(cand)
    except Exception:
        return None
    return _normalize_calls_obj(obj)


def json_array_closed(text):
    """True if text begins with a JSON array/object that is syntactically closed.

    Brackets in prose (text not starting with a JSON opener, optionally after an
    opening code fence) never trigger this: stopping must not fire on them.
    """
    if not isinstance(text, str):
        return False
    t = text.lstrip()
    if t.startswith("```"):
        nl = t.find("\n")
        if nl >= 0:
            t = t[nl + 1:].lstrip()
        else:
            t = t[3:]
            if t.lower().startswith("json"):
                t = t[4:]
            t = t.lstrip()
    if not t or t[0] not in "[{":
        return False
    depth = 0
    started = False
    in_str = False
    esc = False
    for ch in t:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            started = True
        elif ch in "]}":
            if not started:
                return False
            depth -= 1
            if depth < 0:
                return False
            if depth == 0:
                return True
    return False


# ------------------------- ML stack (imported lazily) -------------------------

def get_torch():
    import torch
    return torch


def load_tokenizer(model_id=MODEL_ID):
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side != "right":
        tokenizer.padding_side = "right"
    return tokenizer


def load_causal_lm(model_id=MODEL_ID, dtype=None, quantization_config=None,
                   device_map=None, trust_remote_code=True):
    from transformers import AutoModelForCausalLM
    kwargs = {}
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    if device_map is not None:
        kwargs["device_map"] = device_map
    if dtype is None:
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    attempts = [dict(kwargs, torch_dtype=dtype), dict(kwargs, dtype=dtype)]
    last_exc = None
    for kw in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except (TypeError, ValueError) as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "torch_dtype" not in msg and "dtype" not in msg and "unexpected keyword" not in msg:
                raise
    if "trust_remote_code" in kwargs:
        for kw in attempts:
            kw.pop("trust_remote_code", None)
            try:
                return AutoModelForCausalLM.from_pretrained(model_id, **kw)
            except (TypeError, ValueError) as exc:
                last_exc = exc
    raise last_exc


def resolve_dtype(name):
    torch = get_torch()
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def load_inference_model(adapter, model_id=MODEL_ID, dtype_name="float16", device=None):
    """Load base model + optional PEFT adapter for prediction."""
    torch = get_torch()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(dtype_name) if device != "cpu" else torch.float32
    model = load_causal_lm(model_id, dtype=dtype)
    if adapter and str(adapter).lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return model, load_tokenizer(model_id), device


def chat_eos_token_ids(tokenizer):
    ids = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, (list, tuple)):
        ids.extend(int(x) for x in eos if isinstance(x, int))
    unk = getattr(tokenizer, "unk_token_id", None)
    for tok in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
        except Exception:
            continue
        if isinstance(tid, int) and tid != unk and tid not in ids:
            ids.append(tid)
    return ids or None


try:
    from transformers import StoppingCriteria as _TransformersStoppingCriteria
except Exception:  # keep common.py importable without the ML stack for CPU tests
    class _TransformersStoppingCriteria:
        pass


class JsonStoppingCriteria(_TransformersStoppingCriteria):
    """Stops a row once its generated text contains a complete JSON array/object."""

    def __init__(self, tokenizer, prompt_len):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        torch = get_torch()
        generated = input_ids[:, self.prompt_len:]
        done = []
        for row in generated:
            text = self.tokenizer.decode(row, skip_special_tokens=True)
            done.append(json_array_closed(text))
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def generate_texts(model, tokenizer, prompts, batch_size=16, max_new_tokens=MAX_NEW_TOKENS,
                   do_sample=False, temperature=1.0, top_p=1.0, max_prompt_length=2048,
                   device=None, stop_on_json=True, seed=None):
    """Batched text generation; sorts by length for speed, returns outputs in input order."""
    torch = get_torch()
    if device is None:
        device = next(model.parameters()).device
    results = [None] * len(prompts)
    old_side = tokenizer.padding_side
    old_trunc_side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": chat_eos_token_ids(tokenizer),
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    try:
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idxs = order[start:start + batch_size]
                batch_prompts = [prompts[i] for i in idxs]
                inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=max_prompt_length,
                                   add_special_tokens=False)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                prompt_len = inputs["input_ids"].shape[1]
                criteria = []
                if stop_on_json:
                    criteria = [JsonStoppingCriteria(tokenizer, prompt_len)]
                out = model.generate(
                    **inputs,
                    stopping_criteria=criteria,
                    **gen_kwargs,
                )
                for j, orig_i in enumerate(idxs):
                    gen_ids = out[j, prompt_len:]
                    results[orig_i] = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    finally:
        tokenizer.padding_side = old_side
        tokenizer.truncation_side = old_trunc_side
    return results


def predict_rows(model, tokenizer, rows, batch_size=16, max_new_tokens=MAX_NEW_TOKENS,
                 few_shot_rows=None, device=None, max_prompt_length=2048):
    prompts = [
        apply_chat_template(tokenizer, build_messages(r, few_shot_rows), add_generation_prompt=True)
        for r in rows
    ]
    texts = generate_texts(
        model, tokenizer, prompts, batch_size=batch_size, max_new_tokens=max_new_tokens,
        do_sample=False, max_prompt_length=max_prompt_length, device=device, stop_on_json=True,
    )
    out = []
    for row, text in zip(rows, texts):
        out.append({"id": row["id"], "calls": parse_calls(text), "_raw": text})
    return out


def encode_chat_example(tokenizer, messages, max_length=1536):
    """Tokenize a chat example with loss only on the final assistant answer."""
    full_text = apply_chat_template(tokenizer, messages, add_generation_prompt=False)
    prompt_text = apply_chat_template(tokenizer, messages[:-1], add_generation_prompt=True)
    if not full_text.startswith(prompt_text):
        end = tokenizer.eos_token or ""
        answer = messages[-1]["content"] if isinstance(messages[-1].get("content"), str) else ""
        full_text = prompt_text + answer + end
    answer_text = full_text[len(prompt_text):]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    if not answer_ids:
        fallback = str(messages[-1].get("content", "")) + (tokenizer.eos_token or "")
        answer_ids = tokenizer(fallback, add_special_tokens=False)["input_ids"]
    if len(answer_ids) >= max_length:
        answer_ids = answer_ids[:max_length]
    room = max_length - len(answer_ids)
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:] if room > 0 else []
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + list(answer_ids)
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def build_config(cls, **kwargs):
    """Instantiate a dataclass config, silently dropping unsupported TRL fields."""
    from dataclasses import fields
    try:
        allowed = {f.name for f in fields(cls)}
    except TypeError:
        return cls(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    dropped = sorted(set(kwargs) - set(filtered))
    if dropped:
        print(f"[config] {cls.__name__}: ignoring unsupported fields {dropped}")
    return cls(**filtered)


def make_trainer(cls, **kwargs):
    """Instantiate a TRL trainer, adapting tokenizer/processing_class kwarg names."""
    import inspect
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if "processing_class" in params and "tokenizer" not in params:
        if "tokenizer" in kwargs:
            kwargs["processing_class"] = kwargs.pop("tokenizer")
    if "tokenizer" not in params and "processing_class" not in params:
        kwargs.pop("tokenizer", None)
        kwargs.pop("processing_class", None)
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return cls(**kwargs)


def filter_dataclass_kwargs(cls, kwargs):
    from dataclasses import fields
    try:
        allowed = {f.name for f in fields(cls)}
    except TypeError:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in allowed}
