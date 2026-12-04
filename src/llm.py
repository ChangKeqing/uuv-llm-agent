"""LLM clients with full logging (model id, decoding settings, prompts, raw outputs, usage, latency, cost)."""
from __future__ import annotations
import json, os, re, time, hashlib, threading
import requests

PRICES = {  # USD per million tokens (Claude pricing page, checked 2026-12-02 via secondary sources)
    "claude-sonnet-5-5": (2.0, 10.0),
}
_lock = threading.Lock()


class CallLog:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(self, rec):
        with _lock, open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def extract_json(text):
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    # several objects (e.g. a self-correction after the first one): keep the LAST complete object
    dec, objs, i = json.JSONDecoder(), [], 0
    while True:
        i = t.find("{", i)
        if i < 0:
            break
        try:
            o, end = dec.raw_decode(t, i)
            if isinstance(o, dict):
                objs.append(o)
            i = end
        except Exception:
            i += 1
    return objs[-1] if objs else None


class Claude:
    def __init__(self, model="claude-sonnet-5-5", log: CallLog = None, max_tokens=1800):
        import anthropic
        key = open(os.path.expanduser("~/.secrets/anthropic")).read().strip()
        self.c = anthropic.Anthropic(api_key=key, max_retries=6)
        self.model, self.log, self.max_tokens = model, log, max_tokens
        self.settings = dict(provider="anthropic", model=model, max_tokens=max_tokens,
                             temperature="provider default (parameter not exposed by API for this model)",
                             extended_thinking="off (default)")
        self.spent = 0.0

    def chat(self, system, messages, tag=""):
        t0 = time.time()
        r = self.c.messages.create(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages)
        dt = time.time() - t0
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        pin, pout = PRICES[self.model]
        cost = r.usage.input_tokens / 1e6 * pin + r.usage.output_tokens / 1e6 * pout
        self.spent += cost
        if self.log:
            self.log.write(dict(tag=tag, ts=t0, latency_s=dt, model_returned=r.model, settings=self.settings,
                                system_sha=hashlib.sha256(system.encode()).hexdigest()[:12],
                                messages=messages, output=text, stop=r.stop_reason,
                                usage=dict(inp=r.usage.input_tokens, out=r.usage.output_tokens), cost=cost))
        return text, dt, dict(inp=r.usage.input_tokens, out=r.usage.output_tokens, cost=cost)


class LocalLlama:
    """llama.cpp server (OpenAI-compatible); Qwen3.5-4B Q4_K_M, temperature 0, thinking disabled."""

    def __init__(self, url="http://127.0.0.1:8088", model_name="Qwen3.5-4B-Q4_K_M.gguf", log: CallLog = None,
                 max_tokens=700, meta=None):
        self.url, self.log, self.max_tokens = url, log, max_tokens
        self.settings = dict(provider="llama.cpp server", model=model_name, temperature=0.0, top_k=1,
                             max_tokens=max_tokens, enable_thinking=False, response_format="json_object",
                             **(meta or {}))
        self.spent = 0.0

    def chat(self, system, messages, tag=""):
        t0 = time.time()
        body = dict(messages=[{"role": "system", "content": system}] + messages, temperature=0.0, top_k=1,
                    max_tokens=self.max_tokens, response_format={"type": "json_object"},
                    chat_template_kwargs={"enable_thinking": False}, cache_prompt=True)
        for attempt in range(20):   # server restarts / model loading: wait and retry (logged attempts only on success)
            try:
                r = requests.post(self.url + "/v1/chat/completions", json=body, timeout=1800).json()
                if "choices" in r:
                    break
            except requests.exceptions.RequestException:
                pass
            time.sleep(15)
        else:
            raise RuntimeError("llama server unavailable")
        dt = time.time() - t0
        text = r["choices"][0]["message"]["content"]
        u = r.get("usage", {})
        if self.log:
            self.log.write(dict(tag=tag, ts=t0, latency_s=dt, model_returned=r.get("model"), settings=self.settings,
                                system_sha=hashlib.sha256(system.encode()).hexdigest()[:12], messages=messages,
                                output=text, timings=r.get("timings"),
                                usage=dict(inp=u.get("prompt_tokens"), out=u.get("completion_tokens")), cost=0.0))
        return text, dt, dict(inp=u.get("prompt_tokens"), out=u.get("completion_tokens"), cost=0.0)
