"""One chat turn against a local llama-server, with the thinking mode set by EVAL_THINK:
  closed (default)  the prompt ends in an empty thinking block, so the model answers directly. GLM-5.4's template has no
                    off switch; it writes past turns as <think></think>, which is the form used here.
  low | high | max  the model thinks first, at that effort; only the text after </think> is scored."""
import json, os, urllib.request
THINK = os.environ.get("EVAL_THINK", "closed")
ROOM = int(os.environ.get("EVAL_THINK_TOKENS", "4096"))   # extra tokens for the thinking itself
def post(port, path, body, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
def chat(port, msg, n):
    """returns (answer, finished): finished is False when the token limit cut the reply off"""
    effort = "low" if THINK == "closed" else THINK
    p = post(port, "/apply-template", {"messages": [{"role": "user", "content": msg}],
             "chat_template_kwargs": {"reasoning_effort": effort}})["prompt"]
    assert p.rstrip().endswith("<think>"), "unexpected end of prompt: " + p[-40:]
    if THINK == "closed": p = p.rstrip() + "</think>"
    ids = post(port, "/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"]
    r = post(port, "/completion", {"prompt": ids, "n_predict": n + (0 if THINK == "closed" else ROOM), "temperature": 0,
             "cache_prompt": False})
    t = r["content"]
    if THINK != "closed": t = t.split("</think>", 1)[1] if "</think>" in t else ""
    return t.strip(), r.get("stop_type") != "limit"
