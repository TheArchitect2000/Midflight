"""Client for the large model: any OpenAI-compatible chat-completions endpoint."""
import json
import urllib.error
import urllib.request


class FallbackError(RuntimeError):
    pass


class OpenAICompatible:
    """Sends a request to an OpenAI-compatible endpoint (OpenAI, vLLM, Ollama, LiteLLM, Bedrock
    gateways and most hosted APIs). base_url ends before /chat/completions, e.g.
    https://api.openai.com/v1."""

    def __init__(self, base_url, model, api_key=None, timeout=120.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def __call__(self, messages, max_tokens=None):
        body = {"model": self.model, "messages": messages}
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            raise FallbackError(f"large model returned HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise FallbackError(f"large model unreachable: {e}") from None
        try:
            return out["choices"][0]["message"]["content"], out.get("usage") or {}
        except (KeyError, IndexError, TypeError):
            raise FallbackError("large model sent a response without choices[0].message.content") from None
