import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import vera
from vera.llm import get_llm
from vera.llm.openai_compat import OpenAICompatibleLLM


class _Handler(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.requests.append((self.path, dict(self.headers), body))
        if body["model"] == "broken":
            self.send_response(500); self.end_headers(); self.wfile.write(b"boom"); return
        out = {"model": body["model"], "choices": [{"message": {"content": "Keystone Paving contributed $114,001 [E1][T1]."}}],
               "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_backend(server, public_works):
    llm = OpenAICompatibleLLM("qwen2.5:7b", base_url=server, api_key="sk-test")
    ex = vera.VERA(llm=llm).explain(public_works)
    path, headers, body = _Handler.requests[-1]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer sk-test"
    assert body["temperature"] == 0.0 and body["max_tokens"] == 200 and body["messages"][0]["role"] == "system"
    assert "$114,001" in ex.text and ex.usage["prompt_tokens"] == 11 and ex.backend == "qwen2.5:7b"


def test_http_errors_are_reported(server):
    with pytest.raises(RuntimeError, match="HTTP 500"):
        OpenAICompatibleLLM("broken", base_url=server).chat([{"role": "user", "content": "hi"}])


def test_spec_strings(server):
    assert get_llm(None) is None and get_llm("none") is None and get_llm("template") is None
    llm = get_llm(f"openai:my-model@{server}")
    assert isinstance(llm, OpenAICompatibleLLM) and llm.model == "my-model" and llm.base_url == server
    with pytest.raises(ValueError):
        get_llm("bard:foo")
    with pytest.raises((FileNotFoundError, ImportError)):
        get_llm("llama-cpp:/no/such/model.gguf")


def test_callable_and_scripted():
    llm = vera.CallableLLM(lambda m, n: f"{len(m)} messages, {n} tokens", name="echo")
    assert llm.chat([{"role": "user", "content": "x"}], 5).text == "1 messages, 5 tokens"
    s = vera.ScriptedLLM(["a"])
    assert s.chat([]).text == "a"
    with pytest.raises(RuntimeError):
        s.chat([])
