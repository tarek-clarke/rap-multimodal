"""Lazy, offline model adapters. Call only from an allocated LUMI worker."""
import json
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request

from .lumi import HOSTED, LOCAL, PROMPTS, scores

GENERATORS = {
    "gemma-e2b": "google/gemma-4-E2B-it",
    "gemma-e4b": "google/gemma-4-E4B-it",
    "gemma-12b": "google/gemma-4-12B-it",
    "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
    "minicpm": "openbmb/MiniCPM-o-4_5",
}
MODELS = {**GENERATORS, "qwen-embed": "Qwen/Qwen3-VL-Embedding-2B",
          "minilm": LOCAL, "whisper": "openai/whisper-large-v3",
          "tracks": "yolo11s.pt", "private-pro": HOSTED[0], "private-fast": HOSTED[1]}
QUESTION = ("Is there visible physical contact between two players in this frame? "
            "Reply with exactly YES, NO, or UNKNOWN if ambiguous.")


def answer(text):
    token = text.strip().upper().rstrip(".")
    if token not in {"YES", "NO", "UNKNOWN"}:
        raise ValueError("unexpected model output; refusing to guess")
    return {"YES": 1., "NO": 0., "UNKNOWN": None}[token]


def generator(name, path, reviewed):
    import torch
    if name == "minicpm":
        if not reviewed:
            raise ValueError("review the MiniCPM snapshot before enabling custom code")
        from transformers import AutoModel
        model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=True,
            attn_implementation="sdpa", torch_dtype=torch.bfloat16, init_vision=True,
            init_audio=False, init_tts=False).eval().cuda()

        def infer(image):
            msgs = [{"role": "user", "content": [image, QUESTION]}]
            return answer(model.chat(msgs=msgs, use_tts_template=False, enable_thinking=False,
                                     sampling=False, max_new_tokens=16))
        return infer

    import transformers as hf
    cls = getattr(hf, "AutoModelForMultimodalLM", None) or hf.AutoModelForImageTextToText
    processor = hf.AutoProcessor.from_pretrained(path, local_files_only=True)
    model = cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation="sdpa").eval().cuda()

    def infer(image):
        content = [{"type": "image", "image": image}, {"type": "text", "text": QUESTION}]
        batch = processor.apply_chat_template([{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt").to(model.device)
        tokens = model.generate(**batch, do_sample=False, max_new_tokens=16)
        return answer(processor.decode(tokens[0, batch["input_ids"].shape[1]:],
                                       skip_special_tokens=True))
    return infer


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def private_vector(model, port, item, role, api="cohere"):
    body = dict(model=model, inputs=[item], input_type=role, output_dimension=1024,
                embedding_types=["float"])
    endpoint = "v2/embed"
    if api == "vllm":
        endpoint = "v1/embeddings"
        body = dict(model=model, messages=[dict(role="user", content=item["content"])],
                    encoding_format="float", dimensions=1024)
    request = Request(f"http://127.0.0.1:{port}/{endpoint}", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=90) as reply:
        result = json.load(reply)
        vectors = ([d["embedding"] for d in result["data"]] if api == "vllm"
                   else result["embeddings"]["float"])
    if len(vectors) != 1 or len(vectors[0]) != 1024:
        raise ValueError("unexpected private embedding dimensions")
    return vectors[0]


def embedder(name, path, port, api="cohere"):
    if name == "qwen-embed":
        from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
        import torch
        encoder = Qwen3VLEmbedder(model_name_or_path=str(path), torch_dtype=torch.bfloat16,
                                  attn_implementation="sdpa")
        def vector(item, role):
            return encoder.process([item])[0].float().tolist()
    elif name == "minilm":
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(str(path), device="cuda:0", local_files_only=True)
        def vector(item, role):
            return encoder.encode(item["text"]).tolist()
    else:
        from .media import text_input
        def vector(item, role):
            data = text_input(item["text"]) if "text" in item else item["frame"]
            return private_vector(MODELS[name], port, data, role, api)
    anchors = [vector({"text": t}, "search_document") for t in PROMPTS[:2]]
    return lambda item: scores(anchors + [vector(item, "search_query")], 3)[0]
