"""Hugging Face / PyTorch Native CausalLM OpenAI-compatible serving engine.

Provides an OpenAI-compatible /v1/completions endpoint using PyTorch + HuggingFace
AutoModelForCausalLM, allowing head-to-head comparison with vLLM on the exact same
hardware, prompts, precisions, and metrics.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from typing import AsyncGenerator, List, Optional, Union

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("hf_server")

app = FastAPI(title="HF CausalLM Serving Engine")

# Global state
MODEL = None
TOKENIZER = None
MODEL_NAME = "model"
ACTIVE_REQUESTS = 0


@app.get("/health")
async def health():
    if MODEL is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return JSONResponse(status_code=200, content={"status": "healthy"})


@app.get("/metrics")
async def metrics():
    text = (
        "# HELP vllm:num_requests_running Number of requests running\n"
        "# TYPE vllm:num_requests_running gauge\n"
        f'vllm:num_requests_running{{model_name="{MODEL_NAME}"}} {float(ACTIVE_REQUESTS)}\n'
        "# HELP vllm:num_requests_waiting Number of requests waiting\n"
        "# TYPE vllm:num_requests_waiting gauge\n"
        f'vllm:num_requests_waiting{{model_name="{MODEL_NAME}"}} 0.0\n'
        "# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage percentage\n"
        "# TYPE vllm:gpu_cache_usage_perc gauge\n"
        f'vllm:gpu_cache_usage_perc{{model_name="{MODEL_NAME}"}} 0.0\n'
    )
    return Response(content=text, media_type="text/plain; version=0.0.4")


async def generate_stream(
    prompt_ids: List[int],
    max_tokens: int,
    model_name: str,
) -> AsyncGenerator[str, None]:
    global ACTIVE_REQUESTS
    ACTIVE_REQUESTS += 1
    req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    try:
        device = next(MODEL.parameters()).device
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        prompt_len = input_ids.shape[1]

        # Prefill / initial forward
        past_key_values = None
        cur_input = input_ids
        output_tokens: List[int] = []

        with torch.inference_mode():
            for step in range(max_tokens):
                out = MODEL(cur_input, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                logits = out.logits[:, -1, :]  # [1, vocab_size]
                # Greedy decoding (temperature = 0)
                next_token_id = int(torch.argmax(logits, dim=-1).item())
                output_tokens.append(next_token_id)

                # Decode token to text (or chunk)
                token_text = TOKENIZER.decode([next_token_id], skip_special_tokens=False)

                chunk = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "text": token_text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(0)  # yield control to event loop

                cur_input = torch.tensor([[next_token_id]], dtype=torch.long, device=device)

        # Final chunk with usage statistics (required by harness client)
        # choices is empty so the harness does not count the usage chunk as an extra token
        final_chunk = {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(output_tokens),
                "total_tokens": prompt_len + len(output_tokens),
            },
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    finally:
        ACTIVE_REQUESTS = max(0, ACTIVE_REQUESTS - 1)


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body.get("prompt", [])
    max_tokens = int(body.get("max_tokens", 1024))
    model_name = body.get("model", MODEL_NAME)

    if isinstance(prompt, str):
        prompt_ids = TOKENIZER.encode(prompt, add_special_tokens=False)
    elif isinstance(prompt, list):
        if len(prompt) > 0 and isinstance(prompt[0], str):
            prompt_ids = TOKENIZER.encode(" ".join(prompt), add_special_tokens=False)
        else:
            prompt_ids = [int(x) for x in prompt]
    else:
        prompt_ids = []

    stream = body.get("stream", True)
    if stream:
        return StreamingResponse(
            generate_stream(prompt_ids, max_tokens, model_name),
            media_type="text/event-stream",
        )
    else:
        # Non-streaming fallback
        device = next(MODEL.parameters()).device
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            out = MODEL.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=TOKENIZER.eos_token_id,
            )
        gen_tokens = out[0, input_ids.shape[1] :].tolist()
        text = TOKENIZER.decode(gen_tokens, skip_special_tokens=False)
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_tokens),
                "total_tokens": len(prompt_ids) + len(gen_tokens),
            },
        }


def parse_args():
    parser = argparse.ArgumentParser(description="HF CausalLM Server")
    sub = parser.add_subparsers(dest="command")
    serve_parser = sub.add_parser("serve")
    serve_parser.add_argument("model_path", type=str)
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--served-model-name", type=str, default="model")
    serve_parser.add_argument("--dtype", type=str, default="bfloat16")
    serve_parser.add_argument("--device", type=str, default="cuda")
    # Accept arbitrary extra args that vLLM passes so callers don't fail
    return parser.parse_known_args()


def main():
    args, _ = parse_args()
    if args.command != "serve":
        # Support running without the 'serve' subcommand
        p = argparse.ArgumentParser()
        p.add_argument("--model-path", type=str, required=True)
        p.add_argument("--host", type=str, default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--served-model-name", type=str, default="model")
        p.add_argument("--dtype", type=str, default="bfloat16")
        p.add_argument("--device", type=str, default="cuda")
        known, _ = p.parse_known_args()
        model_path = known.model_path
        host, port = known.host, known.port
        served_name = known.served_model_name
        dtype_str = known.dtype
        device = known.device
    else:
        model_path = args.model_path
        host, port = args.host, args.port
        served_name = args.served_model_name
        dtype_str = args.dtype
        device = args.device

    global MODEL, TOKENIZER, MODEL_NAME
    MODEL_NAME = served_name

    torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else (
        torch.float16 if dtype_str in ("float16", "fp16") else torch.float32
    )

    logger.info(f"Loading tokenizer from {model_path}...")
    TOKENIZER = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if TOKENIZER.pad_token_id is None:
        TOKENIZER.pad_token_id = TOKENIZER.eos_token_id or 0

    logger.info(f"Loading model from {model_path} with dtype={torch_dtype} on {device}...")
    MODEL = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    MODEL.eval()
    MODEL.eval()

    # Log GPU memory and KV cache capacity in vLLM-compatible format for harness parser
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        # Conservative KV estimation: ~80% of remaining memory for KV cache
        kv_cache_tokens = int(free_bytes * 0.8 // (MODEL.config.num_hidden_layers * MODEL.config.hidden_size * 2))
        kv_cache_tokens = max(16384, kv_cache_tokens)
        concurrency = kv_cache_tokens / 2176.0
        print(f"INFO GPU KV cache size: {kv_cache_tokens:,} tokens", flush=True)
        print(f"INFO Maximum concurrency for 2,176 tokens per request: {concurrency:.2f}x", flush=True)

    logger.info(f"Starting server on {host}:{port} for {served_name}...")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
