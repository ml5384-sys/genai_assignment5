"""Run inference using the post-trained checkpoint."""
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from pydantic import BaseModel, StringConstraints
from typing import Annotated
from transformers import AutoModelForCausalLM, AutoTokenizer

from .formatting import MAX_NEW_TOKENS, TOP_K, format_reward, prompt_for


@asynccontextmanager
async def lifespan(app: FastAPI):
    checkpoint = os.environ.get("MODEL_DIR", "artifacts/rl-model")
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    app.state.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    app.state.model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True
    ).eval()
    yield


app = FastAPI(title="Assignment 5 · RL Text Generation", lifespan=lifespan)


class GenerateRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class GenerateResponse(BaseModel):
    answer: str
    format_reward: float
    format_matched: bool


@app.get("/health")
def health():
    return {"status": "ready"}


@app.post("/generate", response_model=GenerateResponse)
def generate(body: GenerateRequest, request: Request) -> GenerateResponse:
    tokenizer = request.app.state.tokenizer
    model = request.app.state.model
    inputs = tokenizer(prompt_for(body.question), return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=True,
            top_k=TOP_K,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
        )
    continuation = output[0, inputs.input_ids.shape[1]:]
    answer = tokenizer.decode(continuation, skip_special_tokens=True).strip()
    reward = format_reward(answer)
    return GenerateResponse(answer=answer, format_reward=reward, format_matched=reward == 1)
