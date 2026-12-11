"""Reconstruct the Module 9 policy and post-train with REINFORCE."""
import json
import os
import statistics
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .formatting import MAX_NEW_TOKENS, TOP_K, format_reward, prompt_for


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = os.getenv("GPT2_BASE", "openai-community/gpt2")
    tok = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source).to(device)
    model.requires_grad_(False)
    model.transformer.h[-1].requires_grad_(True)
    model.transformer.ln_f.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    print("Trainable parameters:", sum(p.numel() for p in params))

    rows = json.loads(Path(__file__).with_name("nectar_subset.json").read_text())
    train_ids = [0, 7, 8, 13, 15, 16, 22, 24, 25, 26, 28, 31, 33, 34, 35, 43]
    valid_ids = [36, 42, 46, 47]

    def qa_loss(index):
        row = rows[str(index)]
        prompt = tok.encode(row["prompt"].rstrip())[-64:]
        answer = row["answer"].strip()
        tokens = tok.encode(" " + answer) + [tok.eos_token_id]
        ids = torch.tensor([prompt + tokens[:64]], device=device)
        labels = ids.clone()
        labels[:, :len(prompt)] = -100
        return model(ids, labels=labels, use_cache=False).loss

    model.train()
    sft = torch.optim.AdamW(params, lr=8e-5)
    for epoch in range(2):
        for index in train_ids:
            sft.zero_grad()
            loss = qa_loss(index)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            sft.step()
    model.eval()
    with torch.no_grad():
        print("Held-out mean per-example QA loss:", round(statistics.mean(
            qa_loss(i).item() for i in valid_ids), 3))

    train = ["What is gravity?", "Why do plants need light?", "What is a river?",
             "What do bees collect?", "What is an island?", "What is an orbit?",
             "Why do we use umbrellas?", "What is a battery?"]
    test = ["Why do birds have feathers?", "What is a thermometer?",
            "Why do people wear helmets?", "What is a compass?"]

    @torch.no_grad()
    def sample(question, n):
        prompt = tok.encode(prompt_for(question), return_tensors="pt").to(device)
        prompt = prompt.repeat(n, 1)
        inputs, cache = prompt, None
        active = torch.ones(n, dtype=torch.bool, device=device)
        steps, masks = [], []
        for _ in range(MAX_NEW_TOKENS):
            out = model(inputs, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            values, indices = out.logits[:, -1].topk(TOP_K)
            choice = torch.multinomial(values.softmax(-1), 1)
            inputs = indices.gather(-1, choice)
            steps.append(inputs)
            masks.append(active)
            active = active & inputs[:, 0].ne(tok.eos_token_id)
            if not active.any():
                break
        actions, mask = torch.cat(steps, 1), torch.stack(masks, 1)
        texts = [tok.decode(a[m], skip_special_tokens=True) for a, m in zip(actions, mask)]
        return prompt, actions, mask, texts

    def evaluate(label):
        torch.manual_seed(2026)
        scores = []
        for question in test:
            texts = sample(question, 8)[-1]
            scores.extend(map(format_reward, texts))
            print(question, repr(texts[0].strip()))
        result = (statistics.mean(scores), scores.count(1.0), len(scores))
        print(label, "mean reward / full matches / total:", result)
        return result

    before = evaluate("Before RL")

    torch.manual_seed(42)
    optimizer = torch.optim.AdamW(params, lr=6e-5)
    for step in range(48):
        prompt, actions, mask, texts = sample(train[step % len(train)], 6)
        scores = torch.tensor(list(map(format_reward, texts)), device=device)
        advantages = scores - (scores.sum() - scores) / (len(scores) - 1)
        ids = torch.cat([prompt, actions], dim=1)
        logits = model(ids[:, :-1], use_cache=False).logits[:, prompt.size(1)-1:]
        selected = logits.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        log_probs = selected - logits.topk(TOP_K).values.logsumexp(-1)
        loss = -(advantages * (log_probs * mask).sum(-1)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if (step + 1) % 12 == 0:
            print("Update", step + 1, "batch mean reward", round(scores.mean().item(), 3))

    after = evaluate("After RL")


    checkpoint = Path(os.environ.get("MODEL_DIR", "artifacts/rl-model"))
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    metrics = {"before": before, "after": after}
    (checkpoint / "evaluation.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
