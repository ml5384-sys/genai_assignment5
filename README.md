# Assignment 5 — Reinforcement Learning for Text Generation

[Assignment5.ipynb](Assignment5.ipynb) contains the experiment, recorded outputs, and full solutions for both reinforcement-learning theory questions.

## Model and training

The original Module 9 checkpoint was unavailable for the recorded experiment. The notebook reconstructs the class activity on a small scale by adapting GPT-2 to Nectar question–answer pairs. It then applies REINFORCE with a leave-one-out baseline and a format reward. The desired answer has one line, 5–15 English words, a capital initial letter, and a final period. Each satisfied condition contributes 0.25. The comparison measures format adherence on four held-out questions and does not measure factual accuracy.

The training script reproduces both stages and writes a complete Hugging Face checkpoint, tokenizer, and evaluation metrics to `artifacts/rl-model/`. The packaged subset contains the highest-ranked responses for the training and validation row IDs recorded in the notebook. Source: [Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar), [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0), subject to the additional use condition in the dataset card.

## Docker training results

The CPU build completed 48 REINFORCE updates. Each condition used 32 generated answers (8 for each of 4 held-out questions).

| Condition | Mean format reward | Full matches |
| --- | ---: | ---: |
| Before RL | 0.53125 | 0/32 |
| After RL | 0.546875 | 1/32 |

The gain was small and most continuations still missed at least one criterion. The notebook also preserves the original executed run, which reported a separate set of scores.

## Build and serve with Docker

The image build downloads the public GPT-2 weights and runs CPU training. Allow several minutes and a few GB of disk space. The resulting container serves the checkpoint without network access to Hugging Face. A build behind a TLS-inspecting proxy can pass its trust bundle with `docker build --secret id=build_ca,src=/path/to/ca-bundle.pem -t assignment5 .`.

```sh
docker build -t assignment5 .
docker run --rm -p 8000:8000 assignment5
```

```sh
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is a compass?"}'
```

`POST /generate` samples a raw continuation from the post-trained checkpoint. The response provides the answer, its format reward, and a Boolean indicating whether it passed all four checks. Sampling means the response can vary between requests. The interactive API documentation is available at `http://localhost:8000/docs`.

## Train and serve outside Docker

Use Python 3.11 or 3.12 in a virtual environment.

```sh
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m assignment5.train
uvicorn assignment5.api:app
```

`GPT2_BASE` optionally points to a local GPT-2 base model for training. `MODEL_DIR` selects the output directory for training and the checkpoint directory for serving.
