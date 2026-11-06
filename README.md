# ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.10645"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.10645-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.10645](https://arxiv.org/abs/2511.10645) |
|:---|:---|
| **Domain** | LLM post-training quantization |
| **TL;DR** | ParoQuant improves 4-bit weight-only LLM quantization by making weights more quantization-friendly with a lightweight learned transform that keeps inference overhead close to fast linear-quantization baselines. |

## Summary

The paper targets post-training quantization for large language models, with emphasis on reasoning models where quantization error can accumulate across long generated chains. Existing efficient weight-only methods such as AWQ are fast but can lose accuracy, while stronger rotation or vector-quantization methods often add substantial inference overhead. ParoQuant introduces a scaled pairwise rotation transform for each quantization group, optimizes it layer by layer, then quantizes transformed weights with 4-bit block-wise linear quantization. The reported result is a better accuracy and perplexity tradeoff: near-QTIP quality, stronger reasoning accuracy than AWQ, and only about 10% decoding-throughput overhead relative to AWQ.

## Problem

Can a post-training quantization method compress pretrained LLM weights to low-bit representations while preserving model quality and keeping decoding overhead small? The central challenge is that weight outliers widen the quantization range within each group, increasing error. This is especially damaging for reasoning models and long generation because small per-step errors can accumulate across many decoded tokens.

## The paper's method

ParoQuant is a post-training quantization method for LLMs that applies a learned scaled pairwise rotation transform before 4-bit block-wise linear weight quantization. Its key contribution is the transform design: combine per-channel scaling with multiple independent Givens-rotation layers inside each quantization group, so outliers are reduced while the inverse transform remains cheap to apply to activations at inference time.

## Key results of the paper

- Under W4A16 linear quantization with group size 128, ParoQuant reports lower WikiText2 and C4 perplexity than AWQ across the main model set in Table 1.
- On reasoning tasks, ParoQuant reports an average 61.9% accuracy versus 59.5% for AWQ and 61.0% for QTIP in Table 2.
- On RTX A6000 decoding, ParoQuant reports about 2.2x geometric mean speedup over FP16, compared with 2.4x for AWQ and 1.7x for QTIP in Table 1.

## Run it

```bash
pip install sciworld
sw research 2511.10645 --mode innovate --agent claude-code
sw evaluate 2511.10645
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

