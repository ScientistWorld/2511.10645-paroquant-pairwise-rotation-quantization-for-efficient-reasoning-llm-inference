# Overview

- **Paper ID:** 2511.10645
- **Title:** ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference
- **Domain:** LLM post-training quantization
- **TL;DR:** ParoQuant improves 4-bit weight-only LLM quantization by making weights more quantization-friendly with a lightweight learned transform that keeps inference overhead close to fast linear-quantization baselines.

## Short Summary

The paper targets post-training quantization for large language models, with emphasis on reasoning models where quantization error can accumulate across long generated chains. Existing efficient weight-only methods such as AWQ are fast but can lose accuracy, while stronger rotation or vector-quantization methods often add substantial inference overhead. ParoQuant introduces a scaled pairwise rotation transform for each quantization group, optimizes it layer by layer, then quantizes transformed weights with 4-bit block-wise linear quantization. The reported result is a better accuracy and perplexity tradeoff: near-QTIP quality, stronger reasoning accuracy than AWQ, and only about 10% decoding-throughput overhead relative to AWQ.

## Key Results

- Under W4A16 linear quantization with group size 128, ParoQuant reports lower WikiText2 and C4 perplexity than AWQ across the main model set in Table 1.
- On reasoning tasks, ParoQuant reports an average 61.9% accuracy versus 59.5% for AWQ and 61.0% for QTIP in Table 2.
- On RTX A6000 decoding, ParoQuant reports about 2.2x geometric mean speedup over FP16, compared with 2.4x for AWQ and 1.7x for QTIP in Table 1.
