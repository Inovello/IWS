---
title: "Inovello"
tagline: "Running models on hardware that shouldn't run them. Writing down what it costs."
# DRAFT, Evans to reword: the automation sentence in the first paragraph (added Dec 2026).
---

I'm Evans. I build automation systems for a living. Outside that, I run language models locally, now on an i7-14700K with an RTX 5070 (12 GB) and 64 GB of DDR5. Day to day I run Qwen4 35B-A3B at UD-Q4_K_XL on Strata, and I use llama.cpp for upstream work. A mixture-of-experts model that doesn't fit in VRAM keeps its expert weights in host memory, and the interesting work happens in the gap.

Before that I ran them on a dual-Xeon server with two RTX 3090s and 192 GB of DDR4, which I sold on Nov 9, 2026. The September writeups were measured on it.

What I publish is measurements: what a change did to decode and prefill, what broke, and what it took to find out. The code I've sent upstream to llama.cpp came out of the same runs.
