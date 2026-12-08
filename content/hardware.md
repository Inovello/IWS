---
title: "The box"
slug: hardware
date: 2026-09-06
updated: 2026-12-08
summary: "The PC I measure on now, and the dual-Xeon server the September writeups were measured on."
---

New numbers on this site come from the current PC unless the writeup says otherwise. The September writeups were measured on the dual-Xeon server further down, which I sold on Nov 9, 2026.

## Current PC

| Component | Value |
|---|---|
| CPU | Intel Core i7-14700K |
| Host memory | 64 GB DDR5-6000, 2x 32 GB |
| GPU | NVIDIA RTX 5070, 12 GB |
| Storage | WD SN850X 2 TB |
| OS | Windows 11 |
| CUDA | 13.2, driver 621.24 |
| Inference | Strata day to day, llama.cpp for upstream work |

## The dual-Xeon server (sold Nov 9, 2026)

This was a used dual-socket Xeon workstation with two consumer GPUs bolted on, bought for the memory capacity rather than the compute. Everything below describes it as it was when the September writeups were measured.

### Specification

| Component | Value |
|---|---|
| CPU | 2x Intel Xeon E5-2696 v4 (Broadwell), 22 cores each, 44 cores / 88 threads total |
| Host memory | 192 GB DDR4-2133 ECC, 6x 32 GB quad-rank LRDIMMs (3 per socket, four SK Hynix and two Samsung), 188 GiB usable. Part 3 ran on four DIMMs while two were out |
| Measured memory bandwidth | Read: ~53 GB/s interleaved across both nodes, ~31 GB/s per node local. STREAM triad (read and write): ~38 GB/s interleaved, ~22 GB/s per node. 44 threads, one per core, remeasured 2026-09-10 |
| GPU | 2x NVIDIA RTX 3090, 24 GB each, 48 GB total, PCIe 3.0 x16 |
| GPU topology | One card per socket: GPU0 on NUMA node 0, GPU1 on NUMA node 1, no NVLink |
| OS | Ubuntu Server 24.04, kernel 6.8 |
| CUDA | Toolkit 12.0, driver 595.84 |
| Inference | llama.cpp (production), vLLM for the dense models, ik_llama.cpp built for comparison |
| Storage | NVMe for the model files (~1.2 GB/s single-threaded read measured during loads) |

### How the offload worked

The models I ran there were mixture-of-experts models much larger than 48 GB. The routed expert weights, which are most of the bytes, sat in host RAM. Attention, the recurrent layers, the shared expert, embeddings, and the output head sat on the GPUs, split by layer across the two cards.

During prefill, llama.cpp streamed each CPU-resident expert layer to the GPUs once per micro-batch, so prefill speed was bounded by PCIe 3.0 and by whether the host memory was pinned. During decode, each token gathered its ten active experts per layer from host RAM, so decode speed was bounded by memory latency and by how many of those gathers a GPU-side cache could absorb. The September writeups are mostly about moving those two bounds.

Two things about that box shaped every result:

- The two sockets were separate NUMA nodes and each GPU hung off a different one. Where a page landed in memory could be worth 35% of decode. Everything ran under `numactl --interleave=all` for the pinned buffers and `--numa distribute` for the compute threads.
- The quad-rank LRDIMMs ran hot. Without forced air over the DIMM banks the memory controller started throttling after a few minutes of sustained load, at a sensor reading of about 78 C. A fan was zip-tied over each bank after that, and the throttle counter read zero during the bandwidth measurement above. Part 2 of the Flash-Next writeups has the measurements.
