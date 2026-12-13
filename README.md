# Beyond Context Compaction: Running 1–2 Million Tokens of Verbatim AI Memory on a Single 24 GB GPU
<img width="1752" height="2336" alt="Helix Memory" src="https://github.com/user-attachments/assets/40a71410-0bd2-477f-9f0b-d5fe062311f1" />

**How Elastic KV Shelving and Pre-RoPE Indexing Turn Finite VRAM into Continuous Working Memory**

---

## Abstract

Most long AI coding and research sessions hit the exact same wall after a few hours: the context window fills up, the application pauses to "compact the conversation," and the agent comes back with partial amnesia. While summarizing old messages into a few paragraphs works for casual chat, context compaction is destructive for software engineering and multi-day technical workflows. The moment a summary rounds off a memory offset, drops a compiler constraint, or forgets *why* an approach failed hours earlier, the model begins breaking code it already fixed.

This write-up details a local inference memory architecture built in Rust and C++ for a 35-billion-parameter hybrid Mixture-of-Experts model (~3B active parameters per token) running on a single 24 GB workstation GPU. Rather than letting a linear context buffer bloat until it must be summarized and wiped, the runtime treats GPU VRAM as a **self-cleaning, elastic workbench** backed by a **write-once, Pre-RoPE neural vault** in system RAM and NVMe storage. The result is an effective **1 to 2+ million token verbatim memory** with zero compaction pauses, zero token re-prefill on recall, and zero generational quantization drift.

---

## 1. The Paradox of Massive Linear Context

Using custom 4-bit weight and KV-cache quantization, the entire 35B MoE backbone plus a physical **262,144-token (`256K`)** context buffer fits inside ~19 GB of VRAM with zero spill into system memory.

Fitting 256K tokens in VRAM sounds like it should solve the long-context problem outright. In practice, it exposes a deeper bottleneck. A massive linear context window behaves like piling every document, sticky note, and receipt you have touched all week onto a single desk. Long before the desk physically runs out of room, finding one specific line takes longer and important details get buried under clutter. Past 100K tokens, full-attention scores dilute across conversational noise and generation throughput noticeably drags.

To stay fast and sharp across millions of tokens, active attention must stay lean while inactive memories wait cleanly offstage.

---

## 2. The Hybrid Spine: Separating "Gist" from Photographic Detail

Think about how human memory handles a week-long project. On Thursday, you are not holding every exact sentence spoken on Monday inside your active, second-by-second concentration. Instead, your brain runs two systems in parallel: an unbroken *intuitive grasp* of where the project stands, and the ability to pull an *exact page of notes* back in front of your eyes when a specific detail matters.

Standard Transformer models cannot separate those two jobs because every layer stores an explicit Key-Value (KV) memory entry for every past token, consuming gigabytes of VRAM as a session grows. A hybrid model architecture separates them structurally across its 40 layers:

* **30 Linear Recurrent Layers for Unbroken Gist:** Three-quarters of the model does not use a growing KV cache at all. Instead, these layers fold incoming tokens continuously into a fixed-size recurrent state matrix ($O(1)$ memory). Whether a session is at 10,000 tokens or 2,000,000 tokens, those 30 layers occupy the exact same memory footprint and never reset, preserving the continuous narrative of what was tried and decided.
* **10 Full-Attention Layers for Exact Precision:** Only 10 of the 40 layers store per-token KV tensors to look up exact variable names, code syntax, and numerical constants. Because only a quarter of the spine carries a growing cache, 4-bit KV quantization squeezes a full `262,144`-token physical arena comfortably into VRAM alongside the model weights.

---

## 3. The Elastic Workbench and the NVMe Neural Vault (Why This Is Not RAG)

The standard workaround for long histories is **RAG (Retrieval-Augmented Generation)**: chop old text into chunks, store them in a vector database, search for relevant paragraphs later, and paste that raw text back into the prompt. The catch is that pasting raw text forces the GPU to re-tokenize, re-read, and re-compute all neural activations for those tokens from scratch on every turn.

Instead of archiving raw text, this runtime shelves **already-computed neural KV blocks** straight from the GPU into a two-tier storage hierarchy. When an older memory becomes relevant again, those pre-computed states mount directly back into the 10 full-attention layers with **zero token re-prefill**.

### Dynamic 256K VRAM Partitioning

Inside the `262,144`-token VRAM buffer, capacity flexes dynamically across four logical zones:

1. **Zone A — Pinned Core (`[0 .. 8,192)`):** Immutable system instructions and project invariants that never leave VRAM.
2. **Zone B — Recall Dock (`[8,192 .. 40,960)`):** An elastic landing bay (up to `32,768` tokens) where archived KV blocks from 100K to 2M+ tokens ago mount on demand in 3 to 18 milliseconds, then unmount in $O(1)$ time once focus moves on.
3. **Zone C — Active Working Set (`[40,960 .. 250,000)`):** Live code, tool outputs, and active dialogue. Cruising between **32,000 and 56,000 tokens** keeps everyday decode fast and sharp (`41–63 tokens/sec` greedy decode), while preserving burst headroom up to **~209,000 active tokens** whenever a large multi-file refactor genuinely needs everything hot in VRAM simultaneously.
4. **Zone D — Protected Recent Tail (Trailing `12,144` tokens):** A shielded sliding window of the newest turns and in-flight edits so fresh context is never shelved prematurely.

### Multi-Tier Memory Hierarchy

Off the GPU, cold KV states are bundled into **64-token MacroSpans** (16 four-token pages) compressed via Fast Walsh-Hadamard Transform 8-bit quantization (`FWHT-Q8`). Grouping 64 tokens together prevents "Swiss-cheese recall"—pulling back half a function signature without its arguments—and turns thousands of scattered 4 KB disk reads into sequential `680 KiB` bursts:

| Memory Tier | Hardware Location | Footprint | Architectural Role |
| :--- | :--- | :--- | :--- |
| **Tier-0 Arena + Index** | GPU VRAM (24 GB GPU) | `~19.04 GiB` total (incl. weights) | 256K 4-bit KV arena + `<32 MB` 2M-token Dual-Key index |
| **Tier-1 Hot Staging Ring** | Pinned System RAM (DDR4) | `~0.71 GiB` (`16,384` pages) | Sub-3 ms hot LRU ring; prevents host RAM exhaustion |
| **Tier-2 Cold KV Vault** | NVMe SSD (`mmap`) | `~10.13 GiB` per 1M tokens | Sequential `FWHT-Q8` MacroSpans; mounts 8K tokens in `~12–18 ms` |

---

## 4. Two-Speed Self-Management: Subconscious Focus and Conscious Cleanup

Asking an LLM to manage all of its own memory explicitly through tool calls often backfires—untrained policies either forget to file memories away or waste latency and tokens narrating their own housekeeping.

Human focus operates at two speeds: you *subconsciously* tune out background hum without thinking about it, and you *consciously* close twenty browser tabs the moment you finish solving a bug. The runtime mirrors both speeds between turns:

### System 1: Subconscious Attention Salience (Zero Extra Tokens)
Every token the model generates already computes softmax attention weights across its 10 full-attention layers—an exact mathematical vote on which past tokens matter right now. The engine tracks an Exponential Moving Average (EMA) of salience $S_t(m)$ for each 64-token MacroSpan $m$, normalized by execution pass count $c_\ell$ across middle-layer reasoning loops so looped layers are never double-counted:

$$S_{t}(m) = \alpha S_{t-1}(m) + (1 - \alpha) \sum_{\ell \in \mathcal{L}_{\text{Attn}}} \frac{w_\ell}{c_\ell} A_{\ell, t}(m)$$

Spans whose salience stays cold outside the protected tail automatically slide off the GPU workbench at the turn boundary ($O(1)$ free-list return with zero eviction writeback, since the master copy is already committed to the Vault).

Before the next reply begins, live query vectors probe an in-VRAM **Dual-Key Index** covering 2 million archived tokens in under 32 MB:
* **2-Bit Quantized Semantic Sub-Signatures:** Four 16-token sub-signatures per 64-token MacroSpan capture conceptual similarity in microseconds without washing out brief 4-line clues in a 64-token average.
* **128-Bit Lexical SipHash Bloom Filter:** Indexes exact identifiers, file paths, hex addresses, and error numbers so exact symbol lookups never miss due to vector embedding blur.

### System 2: Conscious Intent Directives
Right after an agent finishes reading a 45,000-token compiler crash log and fixes a typo, its recent attention weights on that crash log are still blazing hot—even though the log is now instant dead weight. Lightweight inline tags (`<shelve>`, `<pin>`, `<recall>`) allow the model to consciously clear a completed detour straight into the Vault at `turn_end` or lock architectural constraints permanently, stripped invisibly before text ever reaches the UI.

### Supersede Tombstones & Idle Consolidation
If you edit `server.rs` four times across 1.5 million tokens, naive semantic retrieval will remount Version 1's broken code alongside Version 4 because their embeddings are >96% similar. A **4 KB Supersede Bitmap** in VRAM hashes `(canonical_path, chunk_bucket)` on every file read or write, automatically masking outdated file snapshots during normal recall while keeping historical versions queryable on explicit request. During idle gaps, background sleep consolidation prunes superseded debug loops on disk while preserving accepted diffs and pinned decisions verbatim.

---

## 5. Solving the Three Physics Traps of 1M+ Token Paging

Many long-context prototypes score well on synthetic needle-in-a-haystack tests and collapse past 300,000 tokens in real agent sessions. Closing three underlying Transformer physics traps is what keeps multi-day paging stable:

### Trap 1: The RoPE Horizon Cliff and Causal Inversion
Models encode word order by rotating Key and Query vectors by an angle proportional to token position (Rotary Position Embedding, or RoPE). Because the model's full-attention layers are trained out to position `262,144`, mounting an archived block still stamped with position `1,450,000` pushes attention math out of distribution. Conversely, stamping an old recalled memory with a fresh position *ahead* of active dialogue tricks the model into believing yesterday's code was written *after* an edit made two minutes ago.

The engine decouples every span's **immutable chronological coordinate** (`global_seq_id`, scaling past $10^7$) from its **transient GPU RoPE slot** (`rope_pos`, strictly $< 262,144$). Recalled spans mount right-aligned inside Zone B (`< 40,960`) sorted strictly by `global_seq_id`, while live session tokens occupy `>= 40,960`:

$$\text{Pinned } [0, 8192) < \text{Recalled History } [8192, 40960) \le \text{Active Session } [40960, 262144)$$

Chronological causality is preserved 100% of the time. Whenever the active cursor drifts past `131,072` as older spans shelve, an idle **Epoch Rebase** fires between turns in `< 75 ms`, re-projecting surviving active spans cleanly back down to `40,960`.

### Trap 2: Photocopy-of-a-Photocopy Quantization Drift
Repeatedly dequantizing 4-bit post-RoPE GPU keys, applying inverse RoPE, rotating to a new position, and re-quantizing back to 4-bit across dozens of mount cycles injects cumulative quantization noise—compounded by the fact that Fast Walsh-Hadamard rotation (`FWHT`) does not commute with 2D RoPE rotations.

To guarantee zero generational drift, every MacroSpan is captured **once** *before* RoPE rotation (`Pre-RoPE`) into high-precision `FWHT-Q8`. Every Tier-0 mount—whether the first recall or the hundredth recall days later—projects fresh 4-bit pages straight from the immutable first-generation master in a single fused GPU kernel:

$$K_{\text{TQ4}}(p) = \mathcal{Q}_{\text{TQ4}}\Big(\text{RoPE}\big(\text{FWHT}^{-1}(\hat{K}_{\text{Q8}}),\, p\big)\Big)$$

### Trap 3: Speculative Drafting and Prefix-Cache Stability
Pairing a 24 GB GPU with speculative decoding (proposing 7 draft tokens ahead per verification step) requires strict synchronization: mutating KV page tables mid-batch blindsides the drafter and collapses acceptance rates, while injecting ticking live UI/screen telemetry into the system prompt invalidates the cached prefix on every turn. Locking Zone A as byte-immutable, committing sensory changes only as compact tail deltas, and executing automatic memory swaps strictly at turn boundaries keeps every background swap within **3 to 75 milliseconds**—completely imperceptible during interactive use.

---

## Conclusion

Long-horizon AI memory does not require racks of datacenter HBM, nor does it require lobotomizing an active workspace with lossy text summaries every few hours. By combining a fixed-memory recurrent spine for global continuity, a lean 4-bit full-attention workbench for active precision, and write-once Pre-RoPE neural paging from NVMe storage, a single 24 GB workstation GPU can sustain multi-million-token verbatim continuity across days of real engineering work.
