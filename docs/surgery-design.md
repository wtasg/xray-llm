# Surgery design: byte-patch vs full-rebuild

Design notes for **task-08 (surgery)** — the first *mutating* capability in
xray-llm. This document compares the two viable approaches, with concrete
numbers pulled from a real file (`SmolLM2-135M-Instruct-Q4_K_M.gguf`).

## The hard rules (both approaches obey these)

1. **Never modify the original.** Surgery always writes a NEW file
   (`<name>-surgery.gguf` or `--out`). The source is read-only.
2. **`--execute` gated.** Dry-run by default, matching our script convention.
3. **Verify after.** Re-open the result with `GGUFReader`, run `xray health`,
   and `xray diff` against the original to prove only the intended tensor
   changed.

---

## Primer: what a GGUF file actually looks like

A GGUF file is a flat sequence of sections. Tensor weights live in one
contiguous blob at known **absolute** byte offsets:

```
┌────────────────────────────────────────────────────┐
│ header          magic "GGUF", version,             │  ~24 B
│                 tensor_count, kv_count             │
├────────────────────────────────────────────────────┤
│ KV metadata     general.architecture="llama",      │  variable
│                 tokenizer.ggml.tokens=[...49152], │  (can be MBs)
│                 general.name, chat_template, ...   │
├────────────────────────────────────────────────────┤
│ tensor info     per tensor: name, ndim, dims,      │  variable
│                 type, data_offset                  │
├────────────────────────────────────────────────────┤
│ alignment padding (to 32 B)                        │
├────────────────────────────────────────────────────┤
│ tensor data     raw weight bytes, laid out back-   │  bulk of file
│                 to-back, each padded to alignment  │
│                                                    │
│   token_embd.weight       @ 1,785,952   (30.1 MB) │
│   blk.0.attn_norm.weight  @ 31,866,976             │
│   blk.0.attn_q.weight     @ 34,117,984  (228 KB)  │
│   blk.0.attn_v.weight     @ 34,346,080             │
│   ...                                              │
│   output_norm.weight      ends @ 105,454,432       │  = file size
└────────────────────────────────────────────────────┘
```

Two facts that drive everything below (both verified against the reader):

- **`data_offset` is an absolute file position.** The first tensor starts at
  byte 1,785,952 (after header + KV + info), not 0.
- **Tensor data tiles the file exactly.** `max(offset + n_bytes)` equals the
  file size, and there is zero slack between tensors in this file. Change one
  tensor's size and every offset after it is wrong.

---

## Approach A — byte-patch (same-slot replace)

### How it works

1. Copy the original file to the output path.
2. Look up the target tensor's `data_offset` and `n_bytes`.
3. Overwrite exactly those `n_bytes` in the copy with the new tensor's bytes.
4. Done. Nothing else in the file is touched — not one byte.

### Concrete example (real numbers)

`blk.0.attn_q.weight` is **Q5_0**, shape `[576, 576]` = 331,776 elements,
occupying **228,096 bytes at offset 34,117,984**. The next tensor,
`attn_v`, starts at 34,346,080 (= 34,117,984 + 228,096, zero gap).

To replace `attn_q`: copy the file, write the new 228,096 bytes starting at
34,117,984. `attn_v` and everything after it do not move. `attn_q` is the only
difference between the two files.

### The size constraint (why it's rigid)

The replacement must be **exactly 228,096 bytes**. Same shape + same quant type
guarantees that, because `n_bytes` is a pure function of `(n_elements, type)`:

| representation of `[576,576]` | bytes/element | total bytes |
|---|---|---|
| Q5_0 (current) | 0.688 | **228,096** |
| Q8_0 | 1.062 | 352,512 |
| F32 | 4.0 | **1,327,104** |

An F32 version is **5.8× larger**. Overwriting 1,327,104 bytes starting at
`attn_q`'s offset would smear across `attn_v`, `ffn_gate`, `ffn_up`, and beyond
— corrupting them. Byte-patch physically cannot do this; it would need to move
every subsequent tensor, which is exactly what Approach B does.

### What A can and cannot do

| operation | supported? |
|---|---|
| Replace a tensor with same shape + same dtype | ✅ exact fit |
| Replace with perturbed weights, re-quantized to the SAME type | ✅ (same byte size) |
| Change dtype (Q5_0 → F32) | ❌ size changes |
| Change shape (grow/shrink) | ❌ size changes |
| Add a new tensor | ❌ no room; offsets shift |
| Remove a tensor | ❌ leaves a gap / shifts offsets |

---

## Approach B — full rebuild via GGUFWriter

### How it works

1. Read the whole source file: every metadata field, every tensor (raw bytes +
   type + shape).
2. Create a fresh `GGUFWriter(out, arch=...)`.
3. Re-add all metadata, then all tensors — untouched tensors keep their **raw
   bytes and original dtype** (no re-quantization); the target tensor uses the
   new array (any dtype/shape).
4. The writer recomputes offsets, alignment, and the tensor-info section, and
   emits a brand-new file.

### Concrete example — and a real bug it hit

While probing this approach I hit an actual failure. `GGUFWriter(path,
arch="llama")` **automatically writes** `general.architecture` and
`GGUF.version` itself. When I *also* re-added those two keys from the source
file, they appeared **twice** in the KV section. GGUF allows one value per key,
so on load the reader raised:

```
KeyError: 'Duplicate GGUF.version already in list at offset 69'
```

The rebuilt file was unparseable. The fix is a **skiplist** of writer-managed
keys — but that's exactly the point: rebuild opens a whole class of bugs
(duplicate keys, wrong value types, dropped arrays, endianness, byte-shape vs
logical-shape for quants) that byte-patch **never has**, because it never
touches the KV section or the tensor-info section at all.

### What B can do

Everything A can, plus:

| operation | supported? |
|---|---|
| Change dtype (Q5_0 → F32) | ✅ writer re-lays out |
| Change shape | ✅ |
| Add a new tensor (e.g. a custom adapter head) | ✅ appended + info updated |
| Remove a tensor | ✅ |

---

## Trade-off matrix

| dimension | A: byte-patch | B: full rebuild |
|---|---|---|
| **Risk to untouched data** | none — bit-identical except target | nonzero — everything round-trips through the writer |
| **Can change dtype** | ❌ | ✅ |
| **Can change shape/size** | ❌ | ✅ |
| **Can add/remove tensors** | ❌ | ✅ |
| **Re-quantization drift** | only if you choose to re-quantize | avoidable (keep raw bytes) but layout changes |
| **Implementation complexity** | low (~50 lines: copy + seek + write) | high (metadata re-add for every value type, skiplist, endianness, byte-shape) |
| **Verification difficulty** | easy + strong: diff shows exactly 1 tensor | harder: must prove the whole rebuild is faithful |
| **Speed / I/O** | O(1): copy + one tensor | O(file): rewrite everything (610 MB for Qwen3) |
| **Provenance / diff cleanliness** | excellent — provably minimal change | noisier — byte layout may shift even for "same" tensors |
| **Failure mode** | fails cleanly on size mismatch (detectable before writing) | can produce subtly-corrupt files that *look* valid |
| **Alignment/padding preservation** | exact (original untouched) | re-padded by writer (subtle bug source) |
| **Metadata fidelity** | perfect (not touched) | must be carefully reproduced |

---

## Simpler analogies

**Editing a printed book**
- *Byte-patch* = replacing one paragraph with another paragraph of **exactly
  the same length**. The rest of the book is untouched; only that paragraph
  differs.
- *Rebuild* = re-typesetting the **whole book** from source. You can make any
  paragraph longer, add chapters, etc. — but you must reproduce every other
  page perfectly, and one duplicated header ruins the print run.

**A spreadsheet**
- *Byte-patch* = changing one cell's value without touching column widths.
  Everything else stays put.
- *Rebuild* = re-entering the entire workbook. You can add columns, but every
  formula must be re-created correctly.

**Why the duplicate-key bug is the perfect illustration**
Byte-patch is like editing one cell — it *cannot* corrupt a header, because it
never opens the header. Rebuild is like re-typing the whole sheet — and the
first thing that went wrong was accidentally typing the title row twice. That
failure mode simply does not exist for byte-patch.

---

## When each wins — recommendation

- **Same-format head/weight replacement** (the core "swap a head" use case):
  **A**. Safe, fast, provably minimal diff. This is the high-value 90%.
- **Adding a custom tensor, or changing dtype/shape:** **B** — there is no
  alternative, but validate carefully on the small test file first.

**Proposed plan: hybrid.** Ship **A** first as the safe default (it satisfies
the primary acceptance case: replace `blk.0.attn_q` with a perturbed same-type
copy → diff shows only that tensor, health clean). Then add **B** for `--add`
and size-changing replaces, behind the same `--execute` gate, with the
skiplist fix and a round-trip verification step. Both never touch the original.