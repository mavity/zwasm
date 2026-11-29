# AArch64 Conditional Branch Relaxation

## Verified problem

AArch64 conditional branches (`B.cond`, `CBZ`, and `CBNZ`) encode signed `imm19` offsets and can reach only about 1 MiB. Large generated functions can exceed that range, including branches to deferred trap stubs and control-flow targets. Unconditional `B` has a wider `imm26` range.

## Implementation

- `emit.compile` retries compilation into a fresh buffer, retaining the ordinals of conditional branches that actually exceed `imm19` range. The retry loop has four passes; if overflows keep cascading, its final retry widens all relaxable branches.
- `branch_relax.State` tracks stable branch ordinals, emits either the short conditional form or an inverted conditional over an unconditional `B`, and patches both forward and backward targets.
- `EmitCtx.emit_relaxable_branch` is the shared emission API for deferred conditional trap branches and relaxable control-flow branches. Prologue branches use the same relaxation state before `EmitCtx` exists.
- Label fixups retain the branch kind needed to emit a long form. Prologue probes, loop polls, and the division overflow skip adjust their local skip distances when a following branch expands.
- Unconditional branches, bounded local skips, and non-branch `imm19` relocations remain on their existing paths. In particular, SIMD literal-pool relocations remain strict.

## Regression coverage

- Long forward `br_if`, long `if` skips, and long backward loop branches.
- A distant memory-trap stub and a CLI/JIT long-function regression.
- Existing control-flow tests, including the small-branch cases.

## Validation

- `zig build test -Dtarget=x86_64-windows` — passed.
- `zig build test -Dtarget=x86_64-windows -Dtest-filter="long if skip and backward loop"` — passed.

The x86_64 Windows target is used because the native AArch64 Windows build encounters an unrelated existing `Rip` compile issue.

# AArch64 SIMD Literal Long-Reach Fix (Proposed)

## Verified problem

Three ARM64 emit paths load 16-byte SIMD constants from the per-function constant pool using a 1-word PC-relative `LDR Q<rt>, <label>` (`inst_neon.encLdrLiteralQ`) and record a `ctx.SimdConstFixup`:

- `op_simd.emitV128Const` (`v128.const`, indexing `func.simd_consts`)
- `op_simd_int_cmp_lane.emitLdrLiteralQForConst` (`i8x16.bitmask`, `i16x8.bitmask`, `i32x4.bitmask`, indexing `extra_consts` via `simd_consts_base`)
- `op_simd_int_cmp_lane.emitI8x16Shuffle` (`i8x16.shuffle`, indexing `func.simd_consts`)

At function close (`src/engine/codegen/arm64/emit.zig`), after trap stubs are emitted, `compilePass` pads `buf.items.len` to 16 bytes, appends `func.simd_consts` followed by `extra_consts`, and patches each fixup with `inst_neon.patchLdrLiteralQImm19` + `gpr.rel(i19, fx.byte_offset, target_byte)`. Because `LDR (literal, SIMD&FP)` encodes a signed `imm19` word offset (~±1 MiB reach), any SIMD literal load farther than `imm19` from its pool entry fails compilation with `Error.UnsupportedOp`.

Scope note: widening SIMD literal loads removes this `imm19` ceiling on those three const-pool paths, but does not by itself guarantee that every `>1 MiB` function compiles or executes. Other limits remain independent (for example, any remaining strict `imm19` branch site such as generic `bounds_fixups` `B.cond` if reached, `imm26` ±128 MiB branch/call reach, frame/spill/local offset limits, AOT relocation support, and native AArch64 execution verification).

## Shared branch and literal re-emission approach

Extend `emit.compile`'s bounded 4-pass retry loop (`branch_relax.State` and `branch_relax.selectNext`) so conditional branches and SIMD literal loads share one coordinated re-emission driver:

- **Short loads remain default**: Pass 0 emits all SIMD literal loads as the existing 1-word `LDR Q<rt>, <label>` (`imm19`) placeholder, preserving code size and encoding for functions within reach.
- **Selective widening by stable ordinal**: Assign each SIMD literal load site a stable per-function ordinal across retries and route all three emission sites through a shared helper on `EmitCtx` (mirroring `emitBranchRelax`). Only ordinals that overflow `imm19` at const-pool patch time are added to the next pass's widened selection set.
- **Coordinated retries**: Evaluate branch and literal `imm19` breaches together on each pass and free `EmitOutput` before retrying. Widening conditional branches can push earlier literal loads past `imm19`, and widening literal loads can push conditional branches past `imm19`; coordinating both in the same retry loop handles cross-cascades without separate retry loops.
- **Final widen-all fallback**: If overflows keep cascading through the selective retry passes, the final retry widens all relaxable conditional branches and all SIMD literal loads together to break cascades in one bounded pass (still declining with `Error.UnsupportedOp` if the wide encoding itself cannot represent the displacement).
- **Scratch and local-skip safety**: Verify during implementation that `X16` (IP0, outside `allocatable_gprs` and `spill_stage_gprs`) is dead at all three SIMD literal-load sites and that no fixed-distance local skip spans a relaxable literal load.

## Proposed ADRP + vector-load lowering, linking, and alignment

- **New encoder**: `src/engine/codegen/arm64/inst.zig` currently provides `encAdr` (`i21` byte offset, ±1 MiB), which has the same reach limit as `LDR (literal)`. Add `encAdrp` (4 KiB page-relative signed `imm21`, ±4 GiB range).
- **Instruction sequence**:
  - **2-instruction form**: `ADRP X16, <page_delta>` + `LDR Q<rt>, [X16, #<page_off>]` (`inst_neon.encLdrQImm`, unsigned `imm12` scaled by 16 bytes, covering `0..4080` in 16-byte steps).
  - **3-instruction alternative**: `ADRP X16, <page_delta>` + `ADD X16, X16, #<page_off>` (`inst.encAddImm12`) + `LDR Q<rt>, [X16, #0]`.
- **Final-address / linking considerations**:
  - AArch64 `ADRP` computes `(PC & ~0xFFF) + (SignExtend(imm21, 64) << 12)`. Both `<page_delta>` and `<page_off>` therefore depend on the function's final runtime address modulo 4096 (`func_base & 0xFFF`), which is unknown during per-function `emit.compile()`.
  - `jit_mem.alloc` returns page-aligned memory (4 KiB on Linux/Windows, 16 KiB on macOS aarch64 — always a multiple of 4 KiB), but `linker.link` (`src/engine/codegen/shared/linker.zig`) and `aot/serialise.zig` currently concatenate function bodies at 4-byte boundaries.
  - Accordingly, `ADRP` patching cannot be finalized solely inside `emit.compile()` unless either:
    1. `EmitOutput` and `linker.FuncBody` (plus `linker.link` / `linkWithThunks` and AOT serialization/loading in `src/engine/codegen/aot/`) carry per-function wide-literal fixups and patch the `ADRP` + low-offset instructions once final `func_offsets` inside the 4 KiB-aligned `JitBlock` are known; or
    2. Functions containing `ADRP` literals are 4 KiB-aligned in the JIT linker, AOT layout, and any standalone test harness executing `EmitOutput.bytes` directly (trading up to ~4 KiB padding per such function).
  - Option 1 avoids 4 KiB per-function padding and makes the relocation contract explicit, at the cost of extending `EmitOutput`, `linker.FuncBody`, and AOT relocation handling.
- **16-byte alignment considerations**:
  - `emit.zig` pads `pool_byte` to 16 bytes *relative to function start*, not relative to the linked `JitBlock`.
  - Because `inst_neon.encLdrQImm` encodes `byte_offset >> 4`, the 2-instruction `ADRP` + `LDR Q [X16, #page_off]` form requires `(func_offset + pool_byte + const_idx * 16) % 16 == 0`. Using the 2-instruction form therefore requires aligning function bases (at least for functions with SIMD const pools / wide literals) to 16 bytes in `linker.zig` and `aot/serialise.zig` and asserting 16-byte alignment at patch time.
  - If 4-byte function alignment is retained, the 3-instruction `ADRP` + `ADD` + `LDR Q, [X16, #0]` form avoids silent low-bit truncation.

## Targeted test requirements

- **Encoder tests (`inst.zig`)**: `encAdrp` positive, negative, and boundary `imm21` encodings, plus page-delta / page-offset helper coverage across 4 KiB page boundaries.
- **Emit / relaxation tests**:
  - Within-reach functions continue emitting 1-word `LDR Q<rt>, <label>` for `v128.const`, `i8x16.shuffle`, and `i*x*.bitmask`.
  - Out-of-range functions widen only out-of-range sites across all three emission paths (`v128.const`, `i8x16.shuffle`, and `i*x*.bitmask` / `extra_consts`).
  - Coordinated branch + literal cross-cascade cases and a cascading case exercising the bounded retry and final widen-all pass.
- **Linker / final-address and alignment tests (`linker.zig`, plus AOT if wired)**:
  - Link a function with wide SIMD literals at a non-zero `func_offset` (`func_offset % 4096 != 0`) where the `ADRP` site and const-pool entry straddle 4 KiB page boundaries, verifying both the patched `ADRP` page delta and the low-offset load under the chosen 16-byte (2-instruction) or 4-byte (3-instruction) alignment contract.
- **Execution coverage caveat**: Host tests on `x86_64-windows` validate instruction encoding, `emit.compile`, and link-time patching logic, but end-to-end execution of the emitted AArch64 code requires running on an AArch64 host (or emulator).

## Separate later work: constant-encoding optimizations

Keep constant-encoding optimizations decoupled from the long-reach fix above. They reduce constant-pool pressure and code size, but do not replace long-reach loading because arbitrary 128-bit `v128.const` values, `i8x16.shuffle` masks, and `i*x*.bitmask` masks still require the constant pool.

1. **SIMD zero (`v128.const 0`)**: Materialize all-zero `v128.const` in a single NEON instruction (e.g., `MOVI Vd.16B, #0` once an encoder is added, or `EOR Vd.16B, Vd.16B, Vd.16B` using existing `inst_neon.encEor16B`) without a const-pool entry or fixup.
2. **Common scalar and vector constant patterns**:
   - Vector: NEON immediate forms (`MOVI` / `MVNI` / `FMOV`) for splatted, shifted, or all-ones constants to avoid const-pool loads when encodable in one instruction.
   - Scalar: shorter encodings in `op_const.zig` (`i32.const`, `i64.const`) and `emit.zig` (`f32.const`, `f64.const`) such as `MOVN`, bitmask `ORR` with `XZR`/`WZR`, and `FMOV` immediate where `MOVZ` + `MOVK` chains are currently emitted.