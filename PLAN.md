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

# AArch64 SIMD Literal Long-Reach Fix

## Verified problem

Three ARM64 emit paths load 16-byte SIMD constants from the per-function constant pool using a 1-word PC-relative `LDR Q<rt>, <label>` (`inst_neon.encLdrLiteralQ`) and record a `ctx.SimdConstFixup`:

- `op_simd.emitV128Const` (`v128.const`, indexing `func.simd_consts`)
- `op_simd_int_cmp_lane.emitLdrLiteralQForConst` (`i8x16.bitmask`, `i16x8.bitmask`, `i32x4.bitmask`, indexing `extra_consts` via `simd_consts_base`)
- `op_simd_int_cmp_lane.emitI8x16Shuffle` (`i8x16.shuffle`, indexing `func.simd_consts`)

At function close (`src/engine/codegen/arm64/emit.zig`), after trap stubs are emitted, `compilePass` pads `alloc.func_offset_mod_16 + buf.items.len` to 16 bytes, appends `func.simd_consts` followed by `extra_consts`, and patches each fixup. Because `LDR (literal, SIMD&FP)` encodes a signed `imm19` word offset (~±1 MiB reach), any SIMD literal load farther than `imm19` from its pool entry previously failed compilation with `Error.UnsupportedOp`.

## Shared branch and literal re-emission

Conditional branches and SIMD literal loads share `emit.compile`'s 4-pass retry loop (`branch_relax.State` and `branch_relax.selectNext`) with no second retry loop:

- **Short loads remain default**: Pass 0 emits all SIMD literal loads as 1-word `LDR Q<rt>, <label>` (`imm19`) placeholders.
- **Unified ordinal & daunting-list tracking**: Each SIMD literal load site gets a stable ordinal in `branch_relax.State` via `EmitCtx.emitSimdConstLoad`. During `patch` / `patchLdrQ`, `has_real_breach` is set only on actual `imm19` overflow, while `next_selected` records all sites that are already widened, overflowed `imm19`, or are at `>= 90%` of `imm19` reach (`daunting_threshold_bytes`).
- **No retry unless a real breach occurs**: If `!has_real_breach`, `compilePass` returns `out` immediately. When `has_real_breach` is true, `selectNext` replaces `selected` directly with sorted/deduplicated `next_selected` (and promotes `0..total` on `pass == 2`).

## 3-instruction PC-relative `ADR` + `ADD` + `LDR Q` lowering (`arm64/` only)

Selected SIMD literal loads widen to a 3-instruction (12-byte) function-relative sequence using `X16`:

1. `ADR X16, #pad` (`pad = (target_byte - adr_byte) & 0xF`) — aligns `X16` to `target_byte mod 16`.
2. `ADD X16, X16, #hi12, lsl #12` — adds `(delta >> 12) << 12`.
3. `LDR Q<rt>, [X16, #lo12]` — adds `delta & 0xFF0` (scaled by 16), loading the 16-byte constant.

Reaches up to 16 MiB (`simd_wide_reach_bytes = (1 << 24) - 16`) with zero changes to `linker.zig`, `compile.zig`, or `aot/`; distances past 16 MiB decline cleanly via `decline_note` (`imm24`). `emit.zig` also asserts the dead `bounds_fixups` `i19` path is empty and enforces `buf.items.len <= inst.reachBytes(i26)` (±128 MiB).