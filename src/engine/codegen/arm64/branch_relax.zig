//! Relaxable AArch64 conditional branches used for targets whose final
//! distance is not known when the branch is emitted.
//!
//! Zone 2 (`src/engine/codegen/arm64/`).

const std = @import("std");
const gpr = @import("gpr.zig");
const inst = @import("inst.zig");
const decline_note = @import("../shared/decline_note.zig");

pub const Error = error{ OutOfMemory, UnsupportedOp };

/// Conditional branch opcode carried by a relaxable fixup so `patch`
/// can re-encode either the 1-word `imm19` form or the 2-word
/// inverted-condition + `B` (`imm26`) form.
pub const Kind = union(enum) {
    b_cond: inst.Cond,
    cbz_w: inst.Xn,
    cbnz_w: inst.Xn,
};

/// One emitted relaxable branch site. `ordinal` is stable across
/// compile retries for the same ZIR stream; `is_long` records whether
/// this pass emitted the 2-word form.
pub const Fixup = struct {
    byte_offset: u32,
    ordinal: u32,
    is_long: bool,
    kind: Kind,
};

/// Per-attempt branch-relaxation state. `selected` is the sorted list of
/// branch ordinals widened on this pass; any short branch whose target
/// exceeds `imm19` appends its ordinal to `next_selected` and sets
/// `has_real_breach` so the caller retries.
pub const State = struct {
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    selected: []const u32,
    next_selected: *std.ArrayList(u32),
    selected_index: usize = 0,
    total: u32 = 0,
    long_count: u32 = 0,
    has_real_breach: bool = false,

    /// Emit either a 1-word conditional placeholder (when `ordinal` is not
    /// in `selected`) or an inverted short branch over `B 0` (+2 words).
    pub fn emit(self: *State, kind: Kind) Error!Fixup {
        const ordinal = self.total;
        self.total += 1;
        while (self.selected_index < self.selected.len and self.selected[self.selected_index] < ordinal) {
            self.selected_index += 1;
        }
        const is_long = self.selected_index < self.selected.len and self.selected[self.selected_index] == ordinal;
        if (is_long) self.selected_index += 1;
        if (is_long) self.long_count += 1;

        const byte_offset: u32 = @intCast(self.buf.items.len);
        const word = if (is_long)
            switch (kind) {
                .b_cond => |cond| inst.encBCond(inst.invertCond(cond), 2),
                .cbz_w => |rt| inst.encCbnzW(rt, 2),
                .cbnz_w => |rt| inst.encCbzW(rt, 2),
            }
        else switch (kind) {
            .b_cond => |cond| inst.encBCond(cond, 0),
            .cbz_w => |rt| inst.encCbzW(rt, 0),
            .cbnz_w => |rt| inst.encCbnzW(rt, 0),
        };
        try gpr.writeU32(self.allocator, self.buf, word);
        if (is_long) try gpr.writeU32(self.allocator, self.buf, inst.encB(0));
        return .{ .byte_offset = byte_offset, .ordinal = ordinal, .is_long = is_long, .kind = kind };
    }

    /// Patch `fixup` to `target_byte`. Short branches that overflow `imm19`
    /// record a breach in `next_selected` for the next retry; long branches
    /// patch the trailing `B` (`imm26`) and decline only if `imm26` overflows.
    pub fn patch(self: *State, fixup: Fixup, target_byte: u32) Error!void {
        const branch_byte = fixup.byte_offset + (if (fixup.is_long) @as(u32, 4) else 0);
        if (!fixup.is_long) {
            const disp = inst.wordDisp(i19, branch_byte, target_byte) orelse {
                self.has_real_breach = true;
                try self.next_selected.append(self.allocator, fixup.ordinal);
                return;
            };
            const word = switch (fixup.kind) {
                .b_cond => |cond| inst.encBCond(cond, disp),
                .cbz_w => |rt| inst.encCbzW(rt, disp),
                .cbnz_w => |rt| inst.encCbnzW(rt, disp),
            };
            std.mem.writeInt(u32, self.buf.items[fixup.byte_offset..][0..4], word, .little);
            return;
        }

        const disp = inst.wordDisp(i26, branch_byte, target_byte) orelse {
            decline_note.set("imm26", .{
                .out_of_reach = .{
                    .distance = if (target_byte >= branch_byte) target_byte - branch_byte else branch_byte - target_byte,
                    .reach = inst.reachBytes(i26) + @as(u64, if (target_byte < branch_byte) 4 else 0),
                },
            });
            return Error.UnsupportedOp;
        };
        std.mem.writeInt(u32, self.buf.items[branch_byte..][0..4], inst.encB(disp), .little);
    }
};

/// Build the `selected` ordinal list for the next compile pass. After
/// three retry passes (`pass == 2`), promote every relaxable branch to
/// break cascading `imm19` overflows in one final pass.
pub fn selectNext(
    allocator: std.mem.Allocator,
    selected: *std.ArrayList(u32),
    next_selected: []const u32,
    pass: u8,
    total_branches: u32,
) Error!void {
    if (pass == 2) {
        selected.clearRetainingCapacity();
        try selected.ensureTotalCapacity(allocator, total_branches);
        for (0..total_branches) |ordinal| {
            try selected.append(allocator, @intCast(ordinal));
        }
        return;
    }

    try selected.appendSlice(allocator, next_selected);
    std.mem.sort(u32, selected.items, {}, std.sort.asc(u32));
    var unique: usize = 0;
    for (selected.items) |ordinal| {
        if (unique == 0 or selected.items[unique - 1] != ordinal) {
            selected.items[unique] = ordinal;
            unique += 1;
        }
    }
    selected.items.len = unique;
}

const testing = std.testing;

test "branch_relax: selected conditional emits inverted test and a patched long B" {
    const allocator = testing.allocator;
    const kinds = [_]Kind{
        .{ .b_cond = .eq },
        .{ .cbz_w = 9 },
        .{ .cbnz_w = 9 },
    };
    for (kinds) |kind| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        var next_selected: std.ArrayList(u32) = .empty;
        defer next_selected.deinit(allocator);
        var state: State = .{
            .allocator = allocator,
            .buf = &buf,
            .selected = &.{0},
            .next_selected = &next_selected,
        };

        const fixup = try state.emit(kind);
        const expected_skip = switch (kind) {
            .b_cond => |cond| inst.encBCond(inst.invertCond(cond), 2),
            .cbz_w => |rt| inst.encCbnzW(rt, 2),
            .cbnz_w => |rt| inst.encCbzW(rt, 2),
        };
        try testing.expect(fixup.is_long);
        try testing.expectEqual(@as(u32, 1), state.long_count);
        try testing.expectEqual(expected_skip, std.mem.readInt(u32, buf.items[0..4], .little));
        try testing.expectEqual(inst.encB(0), std.mem.readInt(u32, buf.items[4..8], .little));

        try state.patch(fixup, 64);
        const long_disp = inst.wordDisp(i26, 4, 64) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(inst.encB(long_disp), std.mem.readInt(u32, buf.items[4..8], .little));
    }
}

test "branch_relax: selector chooses all-long after three retry lists" {
    const allocator = testing.allocator;
    var selected: std.ArrayList(u32) = .empty;
    defer selected.deinit(allocator);
    var next_selected: std.ArrayList(u32) = .empty;
    defer next_selected.deinit(allocator);

    const reach: u32 = @intCast(inst.reachBytes(i19));
    const targets = [_]u32{ reach - 4, reach + 4, reach + 12 };

    for (0..4) |pass| {
        next_selected.clearRetainingCapacity();
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        var state: State = .{
            .allocator = allocator,
            .buf = &buf,
            .selected = selected.items,
            .next_selected = &next_selected,
        };
        var fixups: [3]Fixup = undefined;
        for (&fixups) |*fixup| {
            fixup.* = try state.emit(.{ .cbnz_w = 9 });
        }

        const selected_bytes: u32 = @intCast(selected.items.len * 4);
        for (fixups, 0..) |fixup, ordinal| {
            try state.patch(fixup, targets[ordinal] + selected_bytes);
            try testing.expectEqual(
                std.mem.indexOfScalar(u32, selected.items, @intCast(ordinal)) != null,
                fixup.is_long,
            );
        }

        if (pass < 3) {
            try testing.expect(state.has_real_breach);
            try testing.expectEqual(@as(usize, 1), next_selected.items.len);
            try testing.expectEqual(@as(u32, 2 - @as(u32, @intCast(pass))), next_selected.items[0]);
            try selectNext(allocator, &selected, next_selected.items, @intCast(pass), 3);
        } else {
            try testing.expect(!state.has_real_breach);
            try testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, selected.items);
        }
    }
}

test "branch_relax: long branch beyond imm26 is declined" {
    const allocator = testing.allocator;
    decline_note.clear();
    defer decline_note.clear();

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    var next_selected: std.ArrayList(u32) = .empty;
    defer next_selected.deinit(allocator);
    var state: State = .{
        .allocator = allocator,
        .buf = &buf,
        .selected = &.{0},
        .next_selected = &next_selected,
    };
    const fixup = try state.emit(.{ .cbnz_w = 9 });
    const target: u32 = @intCast(inst.reachBytes(i26) + 8);

    try testing.expectError(error.UnsupportedOp, state.patch(fixup, target));
    const note = decline_note.take() orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("imm26", note.op);
    switch (note.reason) {
        .out_of_reach => |distance| {
            try testing.expectEqual(inst.reachBytes(i26) + 4, distance.distance);
            try testing.expectEqual(inst.reachBytes(i26), distance.reach);
        },
        else => return error.TestUnexpectedResult,
    }
}
