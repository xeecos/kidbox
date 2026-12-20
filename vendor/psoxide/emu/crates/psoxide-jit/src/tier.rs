//! The native tier over the interpreter's decoded-block cache.
//!
//! The cached interpreter (`Cpu::run`, `cpu/block.rs`) hands a block to
//! [`TierCompiler`] once it is hot, and the compiler emits AArch64 for as
//! many of its ops, from the first, as the batch may run. Per op the code
//! does what the batch loop does: stop before the op when the batch budget
//! is spent or the clock would reach the quiet limit; the GTE interrupt
//! hazard (inline, or through `jit_gte_hazard` around GTE commands); the
//! issue cycle with the load-shadow rule inline; the operation; the commit
//! of the load in flight unless the op wrote the same register. Register
//! arithmetic and branch decisions run inline, main-RAM loads and word
//! stores through lean helpers, everything else through the batch's own
//! step (`jit_batch_memory`, `jit_batch_other`). At the end of a block
//! `jit_chain` does the batch loop's block-to-block work and returns the
//! next block's code, which is entered by a jump.

use emulator_core::cpu::block::{op_flags, Block, BlockCompiler, OpClass};
use emulator_core::cpu::jit_abi::{
    jit_batch_memory, jit_batch_other, jit_chain, jit_fast_device, jit_fast_gte_mem,
    jit_fast_gte_op, jit_gte_hazard, jit_ram_load, jit_ram_store16, jit_ram_store32,
    jit_ram_store8, link_cell as cell, native_run as off, LinkCell, NATIVE_BODY_OFFSET,
    NATIVE_CHAIN_OFFSET,
};

use crate::a64::{Asm, Cond, ZR};
use crate::codebuf::CodeBuffer;
use crate::decode::{alu_dest, classify, Class};
use crate::ops::{emit_alu, emit_branch_decision, load_reg, store_reg, X_GPRS};

// Registers held across the prefix (callee-saved).
const X_RUN: u8 = 19;
const X_CYCLES: u8 = 20;
const X_LIMIT: u8 = 21;
const X_ISSUE: u8 = 23;
const X_RAN: u8 = 24;
const X_BUDGET: u8 = 25;
const X_IRQ: u8 = 26;
// The load in flight while a helper runs (callee-saved).
const W_OLD_REG: u8 = 27;
const W_OLD_VAL: u8 = 28;

/// Shortest prefix worth compiling.
const MIN_PREFIX: usize = 2;
/// Code buffer for the tier.
const TIER_CODE_BYTES: usize = 32 * 1024 * 1024;

/// Counters for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct TierStats {
    /// Blocks compiled.
    pub compiled: u64,
    /// Blocks declined (prefix too short, buffer full).
    pub declined: u64,
    /// Ops compiled.
    pub ops: u64,
    /// Code bytes emitted.
    pub code_bytes: u64,
    /// Host nanoseconds spent compiling.
    pub compile_ns: u64,
    /// Blocks decoded again with the same words, given their earlier code.
    pub reused: u64,
}

/// The compiler the block cache calls for hot blocks.
pub struct TierCompiler {
    code: CodeBuffer,
    fast_mode: bool,
    /// Code already emitted, by block address and decoded ops: the block
    /// cache decodes a block again whenever its I-cache lines are refilled
    /// with other code and back, and the same ops compile the same.
    emitted: std::collections::HashMap<(u32, Vec<u64>), usize>,
    /// Exit cells of the emitted code (taken, not taken), at addresses the
    /// code holds: boxed so they stay put as the list grows.
    #[allow(clippy::vec_box)]
    cells: Vec<Box<[LinkCell; 2]>>,
    stats: std::sync::Arc<std::sync::Mutex<TierStats>>,
}

impl TierCompiler {
    /// A compiler with its own code buffer, and a handle to its counters.
    pub fn new() -> Option<(Self, std::sync::Arc<std::sync::Mutex<TierStats>>)> {
        Self::new_with_mode(false)
    }

    /// A compiler with optional KidBox fast performance mode.
    pub fn new_with_mode(
        fast_mode: bool,
    ) -> Option<(Self, std::sync::Arc<std::sync::Mutex<TierStats>>)> {
        let stats = std::sync::Arc::new(std::sync::Mutex::new(TierStats::default()));
        Some((
            Self {
                code: CodeBuffer::new(TIER_CODE_BYTES)?,
                fast_mode,
                emitted: std::collections::HashMap::new(),
                cells: Vec::new(),
                stats: stats.clone(),
            },
            stats,
        ))
    }
}

/// How the compiled code runs one op.
enum Step {
    Alu(crate::decode::Alu),
    Branch(crate::decode::Branch),
    /// LB/LH/LW/LBU/LHU: inline when the address is plain main RAM.
    Load,
    /// SW: lean helper when the address is plain main RAM.
    StoreWord,
    /// SH: lean helper when the address is plain main RAM.
    StoreHalf,
    /// SB: lean helper when the address is plain main RAM.
    StoreByte,
    Memory,
    /// Trapping signed ADD/ADDI/SUB: inline native fast path with overflow
    /// flag; the batch helper runs only when the add actually overflows.
    AddTrap(crate::decode::Alu),
    /// SPECIAL multiply/divide and HI/LO moves (funct 0x10..=0x13, 0x18..=0x1b).
    MulDiv(u8),
    /// COP2 GTE command or register move (MFC2/CFC2/MTC2/CTC2).
    GteOp,
    /// MFC0 and other remaining ops.
    Other,
}

/// The ops of `block` the compiled code covers: from the first, every op
/// the batch may run, up to the first it may not.
fn plan(block: &Block) -> Vec<Step> {
    let mut steps = Vec::new();
    for op in &block.ops {
        if !emulator_core::cpu::block::tier_batch(op) {
            break;
        }
        steps.push(match (op.class, classify(op.word)) {
            (OpClass::Alu, Class::Alu(alu)) => Step::Alu(alu),
            (OpClass::Other, Class::Alu(alu @ (crate::decode::Alu::Add
            | crate::decode::Alu::Sub
            | crate::decode::Alu::Addi))) => Step::AddTrap(alu),
            (OpClass::Branch, Class::Branch(branch)) => Step::Branch(branch),
            (OpClass::Load, _) if matches!(op.word >> 26, 0x20 | 0x21 | 0x23 | 0x24 | 0x25) => {
                Step::Load
            }
            (OpClass::Store, _) if op.word >> 26 == 0x2b => Step::StoreWord,
            (OpClass::Store, _) if op.word >> 26 == 0x29 => Step::StoreHalf,
            (OpClass::Store, _) if op.word >> 26 == 0x28 => Step::StoreByte,
            (OpClass::Load | OpClass::Store, _) => Step::Memory,
            (OpClass::Other, _)
                if op.word >> 26 == 0
                    && matches!(op.word & 0x3f, 0x10..=0x13 | 0x18..=0x1b) =>
            {
                Step::MulDiv((op.word & 0x3f) as u8)
            }
            (OpClass::Other | OpClass::GteCommand, _) if op.word >> 26 == 0x12 => Step::GteOp,
            (OpClass::Other | OpClass::GteCommand, _) => Step::Other,
            _ => break,
        });
    }
    steps
}

impl BlockCompiler for TierCompiler {
    fn compile(&mut self, block: &Block) -> usize {
        let started = std::time::Instant::now();
        let key = (
            block.vaddr,
            block
                .ops
                .iter()
                .map(|op| u64::from(op.word) | u64::from(op.flags) << 32)
                .collect::<Vec<_>>(),
        );
        let mut stats = self.stats.lock().expect("tier stats");
        if let Some(&entry) = self.emitted.get(&key) {
            stats.reused += 1;
            return entry;
        }
        let steps = plan(block);
        if steps.len() < MIN_PREFIX {
            stats.declined += 1;
            self.emitted.insert(key, 0);
            return 0;
        }
        let cells = Box::new([LinkCell::default(), LinkCell::default()]);
        let cell_addrs = [
            &cells[0] as *const LinkCell as u64,
            &cells[1] as *const LinkCell as u64,
        ];
        let asm = if self.fast_mode {
            emit_fast(block, &steps, cell_addrs)
        } else {
            emit(block, &steps, cell_addrs)
        };
        let Some(entry) = self.code.install(&asm.code) else {
            stats.declined += 1;
            return 0;
        };
        // Only installed code can reference these cells. In particular,
        // a full code buffer must not retain cells on every later retry.
        self.cells.push(cells);
        stats.compiled += 1;
        stats.ops += steps.len() as u64;
        stats.code_bytes += asm.code.len() as u64 * 4;
        stats.compile_ns += started.elapsed().as_nanos() as u64;
        self.emitted.insert(key, entry as usize);
        entry as usize
    }
}

fn call(a: &mut Asm, helper: u64, arg1: u32) {
    a.mov_x(0, X_RUN);
    a.mov32(1, arg1);
    a.mov64(16, helper);
    a.blr(16);
}

/// Commit the load in flight after an op that wrote `dest` through the
/// squashing path (`None`: wrote nothing that way).
fn emit_commit(a: &mut Asm, dest: Option<u8>) {
    a.ldr_w(14, X_RUN, off::PEND_REG as u32);
    let none = a.cbz_w(14);
    let mut squash = None;
    if let Some(d) = dest.filter(|&d| d != 0) {
        a.cmp_w_imm(14, d as u32);
        squash = Some(a.b_cond(Cond::Eq));
    }
    a.ldr_w(15, X_RUN, off::PEND_VAL as u32);
    a.str_w_idx4(15, X_GPRS, 14);
    if let Some(fixup) = squash {
        a.bind(fixup);
    }
    a.str_w(ZR, X_RUN, off::PEND_REG as u32);
    a.bind(none);
}

/// Stop before the op when the budget is spent or the clock would reach
/// the limit (cycles + issue + 1 >= limit).
fn emit_budget_checks(a: &mut Asm, exits: &mut Vec<crate::a64::Fixup>) {
    a.cmp_x(X_RAN, X_BUDGET);
    exits.push(a.b_cond(Cond::Hs));
    a.ldr_x(9, X_CYCLES, 0);
    a.add_x(9, 9, X_ISSUE);
    a.add_x_imm(9, 9, 1);
    a.cmp_x(9, X_LIMIT);
    exits.push(a.b_cond(Cond::Hs));
}

/// Check a whole run of `k` consecutive simple ops (ALU, branch, trapping
/// add) at once: every op's issue cycle is at most one and nothing but the
/// issue cycle moves the clock, so `ran + k <= budget` and
/// `cycles + issue + k < limit` guarantee each of the k op checks would pass.
/// Otherwise stop before the run as the per-op check would have.
fn emit_streak_checks(
    a: &mut Asm,
    exits: &mut Vec<crate::a64::Fixup>,
    k: usize,
) {
    debug_assert!(k > 0 && k < 4096);
    let k = k as u32;
    a.mov_x(9, X_RAN);
    a.add_x_imm(9, 9, k);
    a.cmp_x(9, X_BUDGET);
    exits.push(a.b_cond(Cond::Hi));
    a.ldr_x(9, X_CYCLES, 0);
    a.add_x(9, 9, X_ISSUE);
    a.add_x_imm(9, 9, k);
    a.cmp_x(9, X_LIMIT);
    exits.push(a.b_cond(Cond::Hs));
}

/// The GTE interrupt hazard's check before an op, as the batch does it:
/// with interrupts enabled, ops next to a GTE command (and delay slots, and
/// GTE commands, which may be watched) go through [`jit_gte_hazard`]. The
/// other ops only clear a watch that cannot be set: compiled code runs with
/// RAM holding the block's words, so the decoded flags say where GTE
/// commands are.
///
/// Inside compiled code the watch is only ever set for the op right after
/// the one that set it, which is then a GTE command. So for any other op
/// the helper has work only when the next instruction is a GTE command:
/// known from the block for ops inside it, `after_is_gte` for the last op,
/// and a look at RAM for a delay slot (the branch target when taken).
fn emit_gte_check(
    a: &mut Asm,
    flags: u8,
    gte_command: bool,
    index: usize,
    pc: u32,
    exits: &mut Vec<crate::a64::Fixup>,
) {
    if flags & (op_flags::DELAY_SLOT | op_flags::NEXT_GTE | op_flags::LAST) == 0 && !gte_command {
        return;
    }
    let off_irq = a.cbz_w(X_IRQ);
    let mut quiet = Vec::new();
    if !gte_command && flags & op_flags::NEXT_GTE == 0 {
        if flags & op_flags::DELAY_SLOT != 0 {
            // w12 = the next instruction's address.
            a.ldr_w(10, X_RUN, off::TAKEN as u32);
            a.ldr_w(12, X_RUN, off::TARGET as u32);
            let taken = a.cbnz_w(10);
            a.mov32(12, pc.wrapping_add(4));
            a.bind(taken);
            // Outside main RAM: the helper looks.
            a.mov32(10, 0x1fff_ffff);
            a.and_w(13, 12, 10);
            a.lsr_w_imm(10, 13, 23);
            let outside = a.cbnz_w(10);
            a.mov32(10, 0x1f_fffc);
            a.and_w(13, 13, 10);
            a.ldr_x(11, X_RUN, off::RAM as u32);
            a.add_x(11, 11, 13);
            a.ldr_w(13, 11, 0);
            a.lsr_w_imm(13, 13, 25);
            a.cmp_w_imm(13, 0x4a00_0000 >> 25);
            quiet.push(a.b_cond(Cond::Ne));
            a.bind(outside);
        } else {
            // The last op: the word after the block.
            a.ldr_w(10, X_RUN, off::AFTER_IS_GTE as u32);
            quiet.push(a.cbz_w(10));
        }
    }
    a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
    call(a, jit_gte_hazard as *const () as usize as u64, index as u32);
    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
    exits.push(a.cbnz_w(0));
    a.bind(off_irq);
    for fixup in quiet {
        a.bind(fixup);
    }
}

/// The issue cycle: one (BIAS), or none for an op hidden in a load
/// shadow. The interpreter's rule (`Cpu::hides_in_load_shadow`) inline:
/// each op moves the shadow one position on; an op that uses the bus,
/// reads the loaded register (as rs or rt), or comes more than six
/// positions after the load ends it and issues normally; positions three to
/// six are hidden. Every fetch here is a cache hit.
fn emit_issue(a: &mut Asm, word: u32) -> Option<(u32, usize, crate::a64::Fixup)> {
    let _rs = (word >> 21) & 0x1f;
    let _rt = (word >> 16) & 0x1f;
    let touches_bus = word >> 26 >= 0x20;
    a.ldr_w(10, X_RUN, off::SHADOW as u32);
    if touches_bus {
        // A bus op ends any shadow and issues normally.
        let no_shadow = a.cbz_w(10);
        let clear = a.b();
        a.bind(clear);
        a.str_w(ZR, X_RUN, off::SHADOW as u32);
        a.bind(no_shadow);
        a.add_x_imm(X_ISSUE, X_ISSUE, 1);
        return None;
    }
    // ALU/branch op: the common no-shadow case falls straight through.
    let cold = a.cbnz_w(10);
    a.add_x_imm(X_ISSUE, X_ISSUE, 1);
    Some((word, a.pos(), cold))
}

/// Out-of-line shadow handling for an op whose shadow was active at
/// [`emit_issue`]: the interpreter's rule, then a branch back to the op.
fn emit_issue_shadow_cold(a: &mut Asm, word: u32, resume: usize) {
    let rs = (word >> 21) & 0x1f;
    let rt = (word >> 16) & 0x1f;
    a.ldr_w(11, X_RUN, off::SHADOW_POS as u32);
    a.add_w_imm(11, 11, 1);
    a.str_w(11, X_RUN, off::SHADOW_POS as u32);
    a.ldr_w(12, X_RUN, off::SHADOW_REG as u32);
    let reg_zero = a.cbz_w(12);
    let mut ends = Vec::new();
    a.cmp_w_imm(12, rs);
    ends.push(a.b_cond(Cond::Eq));
    a.cmp_w_imm(12, rt);
    ends.push(a.b_cond(Cond::Eq));
    a.bind(reg_zero);
    a.cmp_w_imm(11, 6);
    ends.push(a.b_cond(Cond::Hi));
    a.cmp_w_imm(11, 2);
    // Positions one and two: still shadowed, issued normally.
    let hidden = a.b_cond(Cond::Hi);
    let plain = a.b();
    for fixup in ends {
        a.bind(fixup);
    }
    a.str_w(ZR, X_RUN, off::SHADOW as u32);
    a.bind(plain);
    a.add_x_imm(X_ISSUE, X_ISSUE, 1);
    let back = a.b();
    a.bind_to(back, resume);
    a.bind(hidden);
    let back2 = a.b();
    a.bind_to(back2, resume);
}

/// `cells`: the addresses of the block's exit cells (taken, not taken).
fn emit(block: &Block, steps: &[Step], cells: [u64; 2]) -> Asm {
    let mut a = Asm::default();
    // Frame: x29/x30 and x19..x28.
    a.stp_x_pre(29, 30, -96);
    a.mov_fp_sp();
    a.stp_x(19, 20, 16);
    a.stp_x(21, 22, 32);
    a.stp_x(23, 24, 48);
    a.stp_x(25, 26, 64);
    a.stp_x(27, 28, 80);
    a.mov_x(X_RUN, 0);
    // Chained entry: another block's code jumps here with the frame set up.
    assert_eq!(a.pos() * 4, NATIVE_CHAIN_OFFSET);
    a.ldr_x(X_CYCLES, X_RUN, off::CYCLES as u32);
    a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
    a.ldr_x(X_GPRS, X_RUN, off::GPRS as u32);
    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
    a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
    a.ldr_x(X_BUDGET, X_RUN, off::BUDGET_LEFT as u32);
    a.ldr_w(X_IRQ, X_RUN, off::IRQ_ENABLED as u32);
    // Linked entry: another block's code jumps here with everything set up.
    assert_eq!(a.pos() * 4, NATIVE_BODY_OFFSET);

    let mut exits = Vec::new();
    let mut cold_shadow: Vec<(u32, usize, crate::a64::Fixup)> = Vec::new();
    // The entry state may carry a load in flight.
    let mut maybe_pending = true;
    for (i, step) in steps.iter().enumerate() {
        let op = block.ops[i];
        let word = op.word;
        let pc = block.vaddr.wrapping_add(4 * i as u32);
        let simple = |x: &Step| matches!(x, Step::Alu(_) | Step::Branch(_) | Step::AddTrap(_));
        let streak_start = simple(step)
            && (i == 0 || !simple(&steps[i - 1]));
        if streak_start {
            let k = steps[i..].iter().take_while(|x| simple(x)).count();
            emit_streak_checks(&mut a, &mut exits, k);
        }
        match step {
            Step::Alu(_) | Step::Branch(_) => {
                emit_gte_check(
                    &mut a,
                    op.flags,
                    op.class == OpClass::GteCommand,
                    i,
                    pc,
                    &mut exits,
                );
                if let Some(c) = emit_issue(&mut a, word) { cold_shadow.push(c); }
                let dest = match step {
                    Step::Alu(alu) => {
                        emit_alu(&mut a, *alu, word);
                        alu_dest(Class::Alu(*alu), word)
                    }
                    Step::Branch(branch) => {
                        emit_branch_decision(&mut a, *branch, word, pc);
                        a.str_w(11, X_RUN, off::TAKEN as u32);
                        a.str_w(12, X_RUN, off::TARGET as u32);
                        alu_dest(Class::Branch(*branch), word)
                    }
                    _ => unreachable!(),
                };
                if maybe_pending {
                    emit_commit(&mut a, dest);
                    maybe_pending = false;
                }
                a.add_x_imm(X_RAN, X_RAN, 1);
            }
            Step::AddTrap(alu) => {
                emit_gte_check(
                    &mut a,
                    op.flags,
                    false,
                    i,
                    pc,
                    &mut exits,
                );
                // Compute the result before touching issue/shadow, so an
                // overflow can still be handed to the slow helper cleanly.
                let rs = (word >> 21) & 0x1f;
                let rt = (word >> 16) & 0x1f;
                let rd = (word >> 11) & 0x1f;
                let dest = match alu {
                    crate::decode::Alu::Add => {
                        load_reg(&mut a, 9, rs);
                        load_reg(&mut a, 10, rt);
                        a.adds_w(13, 9, 10);
                        rd
                    }
                    crate::decode::Alu::Sub => {
                        load_reg(&mut a, 9, rs);
                        load_reg(&mut a, 10, rt);
                        a.subs_w(13, 9, 10);
                        rd
                    }
                    crate::decode::Alu::Addi => {
                        load_reg(&mut a, 9, rs);
                        a.mov32(10, (word as i16) as i32 as u32);
                        a.adds_w(13, 9, 10);
                        rt
                    }
                    _ => unreachable!(),
                };
                let slow = a.b_cond(Cond::Vs);
                if let Some(c) = emit_issue(&mut a, word) { cold_shadow.push(c); }
                store_reg(&mut a, 13, dest);
                if maybe_pending {
                    emit_commit(&mut a, Some(dest as u8));
                }
                a.add_x_imm(X_RAN, X_RAN, 1);
                let joined = a.b();
                // Signed overflow is exceptional: let the batch helper raise
                // the overflow exception exactly as before.
                a.bind(slow);
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(&mut a, jit_batch_other as *const () as usize as u64, i as u32);
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                exits.push(a.cbnz_w(0));
                a.bind(joined);
                maybe_pending = false;
            }
            Step::Load | Step::StoreWord | Step::StoreHalf | Step::StoreByte => {
                let store = !matches!(step, Step::Load);
                emit_budget_checks(&mut a, &mut exits);
                emit_gte_check(
                    &mut a,
                    op.flags,
                    op.class == OpClass::GteCommand,
                    i,
                    pc,
                    &mut exits,
                );
                let mut slow = emit_ram_address(&mut a, word);
                if let Some(c) = emit_issue(&mut a, word) { cold_shadow.push(c); }
                if maybe_pending {
                    emit_take_pending(&mut a);
                }
                // Inline aligned SW to plain main RAM: write directly, touch
                // the page write count and advance the clock/write-latch.
                // Stores touching the current block's 4 KiB page fall back to
                // the generic path so self-modifying code stays coherent.
                let mut fast_store = None;
                if matches!(step, Step::StoreWord) {
                    a.lsr_w_imm(10, 9, 9);
                    a.mov32(11, 4095);
                    a.and_w(10, 10, 11);
                    a.ldr_w(12, X_RUN, off::VADDR as u32);
                    a.lsr_w_imm(12, 12, 9);
                    a.and_w(12, 12, 11);
                    a.cmp_w(10, 12);
                    slow.push(a.b_cond(Cond::Eq));
                    // store value into RAM
                    a.mov32(11, 0x1f_ffff);
                    a.and_w(11, 9, 11);
                    a.ldr_x(12, X_RUN, off::RAM as u32);
                    a.add_x(12, 12, 11);
                    load_reg(&mut a, 14, (word >> 16) & 0x1f);
                    a.str_w(14, 12, 0);
                    // page write count += 1
                    a.lsl_w_imm(10, 10, 2);
                    a.ldr_x(12, X_RUN, off::PAGES as u32);
                    a.add_x(12, 12, 10);
                    a.ldr_w(13, 12, 0);
                    a.add_w_imm(13, 13, 1);
                    a.str_w(13, 12, 0);
                    // clock += issue + 2 (store write wait), decay += same
                    a.ldr_x(13, X_RUN, off::DECAY as u32);
                    a.add_x(13, 13, X_ISSUE);
                    a.add_x_imm(13, 13, 2);
                    a.str_x(13, X_RUN, off::DECAY as u32);
                    a.ldr_x(13, X_CYCLES, 0);
                    a.add_x(13, 13, X_ISSUE);
                    a.add_x_imm(13, 13, 2);
                    a.str_x(13, X_CYCLES, 0);
                    // last RAM access + data bus latch
                    a.ldr_x(12, X_RUN, off::LOAD_STATE as u32 + 16);
                    a.str_x(13, 12, 0);
                    a.ldr_x(12, X_RUN, off::LOAD_STATE as u32 + 24);
                    a.str_w(14, 12, 0);
                    fast_store = Some(a.b());
                }
                let fast = (!store).then(|| {
                    let helper = emit_fast_load(&mut a, word);
                    let done = a.b();
                    for fixup in helper {
                        a.bind(fixup);
                    }
                    done
                });
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                // Form the address again for the helper (register values
                // have not changed since).
                load_reg(&mut a, 9, (word >> 21) & 0x1f);
                a.mov32(10, (word as i16) as i32 as u32);
                a.add_w(1, 9, 10);
                a.mov_x(0, X_RUN);
                if store {
                    load_reg(&mut a, 2, (word >> 16) & 0x1f);
                    a.mov32(3, word);
                    let helper = match step {
                        Step::StoreWord => jit_ram_store32 as *const () as usize as u64,
                        Step::StoreHalf => jit_ram_store16 as *const () as usize as u64,
                        _ => jit_ram_store8 as *const () as usize as u64,
                    };
                    a.mov64(16, helper);
                } else {
                    a.mov32(2, word);
                    a.mov64(16, jit_ram_load as *const () as usize as u64);
                }
                a.blr(16);
                if let Some(done) = fast {
                    a.bind(done);
                }
                if let Some(done) = fast_store {
                    a.bind(done);
                }
                a.mov_x(X_ISSUE, ZR);
                let rt = (word >> 16) & 0x1f;
                if !store && rt != 0 {
                    a.str_w(0, X_RUN, off::PEND_VAL as u32);
                    a.mov32(13, rt);
                    a.str_w(13, X_RUN, off::PEND_REG as u32);
                }
                if maybe_pending {
                    emit_commit_taken(&mut a);
                }
                a.add_x_imm(X_RAN, X_RAN, 1);
                if store {
                    // A store into the block's own words: RAM no longer
                    // matches it for the GTE hazard, which compiled code
                    // needs while interrupts are enabled.
                    let off_irq = a.cbz_w(X_IRQ);
                    a.ldr_w(10, X_RUN, off::RAM_OK as u32);
                    exits.push(a.cbz_w(10));
                    a.bind(off_irq);
                }
                let joined = a.b();
                let mut sp_join = Vec::new();
                // The general path: scratchpad, devices, misaligned, KSEG2.
                for fixup in slow {
                    a.bind(fixup);
                }
                // Inline scratchpad access (aligned, cached segment): the
                // geometry engine's working memory is hammered with plain
                // LW/LHU stores and loads; do what quiet_memory_access does
                // without the helper call. Anything outside falls through.
                {
                    let state = off::LOAD_STATE as u32;
                    let opcode = word >> 26;
                    let rt = (word >> 16) & 0x1f;
                    let mut fallback = Vec::new();
                    a.ldr_w(10, X_RUN, off::SCRATCH_OK as u32);
                    fallback.push(a.cbz_w(10));
                    // KSEG1 (0xa000_0000..0xbfff_ffff) is the uncached
                    // alias and not the scratchpad.
                    a.lsr_w_imm(10, 9, 29);
                    a.cmp_w_imm(10, 5);
                    fallback.push(a.b_cond(Cond::Eq));
                    // offset = (addr & 0x1fff_ffff) - 0x1f80_0000, in 0..0x400
                    a.mov32(11, 0x1fff_ffff);
                    a.and_w(10, 9, 11);
                    a.mov32(11, 0x1f80_0000);
                    a.sub_w(10, 10, 11);
                    a.cmp_w_imm(10, 0x3ff);
                    fallback.push(a.b_cond(Cond::Hi));
                    a.ldr_x(12, X_RUN, off::SCRATCH as u32);
                    a.add_x(12, 12, 10);
                    // quiet_memory_access advances the clock by
                    // run.issue + cycle_cost (the issue plus one).
                    a.ldr_x(13, X_RUN, off::DECAY as u32);
                    a.add_x(13, 13, X_ISSUE);
                    a.add_x_imm(13, 13, 1);
                    a.str_x(13, X_RUN, off::DECAY as u32);
                    a.ldr_x(13, X_CYCLES, 0);
                    a.add_x(13, 13, X_ISSUE);
                    a.add_x_imm(13, 13, 1);
                    a.str_x(13, X_CYCLES, 0);
                    if !store {
                        match opcode {
                            0x23 => {
                                a.ldr_w(0, 12, 0);
                                a.ldr_x(14, X_RUN, state + 24);
                                a.str_w(0, 14, 0);
                            }
                            0x21 | 0x25 => {
                                a.ldrh_w(11, 12);
                                if opcode == 0x21 {
                                    a.lsl_w_imm(0, 11, 16);
                                    a.asr_w_imm(0, 0, 16);
                                } else {
                                    a.mov_w(0, 11);
                                }
                                // Merge the halfword into the data-bus latch.
                                a.mov32(12, 2);
                                a.and_w(12, 10, 12);
                                a.lsl_w_imm(12, 12, 3);
                                a.mov32(13, 0xffff);
                                a.lslv_w(13, 13, 12);
                                a.orn_w(15, ZR, 13);
                                a.ldr_x(14, X_RUN, state + 24);
                                a.ldr_w(13, 14, 0);
                                a.and_w(13, 13, 15);
                                a.lslv_w(15, 11, 12);
                                a.orr_w(13, 13, 15);
                                a.str_w(13, 14, 0);
                            }
                            _ => {
                                a.ldrb_w(11, 12);
                                if opcode == 0x20 {
                                    a.lsl_w_imm(0, 11, 24);
                                    a.asr_w_imm(0, 0, 24);
                                } else {
                                    a.mov_w(0, 11);
                                }
                                a.mov32(12, 3);
                                a.and_w(12, 10, 12);
                                a.lsl_w_imm(12, 12, 3);
                                a.mov32(13, 0xff);
                                a.lslv_w(13, 13, 12);
                                a.orn_w(15, ZR, 13);
                                a.ldr_x(14, X_RUN, state + 24);
                                a.ldr_w(13, 14, 0);
                                a.and_w(13, 13, 15);
                                a.lslv_w(15, 11, 12);
                                a.orr_w(13, 13, 15);
                                a.str_w(13, 14, 0);
                            }
                        }
                    } else {
                        load_reg(&mut a, 14, rt);
                        a.ldr_x(15, X_RUN, state + 24);
                        a.str_w(14, 15, 0);
                        match opcode {
                            0x2b => a.str_w(14, 12, 0),
                            0x29 => a.strh_w(14, 12),
                            _ => a.strb_w(14, 12),
                        }
                    }
                    // Commit the load in flight to the guest register
                    // file (the slow helper does this too), then queue
                    // this load or clear the pending load.
                    a.ldr_w(14, X_RUN, off::PEND_REG as u32);
                    let no_commit = a.cbz_w(14);
                    a.ldr_w(15, X_RUN, off::PEND_VAL as u32);
                    a.str_w_idx4(15, X_GPRS, 14);
                    a.bind(no_commit);
                    if !store && rt != 0 {
                        a.str_w(0, X_RUN, off::PEND_VAL as u32);
                        a.mov32(13, rt);
                        a.str_w(13, X_RUN, off::PEND_REG as u32);
                    } else {
                        a.str_w(ZR, X_RUN, off::PEND_REG as u32);
                    }
                    // A memory op ends any load shadow; the quiet path
                    // leaves the clock issue applied and RAN incremented.
                    a.str_w(ZR, X_RUN, off::SHADOW as u32);
                    a.mov_x(13, ZR);
                    a.str_x(13, X_RUN, off::ISSUE as u32);
                    a.add_x_imm(X_RAN, X_RAN, 1);
                    a.str_x(X_RAN, X_RUN, off::RAN as u32);
                    a.mov_x(X_ISSUE, ZR);
                    // Stop after the op when RAM no longer matches the
                    // block with interrupts enabled (the helper returns
                    // NATIVE_STOP in that case).
                    a.ldr_w(13, X_RUN, off::RAM_OK as u32);
                    let ram_ok_jump = a.cbnz_w(13);
                    a.ldr_w(13, X_RUN, off::IRQ_ENABLED as u32);
                    let irq_off_jump = a.cbz_w(13);
                    exits.push(a.b());
                    a.bind(ram_ok_jump);
                    a.bind(irq_off_jump);
                    sp_join.push(a.b());
                    for fixup in fallback {
                        a.bind(fixup);
                    }
                }
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(
                    &mut a,
                    jit_fast_device as *const () as usize as u64,
                    i as u32,
                );
                a.cmp_w_imm(0, 2);
                let slow_helper = a.b_cond(Cond::Eq);
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                exits.push(a.cbnz_w(0));
                let fast_done = a.b();
                a.bind(slow_helper);
                // The generic helper path (RAM page conflicts, slow devices,
                // misaligned and KSEG2 accesses). Fast-device misses leave the
                // batch and CPU state untouched.
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(
                    &mut a,
                    jit_batch_memory as *const () as usize as u64,
                    i as u32,
                );
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                // A device access may have moved the clock limit.
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                exits.push(a.cbnz_w(0));
                a.bind(fast_done);
                a.bind(joined);
                for fixup in sp_join {
                    a.bind(fixup);
                }
                maybe_pending = !store;
            }
            Step::Memory | Step::MulDiv(_) | Step::GteOp | Step::Other => {
                // The budget and clock checks come before the hazard's
                // sample, as in the batch: a sample that consumed a GTE
                // command's watch must not be followed by a stop.
                emit_budget_checks(&mut a, &mut exits);
                emit_gte_check(
                    &mut a,
                    op.flags,
                    op.class == OpClass::GteCommand,
                    i,
                    pc,
                    &mut exits,
                );
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                if matches!(step, Step::Memory) {
                    call(
                        &mut a,
                        jit_fast_gte_mem as *const () as usize as u64,
                        i as u32,
                    );
                    a.cmp_w_imm(0, 2);
                    let slow = a.b_cond(Cond::Eq);
                    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                    a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                    a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                    exits.push(a.cbnz_w(0));
                    let done = a.b();
                    a.bind(slow);
                    a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                    a.str_x(X_RAN, X_RUN, off::RAN as u32);
                    call(
                        &mut a,
                        jit_batch_memory as *const () as usize as u64,
                        i as u32,
                    );
                    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                    a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                    a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                    exits.push(a.cbnz_w(0));
                    a.bind(done);
                } else {
                    call(
                        &mut a,
                        jit_batch_other as *const () as usize as u64,
                        i as u32,
                    );
                    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                    a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                    a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                    exits.push(a.cbnz_w(0));
                }
                maybe_pending = true;
            }
        }
    }
    if steps.len() == block.ops.len() {
        // Every op ran: on to the next block, straight through a linked
        // exit when its checks hold, else by `jit_chain` (which links it).
        emit_link_exit(&mut a, block, cells);
        a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
        a.str_x(X_RAN, X_RUN, off::RAN as u32);
        a.mov_x(0, X_RUN);
        a.mov64(16, jit_chain as *const () as usize as u64);
        a.blr(16);
        let back = a.cbz_x(0);
        a.br(0);
        a.bind(back);
        let done = a.b();
        for fixup in exits {
            a.bind(fixup);
        }
        a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
        a.str_x(X_RAN, X_RUN, off::RAN as u32);
        a.bind(done);
        emit_epilogue(&mut a);
        for (word, resume, branch) in cold_shadow {
            let start = a.pos();
            a.bind_to(branch, start);
            emit_issue_shadow_cold(&mut a, word, resume);
        }
        return a;
    }
    for fixup in exits {
        a.bind(fixup);
    }
    a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
    a.str_x(X_RAN, X_RUN, off::RAN as u32);
    emit_epilogue(&mut a);
    for (word, resume, branch) in cold_shadow {
        let start = a.pos();
        a.bind_to(branch, start);
        emit_issue_shadow_cold(&mut a, word, resume);
    }
    a
}

/// The linked exit at the end of a block: [`Cpu::chain_fast`]'s checks
/// and work inline, with the next block taken from the exit's
/// [`LinkCell`]. Falls through, with `run.link` pointing at the cell, to
/// the `jit_chain` call when a check fails.
///
/// [`Cpu::chain_fast`]: emulator_core::Cpu
fn emit_link_exit(a: &mut Asm, block: &Block, cells: [u64; 2]) {
    let n = block.ops.len();
    let mut slow = Vec::new();
    let branch = if block.ops[n - 1].flags & op_flags::DELAY_SLOT != 0 {
        match classify(block.ops[n - 2].word) {
            Class::Branch(branch) => Some(branch),
            _ => None,
        }
    } else {
        None
    };
    match branch {
        None => a.mov64(11, cells[1]),
        Some(branch) => {
            use crate::decode::Branch;
            let pc = block.vaddr.wrapping_add(4 * (n as u32 - 2));
            let word = block.ops[n - 2].word;
            let unconditional =
                matches!(branch, Branch::J | Branch::Jal | Branch::Jr | Branch::Jalr);
            let not_taken = if unconditional {
                None
            } else {
                a.ldr_w(10, X_RUN, off::TAKEN as u32);
                Some(a.cbz_w(10))
            };
            a.mov64(11, cells[0]);
            // The branch-boundary work has nothing to do below the quiet
            // clock and with no interrupt pending or SR written.
            a.ldr_x(9, X_CYCLES, 0);
            a.add_x(9, 9, X_ISSUE);
            // A delay-slot stall can complete GPU DMA beyond the soft
            // quiet limit before the cached boundary deadline expires.
            a.cmp_x(9, X_LIMIT);
            slow.push(a.b_cond(Cond::Hs));
            a.ldr_x(10, X_RUN, off::BOUNDARY_UNTIL as u32);
            a.cmp_x(9, 10);
            slow.push(a.b_cond(Cond::Hs));
            a.ldr_w(10, X_RUN, off::SLOW_BOUNDARY as u32);
            slow.push(a.cbnz_w(10));
            match branch {
                Branch::Jr | Branch::Jalr => {
                    // Kernel call vectors (low addresses) the slow way; the
                    // cell holds the target it was linked for.
                    a.ldr_w(12, X_RUN, off::TARGET as u32);
                    a.mov32(13, 0x1f_ffff);
                    a.and_w(13, 12, 13);
                    a.cmp_w_imm(13, 0x100);
                    slow.push(a.b_cond(Cond::Lo));
                    a.ldr_w(13, 11, cell::VADDR as u32);
                    a.cmp_w(13, 12);
                    let primary_hit = a.b_cond(Cond::Eq);
                    // Indirect target (e.g. `jr ra' return) not in this
                    // exit's cell: resolve the per-block fast link cache
                    // inline instead of falling back to the Rust chain.
                    a.mov32(13, 3);
                    a.and_w(13, 12, 13);
                    slow.push(a.cbnz_w(13)); // must be word aligned
                    a.lsr_w_imm(13, 12, 28);
                    a.cmp_w_imm(13, 0xa);
                    slow.push(a.b_cond(Cond::Hs)); // KSEG1/KSEG2
                    a.mov32(13, 0x1fff_ffff);
                    a.and_w(13, 12, 13);
                    a.lsr_w_imm(14, 13, 23);
                    slow.push(a.cbnz_w(14)); // phys >= 8 MiB (BIOS/IO)
                    a.lsr_w_imm(14, 13, 16);
                    slow.push(a.cbz_w(14)); // HLE kernel area
                    a.lsr_w_imm(14, 13, 2);
                    a.mov32(15, 0x7ffff);
                    a.and_w(14, 14, 15);
                    a.ldr_x(15, X_RUN, off::SLOTS as u32);
                    a.ldr_w_idx4(13, 15, 14);
                    slow.push(a.cbz_w(13)); // no block at target
                    a.mov32(10, 1);
                    a.sub_w(13, 13, 10);
                    a.lsr_w_imm(10, 13, 13);
                    slow.push(a.cbnz_w(10)); // beyond fast-link cache
                    a.lsl_w_imm(13, 13, 7);
                    a.ldr_x(11, X_RUN, off::FAST_LINKS as u32);
                    a.add_x(11, 11, 13);
                    a.ldr_w(13, 11, cell::VADDR as u32);
                    a.cmp_w(13, 12);
                    slow.push(a.b_cond(Cond::Ne));
                    a.ldr_x(13, 11, cell::ENTRY as u32);
                    slow.push(a.cbz_x(13));
                    a.bind(primary_hit);
                }
                _ => {
                    let target = if matches!(branch, Branch::J | Branch::Jal) {
                        (pc.wrapping_add(4) & 0xf000_0000) | ((word & 0x03ff_ffff) << 2)
                    } else {
                        pc.wrapping_add(4)
                            .wrapping_add((((word as i16) as i32) << 2) as u32)
                    };
                    let base = (target >> 20) & 0x0ffc;
                    if matches!(base, 0x000 | 0x800 | 0xa00) && target & 0x1f_ffff < 0x100 {
                        slow.push(a.b());
                    }
                }
            }
            a.str_x(9, X_RUN, off::LAST_BOUNDARY as u32);
            if let Some(fixup) = not_taken {
                let joined = a.b();
                a.bind(fixup);
                a.mov64(11, cells[1]);
                a.bind(joined);
            }
        }
    }
    // x11 = the cell. Budget, watch, linked, still current.
    a.cmp_x(X_RAN, X_BUDGET);
    slow.push(a.b_cond(Cond::Hs));
    a.ldr_w(10, X_RUN, off::WATCH as u32);
    slow.push(a.cbnz_w(10));
    a.ldr_x(12, 11, cell::ENTRY as u32);
    slow.push(a.cbz_x(12));
    a.ldr_x(13, X_RUN, off::EPOCH_PTR as u32);
    a.ldr_x(13, 13, 0);
    a.ldr_x(14, X_RUN, off::LINK_GEN_PTR as u32);
    a.ldr_x(14, 14, 0);
    a.add_x(13, 13, 14);
    a.ldr_x(15, 11, cell::GEN as u32);
    a.cmp_x(13, 15);
    let current = a.b_cond(Cond::Eq);
    // Keep the recomputed generation so a stale epoch can be refreshed
    // in place below once the target's own I-cache lines still match.
    a.mov_x(9, 13);
    // Some line of the I-cache changed since the link was made. That says
    // nothing about the target's own lines: with the block table unchanged
    // (x14 = its link generation), they are what counts.
    a.ldr_x(15, 11, cell::BLOCKS_GEN as u32);
    a.cmp_x(14, 15);
    slow.push(a.b_cond(Cond::Ne));
    a.ldr_w(10, 11, cell::LINES as u32);
    slow.push(a.cbz_w(10));
    a.ldr_x(13, X_RUN, off::GENS as u32);
    let mut line_done = Vec::new();
    for (i, (line_off, gen_off)) in [
        (cell::LINE1, cell::GEN1),
        (cell::LINE2, cell::GEN2),
        (cell::LINE3, cell::GEN3),
        (cell::LINE4, cell::GEN4),
    ]
    .iter()
    .enumerate()
    {
        a.ldr_w(14, 11, *line_off as u32);
        a.ldr_w_idx4(14, 13, 14);
        a.ldr_w(15, 11, *gen_off as u32);
        a.cmp_w(14, 15);
        slow.push(a.b_cond(Cond::Ne));
        if i < 3 {
            a.cmp_w_imm(10, i as u32 + 1);
            line_done.push(a.b_cond(Cond::Eq));
        }
    }
    for fixup in line_done {
        a.bind(fixup);
    }
    a.bind(current);
    // Refresh the link cell's generation to the current epoch/link gen:
    // an I-cache refill elsewhere in the program no longer forces every
    // already-valid link through the Rust `jit_chain` fallback.
    a.str_x(9, 11, cell::GEN as u32);
    // With interrupts enabled, RAM must still hold the target's words.
    let no_irq = a.cbz_w(X_IRQ);
    a.ldr_x(13, X_RUN, off::PAGES as u32);
    for (page, count) in [(cell::PAGE1, cell::COUNT1), (cell::PAGE2, cell::COUNT2)] {
        a.ldr_w(14, 11, page as u32);
        a.ldr_w_idx4(14, 13, 14);
        a.ldr_w(15, 11, count as u32);
        a.cmp_w(14, 15);
        slow.push(a.b_cond(Cond::Ne));
    }
    a.bind(no_irq);
    // Point `run` at the target and jump.
    a.ldr_x(13, 11, cell::OPS as u32);
    a.str_x(13, X_RUN, off::OPS as u32);
    for (from, to) in [
        (cell::VADDR, off::VADDR),
        (cell::OP_COUNT, off::OP_COUNT),
        (cell::BLOCK, off::BLOCK),
        (cell::AFTER_IS_GTE, off::AFTER_IS_GTE),
    ] {
        a.ldr_w(13, 11, from as u32);
        a.str_w(13, X_RUN, to as u32);
    }
    a.str_x(X_RAN, X_RUN, off::RAN0 as u32);
    a.str_w(X_IRQ, X_RUN, off::RAM_OK as u32);
    a.str_w(ZR, X_RUN, off::TAKEN as u32);
    a.br(12);
    for fixup in slow {
        a.bind(fixup);
    }
    a.str_x(11, X_RUN, off::LINK as u32);
}

fn emit_epilogue(a: &mut Asm) {
    a.ldp_x(19, 20, 16);
    a.ldp_x(21, 22, 32);
    a.ldp_x(23, 24, 48);
    a.ldp_x(25, 26, 64);
    a.ldp_x(27, 28, 80);
    a.ldp_x_post(29, 30, 96);
    a.ret();
}

/// w9 = the effective address of the memory op `word`; branches to the
/// returned fixup unless it is aligned, below KSEG2 and in main RAM.
fn emit_ram_address(a: &mut Asm, word: u32) -> Vec<crate::a64::Fixup> {
    let rs = (word >> 21) & 0x1f;
    let imm = (word as i16) as i32 as u32;
    let mut slow = Vec::new();
    load_reg(a, 9, rs);
    a.mov32(10, imm);
    a.add_w(9, 9, 10);
    let align = match word >> 26 {
        0x21 | 0x25 | 0x29 => 1,
        0x23 | 0x2b => 3,
        _ => 0,
    };
    if align != 0 {
        a.mov32(10, align);
        a.and_w(10, 9, 10);
        slow.push(a.cbnz_w(10));
    }
    // KSEG2 (cache control and above) goes the slow way.
    a.lsr_w_imm(10, 9, 30);
    a.cmp_w_imm(10, 3);
    slow.push(a.b_cond(Cond::Eq));
    // Physical address below the end of the RAM mirrors.
    a.mov32(10, 0x1fff_ffff);
    a.and_w(10, 9, 10);
    a.lsr_w_imm(10, 10, 23);
    slow.push(a.cbnz_w(10));
    slow
}

/// A main-RAM load at w9 (checked aligned and in RAM) in the common case,
/// leaving the value in w0; what `jit_ram_load` does, inline: no GPU DMA
/// transfer in flight to wait for, no I-cache
/// fill still using the bus, no DRAM refresh due and the load's end below
/// the quiet limit, so the load costs its six wait clocks, and it comes from
/// cached code (the fetch was a hit), so
/// a load shadow starts. The clock moves here; its GPU decay is left in
/// `run.decay`. Returns the jumps to the helper for the other cases.
fn emit_fast_load(a: &mut Asm, word: u32) -> Vec<crate::a64::Fixup> {
    const LOAD_WAIT: u32 = 6;
    let state = off::LOAD_STATE as u32;
    let mut helper = Vec::new();
    // x10 = now, the clock with this op's issue applied.
    a.ldr_x(10, X_CYCLES, 0);
    a.add_x(10, 10, X_ISSUE);
    a.ldr_x(13, X_RUN, state);
    a.ldr_x(13, 13, 0);
    a.cmp_x(10, 13);
    helper.push(a.b_cond(Cond::Lo));
    a.ldr_x(13, X_RUN, state + 8);
    a.ldr_x(13, 13, 0);
    a.cmp_x(10, 13);
    helper.push(a.b_cond(Cond::Hs));
    // The wait must stay below the quiet limit too: past it, moving the
    // clock can run a GPU list walk, which the helper's clock does.
    a.add_x_imm(14, 10, LOAD_WAIT);
    a.cmp_x(14, X_LIMIT);
    helper.push(a.b_cond(Cond::Hs));
    a.ldr_x(13, X_RUN, state + 16);
    a.str_x(10, 13, 0);
    a.str_x(14, X_CYCLES, 0);
    a.ldr_x(13, X_RUN, off::DECAY as u32);
    a.add_x(13, 13, X_ISSUE);
    a.add_x_imm(13, 13, LOAD_WAIT);
    a.str_x(13, X_RUN, off::DECAY as u32);
    a.mov_x(X_ISSUE, ZR);
    // x14 = the host address.
    a.mov32(13, 0x1f_ffff);
    a.and_w(13, 9, 13);
    a.ldr_x(14, X_RUN, off::RAM as u32);
    a.add_x(14, 14, 13);
    a.ldr_x(15, X_RUN, state + 24);
    let op = word >> 26;
    if op == 0x23 {
        a.ldr_w(0, 14, 0);
        a.str_w(0, 15, 0);
    } else {
        // Byte or halfword: merge it into the latch at its lane.
        let (lane_mask, width_mask) = if matches!(op, 0x21 | 0x25) {
            a.ldrh_w(0, 14);
            (2, 0xffff)
        } else {
            a.ldrb_w(0, 14);
            (3, 0xff)
        };
        a.mov32(12, lane_mask);
        a.and_w(12, 9, 12);
        a.lsl_w_imm(12, 12, 3);
        a.mov32(13, width_mask);
        a.lslv_w(13, 13, 12);
        a.orn_w(11, ZR, 13);
        a.ldr_w(13, 15, 0);
        a.and_w(13, 13, 11);
        a.lslv_w(11, 0, 12);
        a.orr_w(13, 13, 11);
        a.str_w(13, 15, 0);
        match op {
            0x20 => {
                a.lsl_w_imm(0, 0, 24);
                a.asr_w_imm(0, 0, 24);
            }
            0x21 => {
                a.lsl_w_imm(0, 0, 16);
                a.asr_w_imm(0, 0, 16);
            }
            _ => {}
        }
    }
    // The load shadow starts.
    a.movz_w(13, 1, 0);
    a.str_w(13, X_RUN, off::SHADOW as u32);
    a.str_w(ZR, X_RUN, off::SHADOW_POS as u32);
    a.mov32(13, (word >> 16) & 0x1f);
    a.str_w(13, X_RUN, off::SHADOW_REG as u32);
    helper
}

/// Take the load in flight into w27/w28 and clear it (the op about to run
/// commits it afterwards, as the step does).
fn emit_take_pending(a: &mut Asm) {
    a.ldr_w(W_OLD_REG, X_RUN, off::PEND_REG as u32);
    a.ldr_w(W_OLD_VAL, X_RUN, off::PEND_VAL as u32);
    a.str_w(ZR, X_RUN, off::PEND_REG as u32);
}

/// Commit the load taken by [`emit_take_pending`] (memory ops never write a
/// register through the squashing path).
fn emit_commit_taken(a: &mut Asm) {
    let none = a.cbz_w(W_OLD_REG);
    a.str_w_idx4(W_OLD_VAL, X_GPRS, W_OLD_REG);
    a.bind(none);
}

// ============================================================================
// KidBox Fast Performance Mode Emitter (`fast_mode == true`)
// ============================================================================

/// In `fast_mode`, x26 holds `run.ram` (main RAM base pointer) instead of `irq_enabled`.
const X_RAM: u8 = 26;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadState {
    /// Dynamic `run.pend_reg` / `run.pend_val` holds any pending load.
    Unknown,
    /// Guaranteed `run.pend_reg == 0`.
    None,
    /// `W_OLD_VAL` holds the pending load value for guest reg `r` (1..31),
    /// and `run.pend_reg == 0` in memory.
    Static(u8),
}

enum ColdStub {
    Load {
        branch: crate::a64::Fixup,
        resume: usize,
        index: u32,
        word: u32,
        prev_load: LoadState,
        rem_cycles: u32,
    },
    Store {
        branch: crate::a64::Fixup,
        resume: usize,
        index: u32,
        word: u32,
        prev_load: LoadState,
        rem_cycles: u32,
    },
    AddTrap {
        branch: crate::a64::Fixup,
        index: u32,
        prev_load: LoadState,
        pending_ran: u32,
        pending_cycles: u32,
    },
    Div {
        branches: Vec<crate::a64::Fixup>,
        resume: usize,
        index: u32,
        prev_load: LoadState,
        rem_cycles: u32,
    },
    HelperFallback {
        branch: crate::a64::Fixup,
        resume: usize,
        index: u32,
        helper: u64,
        rem_cycles: u32,
    },
}

fn emit_addr_w9(a: &mut Asm, word: u32) {
    let rs = (word >> 21) & 0x1f;
    let simm = (word as i16) as i32;
    load_reg(a, 9, rs);
    if simm == 0 {
        // w9 already holds addr
    } else if (0..4096).contains(&simm) {
        a.add_w_imm(9, 9, simm as u32);
    } else if (-4095..0).contains(&simm) {
        a.sub_w_imm(9, 9, (-simm) as u32);
    } else {
        a.mov32(10, simm as u32);
        a.add_w(9, 9, 10);
    }
}

fn emit_commit_fast(a: &mut Asm, state: LoadState, squash_dest: Option<u8>) {
    match state {
        LoadState::None => {}
        LoadState::Unknown => emit_commit(a, squash_dest),
        LoadState::Static(r) => {
            if squash_dest != Some(r) {
                a.str_w(W_OLD_VAL, X_GPRS, u32::from(r) * 4);
            }
        }
    }
}

fn emit_materialize_load(a: &mut Asm, state: LoadState) {
    if let LoadState::Static(r) = state {
        a.movz_w(13, u16::from(r), 0);
        a.str_w(13, X_RUN, off::PEND_REG as u32);
        a.str_w(W_OLD_VAL, X_RUN, off::PEND_VAL as u32);
    }
}

fn flush_ran_cycles(a: &mut Asm, pending_ran: &mut u32, pending_cycles: &mut u32) {
    if *pending_ran != 0 {
        a.add_x_imm(X_RAN, X_RAN, *pending_ran);
        *pending_ran = 0;
    }
    if *pending_cycles != 0 {
        a.add_x_imm(X_ISSUE, X_ISSUE, *pending_cycles);
        *pending_cycles = 0;
    }
}

fn fast_step_max_cycles(step: &Step, word: u32) -> u32 {
    match step {
        Step::Load | Step::Memory => 7,
        Step::StoreWord | Step::StoreHalf | Step::StoreByte => 3,
        Step::GteOp if word & (1 << 25) != 0 => 24,
        _ => 1,
    }
}

/// Compact AArch64 emitter for KidBox `fast_mode`:
/// - Single budget/clock check at block entry
/// - Zero load-shadow / GTE-IRQ-hazard / data-bus-latch / DRAM-refresh overhead
/// - 4-insn inline KUSEG/KSEG0 RAM loads and 11-insn inline RAM stores (with SMC page bump)
/// - Static load-delay slot tracking via W_OLD_VAL
/// - Inline MULT/MULTU/DIV/DIVU/MFHI/MFLO/MTHI/MTLO
/// - All cold/slow paths placed out-of-line after the epilogue to fit in 32 KiB L1 I-cache
fn emit_fast(block: &Block, steps: &[Step], cells: [u64; 2]) -> Asm {
    let mut a = Asm::default();
    // Prologue: exact same 32-byte NATIVE_CHAIN_OFFSET and 60-byte NATIVE_BODY_OFFSET.
    a.stp_x_pre(29, 30, -96);
    a.mov_fp_sp();
    a.stp_x(19, 20, 16);
    a.stp_x(21, 22, 32);
    a.stp_x(23, 24, 48);
    a.stp_x(25, 26, 64);
    a.stp_x(27, 28, 80);
    a.mov_x(X_RUN, 0);
    assert_eq!(a.pos() * 4, NATIVE_CHAIN_OFFSET);
    a.ldr_x(X_CYCLES, X_RUN, off::CYCLES as u32);
    a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
    a.ldr_x(X_GPRS, X_RUN, off::GPRS as u32);
    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
    a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
    a.ldr_x(X_BUDGET, X_RUN, off::BUDGET_LEFT as u32);
    a.ldr_x(X_RAM, X_RUN, off::RAM as u32);
    assert_eq!(a.pos() * 4, NATIVE_BODY_OFFSET);

    // Precompute per-step conservative cycle costs and suffix sums.
    let costs: Vec<u32> = steps
        .iter()
        .enumerate()
        .map(|(i, s)| fast_step_max_cycles(s, block.ops[i].word))
        .collect();
    let total_max_cycles: u32 = costs.iter().sum();
    let mut rem_cycles = vec![0u32; steps.len()];
    let mut acc = 0u32;
    for i in (0..steps.len()).rev() {
        rem_cycles[i] = acc;
        acc += costs[i];
    }

    let mut entry_exits = Vec::new();
    let mut direct_epilogue = Vec::new();
    let mut cold_stubs: Vec<ColdStub> = Vec::new();

    // Single block-entry budget & clock-limit check.
    a.add_x_imm(9, X_RAN, steps.len() as u32);
    a.cmp_x(9, X_BUDGET);
    entry_exits.push(a.b_cond(Cond::Hi));
    a.ldr_x(9, X_CYCLES, 0);
    a.add_x(9, 9, X_ISSUE);
    a.add_x_imm(9, 9, total_max_cycles.max(1));
    a.cmp_x(9, X_LIMIT);
    entry_exits.push(a.b_cond(Cond::Hs));

    let mut load_state = LoadState::Unknown;
    let mut pending_ran = 0u32;
    let mut pending_cycles = 0u32;

    for (i, step) in steps.iter().enumerate() {
        let op = block.ops[i];
        let word = op.word;
        let pc = block.vaddr.wrapping_add(4 * i as u32);
        match step {
            Step::Alu(alu) => {
                emit_alu(&mut a, *alu, word);
                let dest = alu_dest(Class::Alu(*alu), word);
                emit_commit_fast(&mut a, load_state, dest);
                load_state = LoadState::None;
                pending_ran += 1;
                pending_cycles += 1;
            }
            Step::Branch(branch) => {
                emit_branch_decision(&mut a, *branch, word, pc);
                a.str_w(11, X_RUN, off::TAKEN as u32);
                a.str_w(12, X_RUN, off::TARGET as u32);
                let dest = alu_dest(Class::Branch(*branch), word);
                emit_commit_fast(&mut a, load_state, dest);
                load_state = LoadState::None;
                pending_ran += 1;
                pending_cycles += 1;
            }
            Step::AddTrap(alu) => {
                let rs = (word >> 21) & 0x1f;
                let rt = (word >> 16) & 0x1f;
                let rd = (word >> 11) & 0x1f;
                let dest = match alu {
                    crate::decode::Alu::Add => {
                        load_reg(&mut a, 9, rs);
                        load_reg(&mut a, 10, rt);
                        a.adds_w(13, 9, 10);
                        rd
                    }
                    crate::decode::Alu::Sub => {
                        load_reg(&mut a, 9, rs);
                        load_reg(&mut a, 10, rt);
                        a.subs_w(13, 9, 10);
                        rd
                    }
                    crate::decode::Alu::Addi => {
                        load_reg(&mut a, 9, rs);
                        a.mov32(10, (word as i16) as i32 as u32);
                        a.adds_w(13, 9, 10);
                        rt
                    }
                    _ => unreachable!(),
                };
                let slow = a.b_cond(Cond::Vs);
                cold_stubs.push(ColdStub::AddTrap {
                    branch: slow,
                    index: i as u32,
                    prev_load: load_state,
                    pending_ran,
                    pending_cycles,
                });
                store_reg(&mut a, 13, dest);
                emit_commit_fast(&mut a, load_state, Some(dest as u8));
                load_state = LoadState::None;
                pending_ran += 1;
                pending_cycles += 1;
            }
            Step::MulDiv(funct) => {
                let rs = (word >> 21) & 0x1f;
                let rt = (word >> 16) & 0x1f;
                let rd = (word >> 11) & 0x1f;
                match *funct {
                    0x10 | 0x12 => {
                        // MFHI / MFLO
                        let ptr_off = if *funct == 0x10 {
                            off::HI_PTR
                        } else {
                            off::LO_PTR
                        };
                        if rd != 0 {
                            a.ldr_x(9, X_RUN, ptr_off as u32);
                            a.ldr_w(11, 9, 0);
                            store_reg(&mut a, 11, rd);
                        }
                        emit_commit_fast(&mut a, load_state, Some(rd as u8));
                        load_state = LoadState::None;
                        pending_ran += 1;
                        pending_cycles += 1;
                    }
                    0x11 | 0x13 => {
                        // MTHI / MTLO
                        let ptr_off = if *funct == 0x11 {
                            off::HI_PTR
                        } else {
                            off::LO_PTR
                        };
                        load_reg(&mut a, 9, rs);
                        a.ldr_x(10, X_RUN, ptr_off as u32);
                        a.str_w(9, 10, 0);
                        emit_commit_fast(&mut a, load_state, None);
                        load_state = LoadState::None;
                        pending_ran += 1;
                        pending_cycles += 1;
                    }
                    0x18 | 0x19 => {
                        // MULT / MULTU
                        load_reg(&mut a, 9, rs);
                        load_reg(&mut a, 10, rt);
                        if *funct == 0x18 {
                            a.smull(11, 9, 10);
                        } else {
                            a.umull(11, 9, 10);
                        }
                        a.ldr_x(12, X_RUN, off::LO_PTR as u32);
                        a.str_w(11, 12, 0);
                        a.lsr_x_imm(11, 11, 32);
                        a.ldr_x(12, X_RUN, off::HI_PTR as u32);
                        a.str_w(11, 12, 0);
                        emit_commit_fast(&mut a, load_state, None);
                        load_state = LoadState::None;
                        pending_ran += 1;
                        pending_cycles += 1;
                    }
                    0x1a | 0x1b => {
                        // DIV / DIVU: flush ran/cycles before branching to cold stub on d==0 or signed overflow
                        flush_ran_cycles(&mut a, &mut pending_ran, &mut pending_cycles);
                        load_reg(&mut a, 9, rs);
                        load_reg(&mut a, 10, rt);
                        let mut slow = vec![a.cbz_w(10)];
                        if *funct == 0x1a {
                            // Guard INT_MIN / -1 (fall back on any divisor == -1)
                            a.add_w_imm(11, 10, 1);
                            slow.push(a.cbz_w(11));
                            a.sdiv_w(11, 9, 10);
                        } else {
                            a.udiv_w(11, 9, 10);
                        }
                        a.msub_w(12, 11, 10, 9);
                        a.ldr_x(13, X_RUN, off::LO_PTR as u32);
                        a.str_w(11, 13, 0);
                        a.ldr_x(13, X_RUN, off::HI_PTR as u32);
                        a.str_w(12, 13, 0);
                        emit_commit_fast(&mut a, load_state, None);
                        a.add_x_imm(X_RAN, X_RAN, 1);
                        a.add_x_imm(X_ISSUE, X_ISSUE, 1);
                        let resume = a.pos();
                        cold_stubs.push(ColdStub::Div {
                            branches: slow,
                            resume,
                            index: i as u32,
                            prev_load: load_state,
                            rem_cycles: rem_cycles[i],
                        });
                        load_state = LoadState::None;
                    }
                    _ => unreachable!(),
                }
            }
            Step::Load => {
                flush_ran_cycles(&mut a, &mut pending_ran, &mut pending_cycles);
                let opcode = word >> 26;
                let rt = ((word >> 16) & 0x1f) as u8;
                emit_addr_w9(&mut a, word);
                a.and_w_imm_7fffffff(10, 9);
                let imms = match opcode {
                    0x23 => 12,        // 0xffe0_0003
                    0x21 | 0x25 => 11, // 0xffe0_0001
                    _ => 10,           // 0xffe0_0000
                };
                a.tst_w_imm(10, 11, imms);
                let to_cold = a.b_cond(Cond::Ne);
                let dst = if rt != 0 && !matches!(load_state, LoadState::Static(_)) {
                    W_OLD_VAL
                } else {
                    13
                };
                match opcode {
                    0x23 => a.ldr_w_reg(dst, X_RAM, 10),
                    0x21 => a.ldrsh_w_reg(dst, X_RAM, 10),
                    0x25 => a.ldrh_w_reg(dst, X_RAM, 10),
                    0x20 => a.ldrsb_w_reg(dst, X_RAM, 10),
                    _ => a.ldrb_w_reg(dst, X_RAM, 10),
                }
                emit_commit_fast(&mut a, load_state, None);
                if rt != 0 && dst != W_OLD_VAL {
                    a.mov_w(W_OLD_VAL, dst);
                }
                a.add_x_imm(X_RAN, X_RAN, 1);
                a.add_x_imm(X_ISSUE, X_ISSUE, 7);
                let resume = a.pos();
                cold_stubs.push(ColdStub::Load {
                    branch: to_cold,
                    resume,
                    index: i as u32,
                    word,
                    prev_load: load_state,
                    rem_cycles: rem_cycles[i],
                });
                load_state = if rt != 0 {
                    LoadState::Static(rt)
                } else {
                    LoadState::None
                };
            }
            Step::StoreWord | Step::StoreHalf | Step::StoreByte => {
                flush_ran_cycles(&mut a, &mut pending_ran, &mut pending_cycles);
                let rt = (word >> 16) & 0x1f;
                emit_addr_w9(&mut a, word);
                a.and_w_imm_7fffffff(10, 9);
                let imms = match step {
                    Step::StoreWord => 12, // 0xffe0_0003
                    Step::StoreHalf => 11, // 0xffe0_0001
                    _ => 10,               // 0xffe0_0000
                };
                a.tst_w_imm(10, 11, imms);
                let to_cold = a.b_cond(Cond::Ne);
                load_reg(&mut a, 14, rt);
                match step {
                    Step::StoreWord => a.str_w_reg(14, X_RAM, 10),
                    Step::StoreHalf => a.strh_w_reg(14, X_RAM, 10),
                    _ => a.strb_w_reg(14, X_RAM, 10),
                }
                // Increment 512-byte SMC chunk write count.
                a.lsr_w_imm(11, 10, 9);
                a.ldr_x(12, X_RUN, off::PAGES as u32);
                a.ldr_w_idx4(13, 12, 11);
                a.add_w_imm(13, 13, 1);
                a.str_w_idx4(13, 12, 11);
                emit_commit_fast(&mut a, load_state, None);
                a.add_x_imm(X_RAN, X_RAN, 1);
                a.add_x_imm(X_ISSUE, X_ISSUE, 3);
                let resume = a.pos();
                cold_stubs.push(ColdStub::Store {
                    branch: to_cold,
                    resume,
                    index: i as u32,
                    word,
                    prev_load: load_state,
                    rem_cycles: rem_cycles[i],
                });
                load_state = LoadState::None;
            }
            Step::Memory | Step::GteOp | Step::Other => {
                flush_ran_cycles(&mut a, &mut pending_ran, &mut pending_cycles);
                emit_materialize_load(&mut a, load_state);
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                match step {
                    Step::Memory => {
                        call(&mut a, jit_fast_gte_mem as *const () as usize as u64, i as u32);
                        a.cmp_w_imm(0, 2);
                        let slow = a.b_cond(Cond::Eq);
                        let resume = a.pos();
                        cold_stubs.push(ColdStub::HelperFallback {
                            branch: slow,
                            resume,
                            index: i as u32,
                            helper: jit_batch_memory as *const () as usize as u64,
                            rem_cycles: rem_cycles[i],
                        });
                    }
                    Step::GteOp => {
                        call(&mut a, jit_fast_gte_op as *const () as usize as u64, i as u32);
                        a.cmp_w_imm(0, 2);
                        let slow = a.b_cond(Cond::Eq);
                        let resume = a.pos();
                        cold_stubs.push(ColdStub::HelperFallback {
                            branch: slow,
                            resume,
                            index: i as u32,
                            helper: jit_batch_other as *const () as usize as u64,
                            rem_cycles: rem_cycles[i],
                        });
                    }
                    Step::Other => {
                        call(&mut a, jit_batch_other as *const () as usize as u64, i as u32);
                    }
                    _ => unreachable!(),
                }
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                direct_epilogue.push(a.cbnz_w(0));
                load_state = match step {
                    Step::Memory => LoadState::None,
                    Step::GteOp if word & (1 << 25) != 0 || matches!((word >> 21) & 0x1f, 4 | 6) => {
                        LoadState::None
                    }
                    _ => LoadState::Unknown,
                };
            }
        }
    }

    flush_ran_cycles(&mut a, &mut pending_ran, &mut pending_cycles);
    emit_materialize_load(&mut a, load_state);

    let epilogue_pos;
    if steps.len() == block.ops.len() {
        emit_link_exit_fast(&mut a, block, cells);
        a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
        a.str_x(X_RAN, X_RUN, off::RAN as u32);
        a.mov_x(0, X_RUN);
        a.mov64(16, jit_chain as *const () as usize as u64);
        a.blr(16);
        let back = a.cbz_x(0);
        a.br(0);
        a.bind(back);
        let done = a.b();
        for fixup in entry_exits {
            a.bind(fixup);
        }
        a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
        a.str_x(X_RAN, X_RUN, off::RAN as u32);
        a.bind(done);
        for fixup in direct_epilogue {
            a.bind(fixup);
        }
        epilogue_pos = a.pos();
        emit_epilogue(&mut a);
    } else {
        for fixup in entry_exits {
            a.bind(fixup);
        }
        a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
        a.str_x(X_RAN, X_RUN, off::RAN as u32);
        for fixup in direct_epilogue {
            a.bind(fixup);
        }
        epilogue_pos = a.pos();
        emit_epilogue(&mut a);
    }

    // Out-of-line cold stubs (never pollute hot L1 I-cache lines).
    for stub in cold_stubs {
        match stub {
            ColdStub::Load {
                branch,
                resume,
                index,
                word,
                prev_load,
                rem_cycles,
            } => {
                a.bind(branch);
                let opcode = word >> 26;
                let rt = ((word >> 16) & 0x1f) as u8;
                // Compact scratchpad fast check: w10 == w9 & 0x7fff_ffff.
                // Cached scratchpad (KUSEG 0x1f80_0000 / KSEG0 0x9f80_0000) maps
                // to 0x1f80_0000..0x1f80_03ff; KSEG1/KSEG2 never land here.
                let mut to_helper = Vec::new();
                a.mov32(11, 0x1f80_0000);
                a.sub_w(10, 10, 11);
                a.cmp_w_imm(10, 0x3ff);
                to_helper.push(a.b_cond(Cond::Hi));
                match opcode {
                    0x23 => {
                        a.tst_w_imm(10, 0, 1);
                        to_helper.push(a.b_cond(Cond::Ne));
                    }
                    0x21 | 0x25 => {
                        a.tst_w_imm(10, 0, 0);
                        to_helper.push(a.b_cond(Cond::Ne));
                    }
                    _ => {}
                }
                a.ldr_w(11, X_RUN, off::SCRATCH_OK as u32);
                to_helper.push(a.cbz_w(11));
                a.ldr_x(12, X_RUN, off::SCRATCH as u32);
                match opcode {
                    0x23 => a.ldr_w_reg(13, 12, 10),
                    0x21 => a.ldrsh_w_reg(13, 12, 10),
                    0x25 => a.ldrh_w_reg(13, 12, 10),
                    0x20 => a.ldrsb_w_reg(13, 12, 10),
                    _ => a.ldrb_w_reg(13, 12, 10),
                }
                emit_commit_fast(&mut a, prev_load, None);
                if rt != 0 {
                    a.mov_w(W_OLD_VAL, 13);
                }
                a.add_x_imm(X_RAN, X_RAN, 1);
                a.add_x_imm(X_ISSUE, X_ISSUE, 1);
                let back = a.b();
                a.bind_to(back, resume);

                for f in to_helper {
                    a.bind(f);
                }
                emit_materialize_load(&mut a, prev_load);
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(&mut a, jit_fast_device as *const () as usize as u64, index);
                a.cmp_w_imm(0, 2);
                let after = a.b_cond(Cond::Ne);
                call(&mut a, jit_batch_memory as *const () as usize as u64, index);
                a.bind(after);
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                let stop = a.cbnz_w(0);
                a.bind_to(stop, epilogue_pos);
                if rem_cycles != 0 {
                    a.ldr_x(9, X_CYCLES, 0);
                    a.add_x(9, 9, X_ISSUE);
                    a.add_x_imm(9, 9, rem_cycles);
                    a.cmp_x(9, X_LIMIT);
                    let lim = a.b_cond(Cond::Hs);
                    a.bind_to(lim, epilogue_pos);
                }
                if rt != 0 {
                    a.ldr_w(W_OLD_VAL, X_RUN, off::PEND_VAL as u32);
                    a.str_w(ZR, X_RUN, off::PEND_REG as u32);
                }
                let back2 = a.b();
                a.bind_to(back2, resume);
            }
            ColdStub::Store {
                branch,
                resume,
                index,
                word,
                prev_load,
                rem_cycles,
            } => {
                a.bind(branch);
                let opcode = word >> 26;
                let rt = (word >> 16) & 0x1f;
                let mut to_helper = Vec::new();
                a.mov32(11, 0x1f80_0000);
                a.sub_w(10, 10, 11);
                a.cmp_w_imm(10, 0x3ff);
                to_helper.push(a.b_cond(Cond::Hi));
                match opcode {
                    0x2b => {
                        a.tst_w_imm(10, 0, 1);
                        to_helper.push(a.b_cond(Cond::Ne));
                    }
                    0x29 => {
                        a.tst_w_imm(10, 0, 0);
                        to_helper.push(a.b_cond(Cond::Ne));
                    }
                    _ => {}
                }
                a.ldr_w(11, X_RUN, off::SCRATCH_OK as u32);
                to_helper.push(a.cbz_w(11));
                load_reg(&mut a, 14, rt);
                a.ldr_x(12, X_RUN, off::SCRATCH as u32);
                match opcode {
                    0x2b => a.str_w_reg(14, 12, 10),
                    0x29 => a.strh_w_reg(14, 12, 10),
                    _ => a.strb_w_reg(14, 12, 10),
                }
                emit_commit_fast(&mut a, prev_load, None);
                a.add_x_imm(X_RAN, X_RAN, 1);
                a.add_x_imm(X_ISSUE, X_ISSUE, 1);
                let back = a.b();
                a.bind_to(back, resume);

                for f in to_helper {
                    a.bind(f);
                }
                emit_materialize_load(&mut a, prev_load);
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(&mut a, jit_fast_device as *const () as usize as u64, index);
                a.cmp_w_imm(0, 2);
                let after = a.b_cond(Cond::Ne);
                call(&mut a, jit_batch_memory as *const () as usize as u64, index);
                a.bind(after);
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                let stop = a.cbnz_w(0);
                a.bind_to(stop, epilogue_pos);
                if rem_cycles != 0 {
                    a.ldr_x(9, X_CYCLES, 0);
                    a.add_x(9, 9, X_ISSUE);
                    a.add_x_imm(9, 9, rem_cycles);
                    a.cmp_x(9, X_LIMIT);
                    let lim = a.b_cond(Cond::Hs);
                    a.bind_to(lim, epilogue_pos);
                }
                let back2 = a.b();
                a.bind_to(back2, resume);
            }
            ColdStub::AddTrap {
                branch,
                index,
                prev_load,
                pending_ran,
                pending_cycles,
            } => {
                a.bind(branch);
                if pending_ran != 0 {
                    a.add_x_imm(X_RAN, X_RAN, pending_ran);
                }
                if pending_cycles != 0 {
                    a.add_x_imm(X_ISSUE, X_ISSUE, pending_cycles);
                }
                emit_materialize_load(&mut a, prev_load);
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(&mut a, jit_batch_other as *const () as usize as u64, index);
                let done = a.b();
                a.bind_to(done, epilogue_pos);
            }
            ColdStub::Div {
                branches,
                resume,
                index,
                prev_load,
                rem_cycles,
            } => {
                for f in branches {
                    a.bind(f);
                }
                emit_materialize_load(&mut a, prev_load);
                a.str_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.str_x(X_RAN, X_RUN, off::RAN as u32);
                call(&mut a, jit_batch_other as *const () as usize as u64, index);
                a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                let stop = a.cbnz_w(0);
                a.bind_to(stop, epilogue_pos);
                if rem_cycles != 0 {
                    a.ldr_x(9, X_CYCLES, 0);
                    a.add_x(9, 9, X_ISSUE);
                    a.add_x_imm(9, 9, rem_cycles);
                    a.cmp_x(9, X_LIMIT);
                    let lim = a.b_cond(Cond::Hs);
                    a.bind_to(lim, epilogue_pos);
                }
                let back = a.b();
                a.bind_to(back, resume);
            }
            ColdStub::HelperFallback {
                branch,
                resume,
                index,
                helper,
                rem_cycles,
            } => {
                a.bind(branch);
                call(&mut a, helper, index);
                if rem_cycles != 0 {
                    let stop = a.cbnz_w(0);
                    a.bind_to(stop, epilogue_pos);
                    a.ldr_x(X_ISSUE, X_RUN, off::ISSUE as u32);
                    a.ldr_x(X_RAN, X_RUN, off::RAN as u32);
                    a.ldr_x(X_LIMIT, X_RUN, off::LIMIT as u32);
                    a.ldr_x(9, X_CYCLES, 0);
                    a.add_x(9, 9, X_ISSUE);
                    a.add_x_imm(9, 9, rem_cycles);
                    a.cmp_x(9, X_LIMIT);
                    let lim = a.b_cond(Cond::Hs);
                    a.bind_to(lim, epilogue_pos);
                    a.movz_w(0, 0, 0);
                }
                let back = a.b();
                a.bind_to(back, resume);
            }
        }
    }

    a
}

/// Compact linked block exit for `fast_mode`: validates `blocks_gen` and RAM
/// SMC pages (`page1`/`page2`) without I-cache epoch/line checks.
fn emit_link_exit_fast(a: &mut Asm, block: &Block, cells: [u64; 2]) {
    let n = block.ops.len();
    let mut slow = Vec::new();
    let branch = if block.ops[n - 1].flags & op_flags::DELAY_SLOT != 0 {
        match classify(block.ops[n - 2].word) {
            Class::Branch(branch) => Some(branch),
            _ => None,
        }
    } else {
        None
    };
    match branch {
        None => a.mov64(11, cells[1]),
        Some(branch) => {
            use crate::decode::Branch;
            let pc = block.vaddr.wrapping_add(4 * (n as u32 - 2));
            let word = block.ops[n - 2].word;
            let unconditional =
                matches!(branch, Branch::J | Branch::Jal | Branch::Jr | Branch::Jalr);
            let not_taken = if unconditional {
                None
            } else {
                a.ldr_w(10, X_RUN, off::TAKEN as u32);
                Some(a.cbz_w(10))
            };
            a.mov64(11, cells[0]);
            a.ldr_x(9, X_CYCLES, 0);
            a.add_x(9, 9, X_ISSUE);
            a.cmp_x(9, X_LIMIT);
            slow.push(a.b_cond(Cond::Hs));
            a.ldr_x(10, X_RUN, off::BOUNDARY_UNTIL as u32);
            a.cmp_x(9, 10);
            slow.push(a.b_cond(Cond::Hs));
            a.ldr_w(10, X_RUN, off::SLOW_BOUNDARY as u32);
            slow.push(a.cbnz_w(10));
            match branch {
                Branch::Jr | Branch::Jalr => {
                    a.ldr_w(12, X_RUN, off::TARGET as u32);
                    a.mov32(13, 0x1f_ffff);
                    a.and_w(13, 12, 13);
                    a.cmp_w_imm(13, 0x100);
                    slow.push(a.b_cond(Cond::Lo));
                    a.ldr_w(13, 11, cell::VADDR as u32);
                    a.cmp_w(13, 12);
                    let primary_hit = a.b_cond(Cond::Eq);
                    // Inline per-block fast-link cache lookup for indirect targets.
                    a.and_w_imm_7fffffff(13, 12);
                    a.tst_w_imm(13, 11, 12); // KUSEG/KSEG0 2 MiB & 4-byte aligned
                    slow.push(a.b_cond(Cond::Ne));
                    a.lsr_w_imm(14, 13, 16);
                    slow.push(a.cbz_w(14)); // HLE kernel area
                    a.lsr_w_imm(14, 13, 2);
                    a.ldr_x(15, X_RUN, off::SLOTS as u32);
                    a.ldr_w_idx4(13, 15, 14);
                    slow.push(a.cbz_w(13));
                    a.sub_w_imm(13, 13, 1);
                    a.lsr_w_imm(10, 13, 13);
                    slow.push(a.cbnz_w(10));
                    a.lsl_w_imm(13, 13, 7);
                    a.ldr_x(11, X_RUN, off::FAST_LINKS as u32);
                    a.add_x(11, 11, 13);
                    a.ldr_w(13, 11, cell::VADDR as u32);
                    a.cmp_w(13, 12);
                    slow.push(a.b_cond(Cond::Ne));
                    a.ldr_x(13, 11, cell::ENTRY as u32);
                    slow.push(a.cbz_x(13));
                    a.bind(primary_hit);
                }
                _ => {
                    let target = if matches!(branch, Branch::J | Branch::Jal) {
                        (pc.wrapping_add(4) & 0xf000_0000) | ((word & 0x03ff_ffff) << 2)
                    } else {
                        pc.wrapping_add(4)
                            .wrapping_add((((word as i16) as i32) << 2) as u32)
                    };
                    let base = (target >> 20) & 0x0ffc;
                    if matches!(base, 0x000 | 0x800 | 0xa00) && target & 0x1f_ffff < 0x100 {
                        slow.push(a.b());
                    }
                }
            }
            a.str_x(9, X_RUN, off::LAST_BOUNDARY as u32);
            if let Some(fixup) = not_taken {
                let joined = a.b();
                a.bind(fixup);
                a.mov64(11, cells[1]);
                a.bind(joined);
            }
        }
    }
    a.cmp_x(X_RAN, X_BUDGET);
    slow.push(a.b_cond(Cond::Hs));
    a.ldr_x(12, 11, cell::ENTRY as u32);
    slow.push(a.cbz_x(12));
    a.ldr_x(14, X_RUN, off::LINK_GEN_PTR as u32);
    a.ldr_x(14, 14, 0);
    a.ldr_x(15, 11, cell::BLOCKS_GEN as u32);
    a.cmp_x(14, 15);
    slow.push(a.b_cond(Cond::Ne));
    // Always verify RAM SMC page counts (no I-cache checks in fast_mode).
    a.ldr_x(13, X_RUN, off::PAGES as u32);
    for (page, count) in [(cell::PAGE1, cell::COUNT1), (cell::PAGE2, cell::COUNT2)] {
        a.ldr_w(14, 11, page as u32);
        a.ldr_w_idx4(14, 13, 14);
        a.ldr_w(15, 11, count as u32);
        a.cmp_w(14, 15);
        slow.push(a.b_cond(Cond::Ne));
    }
    a.ldr_x(13, 11, cell::OPS as u32);
    a.str_x(13, X_RUN, off::OPS as u32);
    for (from, to) in [
        (cell::VADDR, off::VADDR),
        (cell::OP_COUNT, off::OP_COUNT),
        (cell::BLOCK, off::BLOCK),
    ] {
        a.ldr_w(13, 11, from as u32);
        a.str_w(13, X_RUN, to as u32);
    }
    a.str_x(X_RAN, X_RUN, off::RAN0 as u32);
    a.str_w(ZR, X_RUN, off::TAKEN as u32);
    a.br(12);
    for fixup in slow {
        a.bind(fixup);
    }
    a.str_x(11, X_RUN, off::LINK as u32);
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn full_code_buffer_does_not_retain_link_cells() {
        let (mut cpu, mut bus) = crate::testgen::machine(&[0x2508_0001, 0x0800_4000, 0], &[]);
        for _ in 0..32 {
            cpu.step(&mut bus).unwrap();
        }
        let index = cpu.block_find(&bus, crate::testgen::CODE_BASE).unwrap();
        let mut compiler = TierCompiler {
            // Too small for even a native prologue. Repeated attempts are
            // what a hot block rebuilt after an I-cache refill would do.
            code: CodeBuffer::new(16).expect("executable memory"),
            fast_mode: false,
            emitted: std::collections::HashMap::new(),
            cells: Vec::new(),
            stats: std::sync::Arc::default(),
        };
        for _ in 0..32 {
            assert_eq!(compiler.compile(cpu.block_get(index)), 0);
            assert!(compiler.cells.is_empty());
        }
        assert_eq!(compiler.stats.lock().unwrap().declined, 32);
    }
}
