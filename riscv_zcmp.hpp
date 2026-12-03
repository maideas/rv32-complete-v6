/*******************************************************************************
 * RISC-V Zcmp Extension Model (Compressed Prologues and Epilogues)
 *
 * Decoder and executor for the ratified Zcmp extension (part of the Zc
 * code-size-reduction family), based on the RISC-V ISA manual "Zcmp"
 * chapter and cross-checked against the riscv-opcodes encoding database.
 *
 * Instructions covered (all in quadrant 2, funct3 = 101):
 *   - CM.PUSH    (12..8 = 11000): store {ra, s0-sN} below sp, sp -= stack_adj
 *   - CM.POP     (12..8 = 11010): load {ra, s0-sN}, sp += stack_adj
 *   - CM.POPRETZ (12..8 = 11100): CM.POP + a0 = 0 + ret
 *   - CM.POPRET  (12..8 = 11110): CM.POP + ret
 *   - CM.MVSA01  (12..10 = 011, 6..5 = 01): r1s' = a0, r2s' = a1
 *   - CM.MVA01S  (12..10 = 011, 6..5 = 11): a0 = r1s', a1 = r2s'
 *
 * Register list (RV32I, UABI): rlist 4 = {ra}, 5 = {ra, s0},
 * 6 = {ra, s0-s1}, ..., 14 = {ra, s0-s9}, 15 = {ra, s0-s11}.
 * rlist values 0-3 are reserved (future EABI variants).
 *
 * stack_adj = stack_adj_base + spimm * 16, with stack_adj_base (RV32I):
 * rlist 4-7 -> 16, 8-11 -> 32, 12-14 -> 48, 15 -> 64.
 *
 * Trap handling per the specification ("push/pop Fault handling"):
 *   - A trap mid-sequence sets xEPC to the PC of the instruction and
 *     xTVAL to the faulting address; the whole instruction is re-executed
 *     after the handler returns.
 *   - The stack-pointer adjustment (and, for CM.POPRETZ, the a0 write and
 *     the return) commits only when the entire load/store sequence has
 *     completed without a precise fault. Loads that already executed may
 *     have updated their destination registers (they will be re-loaded).
 ******************************************************************************/

#ifndef RISCV_ZCMP_HPP
#define RISCV_ZCMP_HPP

#include "riscv_common.hpp"

namespace riscv {
namespace zcmp {

// ============================================================================
// Instruction Types
// ============================================================================

enum class InstrType {
    CM_PUSH,
    CM_POP,
    CM_POPRETZ,
    CM_POPRET,
    CM_MVSA01,
    CM_MVA01S,
    
    ILLEGAL
};

// ============================================================================
// Register-list / stack-adjustment helpers (RV32I UABI mapping)
// ============================================================================

// Minimum frame size covering the register list, in bytes.
inline uint32_t stack_adj_base(uint8_t rlist) {
    if (rlist <= 7)  return 16;   // rlist 4-7
    if (rlist <= 11) return 32;   // rlist 8-11
    if (rlist <= 14) return 48;   // rlist 12-14
    return 64;                    // rlist 15
}

// Is x register `xreg` part of the register list `rlist`?
// List membership: ra (x1) always; s0 (x8) iff rlist >= 5; s1 (x9) iff
// rlist >= 6; s2..s10 (x18..x26) iff rlist >= 7 + (xreg - 18);
// s11 (x27) iff rlist == 15.
inline bool reg_in_list(uint8_t rlist, uint8_t xreg) {
    if (xreg == 1)  return rlist >= 4;
    if (xreg == 8)  return rlist >= 5;
    if (xreg == 9)  return rlist >= 6;
    if (xreg >= 18 && xreg <= 26) return rlist >= 7 + (xreg - 18);
    if (xreg == 27) return rlist == 15;
    return false;
}

// Number of registers in the list (rlist 4-15 -> 1-11, 13).
inline int reg_list_count(uint8_t rlist) {
    return (rlist == 15) ? 13 : (rlist >= 4) ? (rlist - 3) : 0;
}

// Map an sreg specifier (cm.mvsa01/cm.mva01s) to an x register:
// 0 -> s0 (x8), 1 -> s1 (x9), 2-7 -> s2-s7 (x18-x23).
inline uint8_t sreg_to_xreg(uint8_t sreg) {
    sreg &= 0x7;
    return (sreg < 2) ? static_cast<uint8_t>(8 + sreg)
                      : static_cast<uint8_t>(16 + sreg);
}

// Register-list assembly string, e.g. "{ra, s0-s2}".
inline std::string reg_list_name(uint8_t rlist) {
    if (rlist < 4) return "{?}";
    if (rlist == 4)  return "{ra}";
    if (rlist == 5)  return "{ra, s0}";
    if (rlist == 15) return "{ra, s0-s11}";
    return "{ra, s0-s" + std::to_string(rlist - 5) + "}";
}

// ============================================================================
// Decoded Instruction
// ============================================================================

struct DecodedInstr {
    InstrType type;
    uint8_t rd;         // sp (x2) for push/pop, destination xreg for mvsa01/mva01s
    uint8_t rs1;        // sp (x2) for push/pop, source xreg 1 for mvsa01/mva01s
    uint8_t rs2;        // 0 for push/pop, source xreg 2 for mvsa01/mva01s
    int32_t imm;        // Signed stack adjustment (-stack_adj for push, +stack_adj for pop)
    uint8_t funct3;     // Not applicable (0)
    uint8_t funct7;     // Not applicable (0)
    uint8_t rlist;      // Register list (push/pop family), 4-15
    uint8_t spimm;      // Additional 16-byte frame increments (0-3)
    uint8_t r1s;        // sreg specifiers (mvsa01/mva01s), 0-7
    uint8_t r2s;
    uint16_t raw;
    
    // Total stack-frame adjustment in bytes (push/pop family).
    uint32_t stack_adj() const {
        return stack_adj_base(rlist) + static_cast<uint32_t>(spimm) * 16;
    }
    
    std::string mnemonic() const;
};

// ============================================================================
// Execution Result
// ============================================================================

struct ExecResult {
    bool valid;
    uint32_t next_pc;       // pc + 2, or the return target for popret(z)
    bool branch_taken;      // true for CM_POPRET / CM_POPRETZ
    uint32_t trap_cause;    // Exception cause when !valid
    uint32_t trap_value;    // Value for mtval (faulting address / instruction)
    std::string error;
};

// ============================================================================
// Decoder
// ============================================================================

class Decoder {
public:
    DecodedInstr decode(uint16_t instr) const {
        DecodedInstr d;
        d.raw = instr;
        d.type = InstrType::ILLEGAL;
        d.rd = 0;
        d.rs1 = 0;
        d.rs2 = 0;
        d.imm = 0;
        d.funct3 = 0;
        d.funct7 = 0;
        d.rlist = 0;
        d.spimm = 0;
        d.r1s = 0;
        d.r2s = 0;
        
        uint8_t op = instr & 0x3;
        uint8_t funct3 = (instr >> 13) & 0x7;
        if (op != 0b10 || funct3 != 0b101) return d;
        
        uint8_t slot = (instr >> 8) & 0x1F;     // bits 12..8
        switch (slot) {
            case 0b11000: d.type = InstrType::CM_PUSH;    break;
            case 0b11010: d.type = InstrType::CM_POP;     break;
            case 0b11100: d.type = InstrType::CM_POPRETZ; break;
            case 0b11110: d.type = InstrType::CM_POPRET;  break;
            default: break;
        }
        if (d.type != InstrType::ILLEGAL) {
            uint8_t rlist = (instr >> 4) & 0xF;
            uint8_t spimm = (instr >> 2) & 0x3;
            // rlist values 0-3 are reserved (future EABI variants).
            if (rlist < 4) {
                d.type = InstrType::ILLEGAL;
            } else {
                d.rlist = rlist;
                d.spimm = spimm;
                d.rd = 2;   // sp
                d.rs1 = 2;  // sp
                d.imm = (d.type == InstrType::CM_PUSH)
                        ? -static_cast<int32_t>(d.stack_adj())
                        :  static_cast<int32_t>(d.stack_adj());
            }
            return d;
        }
        
        // Move group: bits 12..10 = 011
        if (((instr >> 10) & 0x7) == 0b011) {
            uint8_t funct2 = (instr >> 5) & 0x3;    // bits 6..5
            uint8_t r1s = (instr >> 7) & 0x7;
            uint8_t r2s = (instr >> 2) & 0x7;
            if (funct2 == 0b01) {
                // CM.MVSA01 is only legal when r1s' != r2s'.
                if (r1s != r2s) {
                    d.type = InstrType::CM_MVSA01;
                    d.r1s = r1s;
                    d.r2s = r2s;
                    d.rd = sreg_to_xreg(r1s);
                    d.rs1 = 10; // a0
                    d.rs2 = 11; // a1
                }
            } else if (funct2 == 0b11) {
                d.type = InstrType::CM_MVA01S;
                d.r1s = r1s;
                d.r2s = r2s;
                d.rd = 10; // a0
                d.rs1 = sreg_to_xreg(r1s);
                d.rs2 = sreg_to_xreg(r2s);
            }
            // funct2 = 00/10: reserved
        }
        // bits 12..10 = 000 is the Zcmt table-jump slot, not Zcmp.
        return d;
    }
    
    bool is_zcmp_instruction(uint16_t instr) const {
        return decode(instr).type != InstrType::ILLEGAL;
    }
};

// ============================================================================
// Executor
// ============================================================================

class Executor {
public:
    // When false, misaligned data accesses raise address-misaligned exceptions.
    bool allow_misaligned = false;
    
    ExecResult execute(const DecodedInstr& instr, RegFile& regs, Bus& bus,
                       uint32_t pc) const {
        ExecResult result = {};
        result.valid = true;
        result.next_pc = pc + 2;
        result.branch_taken = false;
        result.trap_cause = 0;
        result.trap_value = 0;
        
        switch (instr.type) {
            case InstrType::CM_PUSH:
                exec_push(instr, regs, bus, result);
                break;
            case InstrType::CM_POP:
                exec_pop(instr, regs, bus, result);
                break;
            case InstrType::CM_POPRETZ:
            case InstrType::CM_POPRET:
                if (exec_pop(instr, regs, bus, result)) {
                    // Atomic tail section (exec_pop has already committed
                    // the sp adjustment): a0 clear (popretz) and return
                    // to the ra value just loaded from the stack.
                    if (instr.type == InstrType::CM_POPRETZ) {
                        regs.write(10, 0);
                    }
                    result.next_pc = regs.read(1) & ~1u;
                    result.branch_taken = true;
                }
                break;
            case InstrType::CM_MVSA01: {
                // Atomic: read both sources before writing either target.
                uint32_t a0 = regs.read(10);
                uint32_t a1 = regs.read(11);
                regs.write(sreg_to_xreg(instr.r1s), a0);
                regs.write(sreg_to_xreg(instr.r2s), a1);
                break;
            }
            case InstrType::CM_MVA01S: {
                // Atomic: read both sources before writing either target
                // (r1s' == r2s' is legal here).
                uint32_t v1 = regs.read(sreg_to_xreg(instr.r1s));
                uint32_t v2 = regs.read(sreg_to_xreg(instr.r2s));
                regs.write(10, v1);
                regs.write(11, v2);
                break;
            }
            case InstrType::ILLEGAL:
                result.valid = false;
                result.trap_cause = exception::ILLEGAL_INSTRUCTION;
                result.trap_value = instr.raw;   // mtval = faulting instruction
                result.error = "Illegal Zcmp instruction";
                break;
        }
        
        return result;
    }

private:
    // Register iteration order shared by push and pop (spec pseudocode):
    // s11..s2 (x27..x18), s1 (x9), s0 (x8), ra (x1).
    template <typename F>
    static void for_each_list_reg(uint8_t rlist, F&& fn) {
        for (uint8_t r = 27; r >= 18; r--) {
            if (reg_in_list(rlist, r)) fn(r);
        }
        if (reg_in_list(rlist, 9)) fn(9);
        if (reg_in_list(rlist, 8)) fn(8);
        if (reg_in_list(rlist, 1)) fn(1);
    }
    
    // CM.PUSH: store the register list below sp, then (only on success)
    // commit the stack-pointer adjustment. On a store fault the sp write
    // has not happened; xEPC/xTVAL are set by the caller from the result.
    bool exec_push(const DecodedInstr& instr, RegFile& regs, Bus& bus,
                   ExecResult& result) const {
        uint32_t sp = regs.read(2);
        uint32_t addr = sp - 4;
        bool ok = true;
        for_each_list_reg(instr.rlist, [&](uint8_t r) {
            if (!ok) return;
            ok = do_store32(bus, addr, regs.read(r), result);
            addr -= 4;
        });
        if (!ok) return false;
        regs.write(2, sp - instr.stack_adj());
        return true;
    }
    
    // CM.POP: load the register list from the stack frame. A fault may
    // leave earlier loads committed (the sequence is re-executed after
    // the trap handler); the sp adjustment happens only on success.
    // Returns true when the whole sequence completed.
    bool exec_pop(const DecodedInstr& instr, RegFile& regs, Bus& bus,
                  ExecResult& result) const {
        uint32_t sp = regs.read(2);
        uint32_t addr = sp + instr.stack_adj() - 4;
        bool ok = true;
        for_each_list_reg(instr.rlist, [&](uint8_t r) {
            if (!ok) return;
            uint32_t val;
            ok = do_load32(bus, addr, val, result);
            if (ok) regs.write(r, val);
            addr -= 4;
        });
        if (!ok) return false;
        regs.write(2, sp + instr.stack_adj());
        return true;
    }
    
    // Word load/store via the shared mem_access helpers.
    bool do_load32(Bus& bus, uint32_t addr, uint32_t& val, ExecResult& result) const {
        uint32_t cause, tval;
        if (mem_access::load(bus, addr, 4, allow_misaligned, val, cause, tval)) {
            return true;
        }
        result.valid = false;
        result.trap_cause = cause;
        result.trap_value = tval;
        result.error = (cause == exception::LOAD_ADDR_MISALIGNED)
                       ? "Load address misaligned" : "Load access fault";
        return false;
    }
    
    bool do_store32(Bus& bus, uint32_t addr, uint32_t data, ExecResult& result) const {
        uint32_t cause, tval;
        if (mem_access::store(bus, addr, 4, data, allow_misaligned, cause, tval)) {
            return true;
        }
        result.valid = false;
        result.trap_cause = cause;
        result.trap_value = tval;
        result.error = (cause == exception::STORE_ADDR_MISALIGNED)
                       ? "Store address misaligned" : "Store access fault";
        return false;
    }
};

// ============================================================================
// Mnemonic Generation
// ============================================================================

inline std::string DecodedInstr::mnemonic() const {
    switch (type) {
        case InstrType::CM_PUSH:
            return "cm.push " + reg_list_name(rlist) + ", -" +
                   std::to_string(stack_adj());
        case InstrType::CM_POP:
            return "cm.pop " + reg_list_name(rlist) + ", " +
                   std::to_string(stack_adj());
        case InstrType::CM_POPRETZ:
            return "cm.popretz " + reg_list_name(rlist) + ", " +
                   std::to_string(stack_adj());
        case InstrType::CM_POPRET:
            return "cm.popret " + reg_list_name(rlist) + ", " +
                   std::to_string(stack_adj());
        case InstrType::CM_MVSA01:
            return std::string("cm.mvsa01 ") +
                   reg_abi_name(sreg_to_xreg(r1s)) + ", " +
                   reg_abi_name(sreg_to_xreg(r2s));
        case InstrType::CM_MVA01S:
            return std::string("cm.mva01s ") +
                   reg_abi_name(sreg_to_xreg(r1s)) + ", " +
                   reg_abi_name(sreg_to_xreg(r2s));
        case InstrType::ILLEGAL:
            return "ILLEGAL";
    }
    return "UNKNOWN";
}

// ============================================================================
// Instruction Encoding Helpers
// ============================================================================

namespace encode {
    // Push/pop family: 101 | 12..8 = slot | rlist | spimm | 10
    inline uint16_t cm_pushpop(uint32_t slot, uint8_t rlist, uint8_t spimm) {
        return 0b10 |
               ((spimm & 0x3) << 2) |
               ((rlist & 0xF) << 4) |
               ((slot & 0x1F) << 8) |
               (0b101 << 13);
    }
    
    inline uint16_t cm_push(uint8_t rlist, uint8_t spimm)    { return cm_pushpop(0b11000, rlist, spimm); }
    inline uint16_t cm_pop(uint8_t rlist, uint8_t spimm)     { return cm_pushpop(0b11010, rlist, spimm); }
    inline uint16_t cm_popretz(uint8_t rlist, uint8_t spimm) { return cm_pushpop(0b11100, rlist, spimm); }
    inline uint16_t cm_popret(uint8_t rlist, uint8_t spimm)  { return cm_pushpop(0b11110, rlist, spimm); }
    
    // CM.MVSA01: 101 | 011 | r1s' | 01 | r2s' | 10
    inline uint16_t cm_mvsa01(uint8_t r1s, uint8_t r2s) {
        return 0b10 |
               ((r2s & 0x7) << 2) |
               (0b01 << 5) |
               ((r1s & 0x7) << 7) |
               (0b011 << 10) |
               (0b101 << 13);
    }
    
    // CM.MVA01S: 101 | 011 | r1s' | 11 | r2s' | 10
    inline uint16_t cm_mva01s(uint8_t r1s, uint8_t r2s) {
        return 0b10 |
               ((r2s & 0x7) << 2) |
               (0b11 << 5) |
               ((r1s & 0x7) << 7) |
               (0b011 << 10) |
               (0b101 << 13);
    }
}

} // namespace zcmp
} // namespace riscv

#endif // RISCV_ZCMP_HPP
