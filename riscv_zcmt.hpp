/*******************************************************************************
 * RISC-V Zcmt Extension Model (Compressed Table Jumps)
 *
 * Decoder and executor for the ratified Zcmt extension (part of the Zc
 * code-size-reduction family), based on the RISC-V ISA manual "Zcmt"
 * chapter and cross-checked against the riscv-opcodes encoding database.
 *
 * Instructions covered (quadrant 2, funct3 = 101, bits 12..10 = 000):
 *   - CM.JT   index <  32: pc = JVT[index] & ~1
 *   - CM.JALT index >= 32: ra = pc + 2; pc = JVT[index] & ~1
 *
 * The jump vector table (JVT) is a 256-entry XLEN-wide table in
 * instruction memory; its base address is held in the jvt CSR (0x017,
 * see riscv_zicsr.hpp), always 64-byte aligned (the CSR holds base[31:6]).
 * Table index entries are 4 bytes on RV32: table_address = base + index*4.
 *
 * Fault handling per the specification ("Table Jump Fault handling"):
 * the table entry read is an implicit instruction fetch. If it faults,
 * xEPC is set to the PC of the table jump instruction, xCAUSE to the
 * fault type (instruction access fault), and xTVAL to the fetch address
 * that caused the fault (the table address).
 *
 * Zcmt depends on Zca and Zicsr, and conflicts with Zcd (not applicable
 * to this RV32 model without the D extension).
 ******************************************************************************/

#ifndef RISCV_ZCMT_HPP
#define RISCV_ZCMT_HPP

#include "riscv_common.hpp"

namespace riscv {
namespace zcmt {

// ============================================================================
// Instruction Types
// ============================================================================

enum class InstrType {
    CM_JT,      // Jump via table (no link)
    CM_JALT,    // Jump and link via table (ra = pc + 2)
    
    ILLEGAL
};

// ============================================================================
// Decoded Instruction
// ============================================================================

struct DecodedInstr {
    InstrType type;
    uint8_t rd;         // ra (x1) for CM.JALT, 0 for CM.JT
    uint8_t rs1;        // Not applicable (0)
    uint8_t rs2;        // Not applicable (0)
    int32_t imm;        // Jump table index (mirrors index)
    uint8_t funct3;     // Not applicable (0)
    uint8_t funct7;     // Not applicable (0)
    uint8_t index;      // Jump table index (0-255)
    uint16_t raw;
    
    std::string mnemonic() const;
};

// ============================================================================
// Execution Result
// ============================================================================

struct ExecResult {
    bool valid;
    uint32_t next_pc;       // Target read from the table (& ~1)
    bool branch_taken;      // true on success (table jumps always redirect)
    uint32_t trap_cause;    // Exception cause when !valid
    uint32_t trap_value;    // Value for mtval (faulting fetch address / instruction)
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
        d.index = 0;
        
        uint8_t op = instr & 0x3;
        uint8_t funct3 = (instr >> 13) & 0x7;
        
        // 101 | 000 | index[7:0] | 10
        if (op == 0b10 && funct3 == 0b101 && ((instr >> 10) & 0x7) == 0b000) {
            d.index = (instr >> 2) & 0xFF;
            d.imm = static_cast<int32_t>(d.index);
            d.type = (d.index < 32) ? InstrType::CM_JT : InstrType::CM_JALT;
            d.rd = (d.type == InstrType::CM_JALT) ? 1 : 0;
        }
        return d;
    }
    
    bool is_zcmt_instruction(uint16_t instr) const {
        return decode(instr).type != InstrType::ILLEGAL;
    }
};

// ============================================================================
// Executor
// ============================================================================

class Executor {
public:
    // jvt is the current architectural value of the jvt CSR (owned by the
    // integrating CPU's CSR file); only jump table mode (jvt.mode = 0)
    // is implemented, and the CSR file hardwires the mode field to 0.
    ExecResult execute(const DecodedInstr& instr, RegFile& regs, Bus& bus,
                       uint32_t jvt, uint32_t pc) const {
        ExecResult result = {};
        result.valid = true;
        result.next_pc = pc + 2;
        result.branch_taken = false;
        result.trap_cause = 0;
        result.trap_value = 0;
        
        if (instr.type == InstrType::ILLEGAL) {
            result.valid = false;
            result.trap_cause = exception::ILLEGAL_INSTRUCTION;
            result.trap_value = instr.raw;   // mtval = faulting instruction
            result.error = "Illegal Zcmt instruction";
            return result;
        }
        
        // The table entry read is an implicit instruction fetch (execute
        // permission required, read permission irrelevant): use the
        // instruction-fetch bus path.
        uint32_t base = jvt & ~0x3Fu;            // base[31:6], 64-byte aligned
        uint32_t table_addr = base + static_cast<uint32_t>(instr.index) * 4;
        
        uint32_t entry;
        try {
            entry = bus.fetch32(table_addr);
        } catch (const std::exception&) {
            // xEPC = pc of the table jump instruction (handled by the
            // caller), xTVAL = the fetch address that caused the fault.
            result.valid = false;
            result.trap_cause = exception::INSTR_ACCESS_FAULT;
            result.trap_value = table_addr;
            result.error = "Jump table fetch fault";
            return result;
        }
        
        if (instr.type == InstrType::CM_JALT) {
            regs.write(1, pc + 2);               // link
        }
        result.next_pc = entry & ~1u;            // Clear bit 0.
        result.branch_taken = true;              // Always redirects on success.
        return result;
    }
};

// ============================================================================
// Mnemonic Generation
// ============================================================================

inline std::string DecodedInstr::mnemonic() const {
    switch (type) {
        case InstrType::CM_JT:   return "cm.jt " + std::to_string(index);
        case InstrType::CM_JALT: return "cm.jalt " + std::to_string(index);
        case InstrType::ILLEGAL: return "ILLEGAL";
    }
    return "UNKNOWN";
}

// ============================================================================
// Instruction Encoding Helpers
// ============================================================================

namespace encode {
    // CM.JT / CM.JALT: 101 | 000 | index[7:0] | 10
    // (index < 32 -> cm.jt, index >= 32 -> cm.jalt)
    inline uint16_t cm_jt(uint8_t index) {
        return 0b10 |
               ((index & 0x1F) << 2) |
               (0b000 << 10) |
               (0b101 << 13);
    }
    
    inline uint16_t cm_jalt(uint8_t index) {
        return 0b10 |
               ((index & 0xFF) << 2) |
               (0b000 << 10) |
               (0b101 << 13);
    }
}

} // namespace zcmt
} // namespace riscv

#endif // RISCV_ZCMT_HPP
