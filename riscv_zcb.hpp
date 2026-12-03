/*******************************************************************************
 * RISC-V Zcb Extension Model (Additional Compressed Instructions)
 *
 * Decoder and executor for the ratified Zcb extension (part of the Zc
 * code-size-reduction family), based on the RISC-V ISA manual "Zcb"
 * chapter and cross-checked against the riscv-opcodes encoding database.
 *
 * Instructions covered (RV32):
 *   - C.LBU / C.LHU / C.LH   (quadrant 0, funct3 = 100)
 *   - C.SB  / C.SH           (quadrant 0, funct3 = 100)
 *   - C.ZEXT.B / C.SEXT.B / C.ZEXT.H / C.SEXT.H / C.NOT
 *                            (quadrant 1, funct3 = 100, 12..10 = 111, 6..5 = 11)
 *   - C.MUL                  (quadrant 1, funct3 = 100, 12..10 = 111, 6..5 = 10)
 *
 * Prerequisites per the specification:
 *   - Zcb depends on Zca (the base compressed set).
 *   - C.MUL is only implemented when M (or Zmmul) is implemented.
 *   - C.SEXT.B / C.ZEXT.H / C.SEXT.H are only implemented when Zbb is
 *     implemented. (C.ZEXT.W is RV64-only and therefore reserved here.)
 *
 * The prerequisite gating is modeled by the decoder flags m_ext_enabled /
 * zbb_ext_enabled (mirroring rv32i::Decoder::s_mode_enabled): a standalone
 * decoder classifies the full Zcb encoding space; the integrating CPU
 * syncs the flags from its configuration so that an encoding whose
 * prerequisite is missing decodes as ILLEGAL.
 ******************************************************************************/

#ifndef RISCV_ZCB_HPP
#define RISCV_ZCB_HPP

#include "riscv_common.hpp"

namespace riscv {
namespace zcb {

// ============================================================================
// Instruction Types
// ============================================================================

enum class InstrType {
    // Quadrant 0, funct3 = 100
    C_LBU,      // Load unsigned byte       (12..10 = 000)
    C_LHU,      // Load unsigned halfword   (12..10 = 001, bit6 = 0)
    C_LH,       // Load signed halfword     (12..10 = 001, bit6 = 1)
    C_SB,       // Store byte               (12..10 = 010)
    C_SH,       // Store halfword           (12..10 = 011, bit6 = 0)
    
    // Quadrant 1, funct3 = 100, 12..10 = 111
    C_ZEXT_B,   // Zero-extend byte         (6..5 = 11, 4..2 = 000)
    C_SEXT_B,   // Sign-extend byte         (6..5 = 11, 4..2 = 001) [Zbb]
    C_ZEXT_H,   // Zero-extend halfword     (6..5 = 11, 4..2 = 010) [Zbb]
    C_SEXT_H,   // Sign-extend halfword     (6..5 = 11, 4..2 = 011) [Zbb]
    C_NOT,      // Bitwise NOT              (6..5 = 11, 4..2 = 101)
    C_MUL,      // Multiply low             (6..5 = 10)             [M/Zmmul]
    
    ILLEGAL
};

// ============================================================================
// Decoded Instruction
// ============================================================================

struct DecodedInstr {
    InstrType type;
    uint8_t rd;         // Destination register (loads, unary ops, mul)
    uint8_t rs1;        // Base register (mem) / source (unary: rs1 == rd)
    uint8_t rs2;        // Source register (stores, mul)
    int32_t imm;        // Immediate offset (mirrors uimm for memory ops, 0 otherwise)
    uint8_t funct3;     // Not applicable (0)
    uint8_t funct7;     // Not applicable (0)
    uint32_t uimm;      // Unsigned immediate offset (memory ops)
    uint16_t raw;
    
    std::string mnemonic() const;
};

// ============================================================================
// Execution Result
// ============================================================================

struct ExecResult {
    bool valid;
    uint32_t trap_cause;    // Exception cause when !valid
    uint32_t trap_value;    // Value for mtval (faulting address / instruction)
    std::string error;
};

// ============================================================================
// Decoder
// ============================================================================

class Decoder {
public:
    // Prerequisite gating (see the file header): when a prerequisite
    // extension is missing, the dependent encodings are reserved and must
    // decode as ILLEGAL. The CPU syncs these flags from its configuration.
    bool m_ext_enabled = true;    // C.MUL
    bool zbb_ext_enabled = true;  // C.SEXT.B / C.ZEXT.H / C.SEXT.H
    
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
        d.uimm = 0;
        
        uint8_t op = instr & 0x3;
        uint8_t funct3 = (instr >> 13) & 0x7;
        
        if (op == 0b00 && funct3 == 0b100) {
            decode_mem(instr, d);
        } else if (op == 0b01 && funct3 == 0b100 &&
                   ((instr >> 10) & 0x7) == 0b111) {
            decode_alu(instr, d);
        }
        if (d.type == InstrType::ILLEGAL) {
            d.rd = 0;
            d.rs1 = 0;
            d.rs2 = 0;
            d.uimm = 0;
        }
        d.imm = static_cast<int32_t>(d.uimm);
        return d;
    }
    
    bool is_zcb_instruction(uint16_t instr) const {
        return decode(instr).type != InstrType::ILLEGAL;
    }

private:
    // Quadrant 0, funct3 = 100: byte/halfword loads and stores.
    // uimm[1] = encoding[5]; for C.LBU/C.SB, uimm[0] = encoding[6].
    void decode_mem(uint16_t instr, DecodedInstr& d) const {
        uint8_t sub = (instr >> 10) & 0x7;      // bits 12..10
        bool bit6 = (instr >> 6) & 0x1;
        uint32_t uimm1 = ((instr >> 5) & 0x1) << 1;
        
        switch (sub) {
            case 0b000:  // C.LBU
                d.type = InstrType::C_LBU;
                d.rd = creg_to_reg((instr >> 2) & 0x7);
                d.rs1 = creg_to_reg((instr >> 7) & 0x7);
                d.uimm = uimm1 | (bit6 ? 1u : 0u);
                break;
            case 0b001:  // C.LHU (bit6 = 0) / C.LH (bit6 = 1)
                d.type = bit6 ? InstrType::C_LH : InstrType::C_LHU;
                d.rd = creg_to_reg((instr >> 2) & 0x7);
                d.rs1 = creg_to_reg((instr >> 7) & 0x7);
                d.uimm = uimm1;
                break;
            case 0b010:  // C.SB
                d.type = InstrType::C_SB;
                d.rs2 = creg_to_reg((instr >> 2) & 0x7);
                d.rs1 = creg_to_reg((instr >> 7) & 0x7);
                d.uimm = uimm1 | (bit6 ? 1u : 0u);
                break;
            case 0b011:  // C.SH (bit6 = 0; bit6 = 1 is reserved)
                if (!bit6) {
                    d.type = InstrType::C_SH;
                    d.rs2 = creg_to_reg((instr >> 2) & 0x7);
                    d.rs1 = creg_to_reg((instr >> 7) & 0x7);
                    d.uimm = uimm1;
                }
                break;
            default:     // 12..10 = 100..111: reserved
                break;
        }
    }
    
    // Quadrant 1, funct3 = 100, 12..10 = 111: the Zcb ALU group.
    // (6..5 = 00/01 are the RV64-only C.SUBW/C.ADDW slots: reserved on
    // RV32. 6..5 = 10 is C.MUL, 6..5 = 11 the unary group.)
    void decode_alu(uint16_t instr, DecodedInstr& d) const {
        uint8_t funct2 = (instr >> 5) & 0x3;    // bits 6..5
        uint8_t rsd = creg_to_reg((instr >> 7) & 0x7);
        
        if (funct2 == 0b10) {                   // C.MUL [requires M/Zmmul]
            if (m_ext_enabled) {
                d.type = InstrType::C_MUL;
                d.rd = rsd;
                d.rs1 = rsd;
                d.rs2 = creg_to_reg((instr >> 2) & 0x7);
            }
            return;
        }
        if (funct2 != 0b11) return;             // RV64 slots: reserved
        
        d.rd = rsd;
        d.rs1 = rsd;
        switch ((instr >> 2) & 0x7) {           // bits 4..2
            case 0b000: d.type = InstrType::C_ZEXT_B; break;
            case 0b001:
                if (zbb_ext_enabled) d.type = InstrType::C_SEXT_B;
                break;
            case 0b010:
                if (zbb_ext_enabled) d.type = InstrType::C_ZEXT_H;
                break;
            case 0b011:
                if (zbb_ext_enabled) d.type = InstrType::C_SEXT_H;
                break;
            case 0b101: d.type = InstrType::C_NOT;    break;
            default:    // 100 = C.ZEXT.W (RV64-only), 110/111 reserved
                break;
        }
    }
};

// ============================================================================
// Executor
// ============================================================================

class Executor {
public:
    // When false, misaligned data accesses raise address-misaligned exceptions.
    bool allow_misaligned = false;
    
    ExecResult execute(const DecodedInstr& instr, RegFile& regs, Bus& bus) const {
        ExecResult result = {};
        result.valid = true;
        result.trap_cause = 0;
        result.trap_value = 0;
        
        switch (instr.type) {
            case InstrType::C_LBU: {
                uint32_t val;
                if (do_load(bus, regs.read(instr.rs1) + instr.uimm, 1, val, result)) {
                    regs.write(instr.rd, val);
                }
                break;
            }
            case InstrType::C_LHU: {
                uint32_t val;
                if (do_load(bus, regs.read(instr.rs1) + instr.uimm, 2, val, result)) {
                    regs.write(instr.rd, val);
                }
                break;
            }
            case InstrType::C_LH: {
                uint32_t val;
                if (do_load(bus, regs.read(instr.rs1) + instr.uimm, 2, val, result)) {
                    regs.write(instr.rd, static_cast<uint32_t>(
                        sign_extend(val, 15)));
                }
                break;
            }
            case InstrType::C_SB:
                do_store(bus, regs.read(instr.rs1) + instr.uimm, 1,
                         regs.read(instr.rs2), result);
                break;
            case InstrType::C_SH:
                do_store(bus, regs.read(instr.rs1) + instr.uimm, 2,
                         regs.read(instr.rs2), result);
                break;
            case InstrType::C_ZEXT_B:
                regs.write(instr.rd, regs.read(instr.rs1) & 0xFFu);
                break;
            case InstrType::C_SEXT_B:
                regs.write(instr.rd, static_cast<uint32_t>(
                    sign_extend(regs.read(instr.rs1) & 0xFFu, 7)));
                break;
            case InstrType::C_ZEXT_H:
                regs.write(instr.rd, regs.read(instr.rs1) & 0xFFFFu);
                break;
            case InstrType::C_SEXT_H:
                regs.write(instr.rd, static_cast<uint32_t>(
                    sign_extend(regs.read(instr.rs1) & 0xFFFFu, 15)));
                break;
            case InstrType::C_NOT:
                regs.write(instr.rd, ~regs.read(instr.rs1));
                break;
            case InstrType::C_MUL:
                // Low 32 bits of the product (identical for signed and
                // unsigned interpretation of the operands).
                regs.write(instr.rd, regs.read(instr.rs1) * regs.read(instr.rs2));
                break;
            case InstrType::ILLEGAL:
                result.valid = false;
                result.trap_cause = exception::ILLEGAL_INSTRUCTION;
                result.trap_value = instr.raw;   // mtval = faulting instruction
                result.error = "Illegal Zcb instruction";
                break;
        }
        
        return result;
    }

private:
    // Sub-word load/store via the shared mem_access helpers (natural
    // alignment checking, bus errors mapped to access faults).
    bool do_load(Bus& bus, uint32_t addr, uint32_t size, uint32_t& val,
                 ExecResult& result) const {
        uint32_t cause, tval;
        if (mem_access::load(bus, addr, size, allow_misaligned, val, cause, tval)) {
            return true;
        }
        result.valid = false;
        result.trap_cause = cause;
        result.trap_value = tval;
        result.error = (cause == exception::LOAD_ADDR_MISALIGNED)
                       ? "Load address misaligned" : "Load access fault";
        return false;
    }
    
    bool do_store(Bus& bus, uint32_t addr, uint32_t size, uint32_t data,
                  ExecResult& result) const {
        uint32_t cause, tval;
        if (mem_access::store(bus, addr, size, data, allow_misaligned, cause, tval)) {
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
    auto rd_s  = reg_abi_name(rd);
    auto rs1_s = reg_abi_name(rs1);
    auto rs2_s = reg_abi_name(rs2);
    
    switch (type) {
        case InstrType::C_LBU:    return std::string("c.lbu ") + rd_s + ", " + std::to_string(uimm) + "(" + rs1_s + ")";
        case InstrType::C_LHU:    return std::string("c.lhu ") + rd_s + ", " + std::to_string(uimm) + "(" + rs1_s + ")";
        case InstrType::C_LH:     return std::string("c.lh ") + rd_s + ", " + std::to_string(uimm) + "(" + rs1_s + ")";
        case InstrType::C_SB:     return std::string("c.sb ") + rs2_s + ", " + std::to_string(uimm) + "(" + rs1_s + ")";
        case InstrType::C_SH:     return std::string("c.sh ") + rs2_s + ", " + std::to_string(uimm) + "(" + rs1_s + ")";
        case InstrType::C_ZEXT_B: return std::string("c.zext.b ") + rd_s;
        case InstrType::C_SEXT_B: return std::string("c.sext.b ") + rd_s;
        case InstrType::C_ZEXT_H: return std::string("c.zext.h ") + rd_s;
        case InstrType::C_SEXT_H: return std::string("c.sext.h ") + rd_s;
        case InstrType::C_NOT:    return std::string("c.not ") + rd_s;
        case InstrType::C_MUL:    return std::string("c.mul ") + rd_s + ", " + rs2_s;
        case InstrType::ILLEGAL:  return "ILLEGAL";
    }
    return "UNKNOWN";
}

// ============================================================================
// Instruction Encoding Helpers
// ============================================================================

namespace encode {
    // C.LBU: 100 | 000 | rs1' | uimm[0] | uimm[1] | rd' | 00
    inline uint16_t c_lbu(uint8_t rd, uint8_t rs1, uint32_t uimm) {
        return 0b00 |
               (((rd - 8) & 0x7) << 2) |
               (((uimm >> 0) & 0x1) << 6) |
               (((uimm >> 1) & 0x1) << 5) |
               (((rs1 - 8) & 0x7) << 7) |
               (0b000 << 10) |
               (0b100 << 13);
    }
    
    // C.LHU: 100 | 001 | rs1' | uimm[1] | 0 | rd' | 00   (uimm in {0, 2})
    inline uint16_t c_lhu(uint8_t rd, uint8_t rs1, uint32_t uimm) {
        return 0b00 |
               (((rd - 8) & 0x7) << 2) |
               (((uimm >> 1) & 0x1) << 5) |
               (((rs1 - 8) & 0x7) << 7) |
               (0b001 << 10) |
               (0b100 << 13);
    }
    
    // C.LH: 100 | 001 | rs1' | uimm[1] | 1 | rd' | 00   (uimm in {0, 2})
    inline uint16_t c_lh(uint8_t rd, uint8_t rs1, uint32_t uimm) {
        return c_lhu(rd, rs1, uimm) | (1u << 6);
    }
    
    // C.SB: 100 | 010 | rs1' | uimm[0] | uimm[1] | rs2' | 00
    inline uint16_t c_sb(uint8_t rs2, uint8_t rs1, uint32_t uimm) {
        return 0b00 |
               (((rs2 - 8) & 0x7) << 2) |
               (((uimm >> 0) & 0x1) << 6) |
               (((uimm >> 1) & 0x1) << 5) |
               (((rs1 - 8) & 0x7) << 7) |
               (0b010 << 10) |
               (0b100 << 13);
    }
    
    // C.SH: 100 | 011 | rs1' | uimm[1] | 0 | rs2' | 00   (uimm in {0, 2})
    inline uint16_t c_sh(uint8_t rs2, uint8_t rs1, uint32_t uimm) {
        return 0b00 |
               (((rs2 - 8) & 0x7) << 2) |
               (((uimm >> 1) & 0x1) << 5) |
               (((rs1 - 8) & 0x7) << 7) |
               (0b011 << 10) |
               (0b100 << 13);
    }
    
    // Unary group: 100 | 111 | rsd' | 11 | op | 01
    inline uint16_t c_unary(uint8_t rsd, uint32_t op) {
        return 0b01 |
               ((op & 0x7) << 2) |
               (0b11 << 5) |
               (((rsd - 8) & 0x7) << 7) |
               (0b111 << 10) |
               (0b100 << 13);
    }
    
    inline uint16_t c_zext_b(uint8_t rsd) { return c_unary(rsd, 0b000); }
    inline uint16_t c_sext_b(uint8_t rsd) { return c_unary(rsd, 0b001); }
    inline uint16_t c_zext_h(uint8_t rsd) { return c_unary(rsd, 0b010); }
    inline uint16_t c_sext_h(uint8_t rsd) { return c_unary(rsd, 0b011); }
    inline uint16_t c_not(uint8_t rsd)    { return c_unary(rsd, 0b101); }
    
    // C.MUL: 100 | 111 | rsd' | 10 | rs2' | 01
    inline uint16_t c_mul(uint8_t rsd, uint8_t rs2) {
        return 0b01 |
               (((rs2 - 8) & 0x7) << 2) |
               (0b10 << 5) |
               (((rsd - 8) & 0x7) << 7) |
               (0b111 << 10) |
               (0b100 << 13);
    }
}

} // namespace zcb
} // namespace riscv

#endif // RISCV_ZCB_HPP
