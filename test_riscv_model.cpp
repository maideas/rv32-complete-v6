/*******************************************************************************
 * Test suite for the RV32IMAFC_Zicsr_Zifencei_Zba_Zbb_Zbs_Zicond_Zcb_Zcmp_Zcmt
 * reference model.
 *
 * Covers:
 *   - Regressions for every bug fixed in the review
 *     (decode strictness, C.JALR ordering, Zicond encoding, CSR behavior,
 *      F-extension corner cases, counters, traps, ...)
 *   - Zc code-size family: Zcb (incl. M/Zbb prerequisite gating), Zcmp
 *     (golden spec encodings, push/pop expansion, trap mid-sequence
 *     semantics, sp commit rules), Zcmt (table jump, jvt CSR WARL mode,
 *     table fetch fault contract)
 *   - Full-CPU integration of all extensions (dispatch, traps, interrupts,
 *     MRET/SRET, misalignment policy, access faults)
 *   - Supervisor/User mode support (trap delegation, S-mode interrupts,
 *     interrupt prioritization/gating, sstatus subset, SATP TVM,
 *     MRET/SRET legality)
 *   - Opcode-generator round trips for every extension
 *   - Opcode-injection stepping (step(bus, opcode): no fetch, data access
 *     via bus, traps/interrupts, equivalence with fetched execution)
 *   - Opgen coverage: every extension's generator must produce every
 *     instruction type with all operand fields spanning their full valid
 *     ranges (type histograms, immediate extremes, CSR address pools)
 *   - Illegal-opcode stimulus: spec-table-derived invalid encodings must
 *     all trap with cause 2, precise mtval, and no architectural side
 *     effects; full 16-bit parcel sweep with HINT whitelist; disabled-
 *     extension config matrix
 *   - Opgen enable masks: per-instruction-group generation, seed-stable
 *     defaults, empty-mask legalization, auxiliary-selector fallback,
 *     group-constant membership (also for the illegal-opgen classes)
 *
 * Build:
 *   g++ -std=c++17 -Wall -Wextra -Wpedantic -fsanitize=undefined \
 *       -I. test_riscv_model.cpp -o test_riscv_model && ./test_riscv_model
 ******************************************************************************/

#include "riscv_cpu.hpp"
#include "riscv_rv32i_opgen.hpp"
#include "riscv_rv32m_opgen.hpp"
#include "riscv_rv32a_opgen.hpp"
#include "riscv_rv32c_opgen.hpp"
#include "riscv_rv32f_opgen.hpp"
#include "riscv_rv32fc_opgen.hpp"
#include "riscv_zicsr_opgen.hpp"
#include "riscv_zifencei_opgen.hpp"
#include "riscv_zba_opgen.hpp"
#include "riscv_zbb_opgen.hpp"
#include "riscv_zbs_opgen.hpp"
#include "riscv_zicond_opgen.hpp"
#include "riscv_zcb_opgen.hpp"
#include "riscv_zcmp_opgen.hpp"
#include "riscv_zcmt_opgen.hpp"
#include "riscv_illegal_opgen.hpp"
#include "riscv_opcode_classify.hpp"

#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

// ============================================================================
// Minimal test harness
// ============================================================================

static int g_tests = 0;
static int g_failures = 0;
static const char* g_current = "";

#define TEST(name) \
    g_current = name; g_tests++; \
    printf("  [%3d] %-64s", g_tests, name);

#define PASS() printf("PASS\n")

#define CHECK(cond) do { \
    if (!(cond)) { \
        printf("FAIL\n        %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
        g_failures++; \
        return; \
    } \
} while (0)

#define CHECK_EQ(a, b) do { \
    auto va = (a); auto vb = (b); \
    if (!(va == vb)) { \
        printf("FAIL\n        %s:%d: %s == %s  (0x%llx vs 0x%llx)\n", \
               __FILE__, __LINE__, #a, #b, \
               (unsigned long long)va, (unsigned long long)vb); \
        g_failures++; \
        return; \
    } \
} while (0)

using namespace riscv;

// Convenience: fresh system with all extensions on
static System make_sys(size_t mem = 64 * 1024, CPUConfig cfg = CPUConfig()) {
    return System(mem, cfg);
}

static uint32_t f2b(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
static float b2f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

// ============================================================================
// A. Common layer
// ============================================================================

static void test_common() {
    printf("A. Common layer\n");
    
    {
        TEST("SimpleMemory out-of-bounds read throws BusFault with address");
        SimpleMemory mem(1024);
        bool caught = false;
        uint32_t fault_addr = 0;
        try { mem.read32(2000); }
        catch (const BusFault& bf) { caught = true; fault_addr = bf.addr; }
        CHECK(caught);
        CHECK_EQ(fault_addr, 2000u);
        PASS();
    }
    {
        TEST("SimpleMemory move leaves a safe, empty shell");
        SimpleMemory a(1024);
        a.write32(0, 0xDEADBEEF);
        SimpleMemory b(std::move(a));
        CHECK_EQ(b.read32(0), 0xDEADBEEFu);
        bool caught = false;
        try { a.read32(0); } catch (const BusFault&) { caught = true; }
        CHECK(caught);   // moved-from object faults instead of crashing
        PASS();
    }
    {
        TEST("bits() handles the full-width case");
        CHECK_EQ(bits(0xDEADBEEF, 31, 0), 0xDEADBEEFu);
        CHECK_EQ(bits(0xDEADBEEF, 31, 28), 0xDu);
        PASS();
    }
    {
        TEST("check_addr: no uint32 wrap for addresses near 2^32 (security)");
        SimpleMemory mem(4096);
        bool caught = false;
        try { mem.read32(0xFFFFFFFC); } catch (const BusFault&) { caught = true; }
        CHECK(caught);   // previously: wrapped bounds check -> heap OOB read
        caught = false;
        try { mem.write32(0xFFFFFFFE, 1); } catch (const BusFault&) { caught = true; }
        CHECK(caught);
        caught = false;
        try { mem.read16(0xFFFFFFFF); } catch (const BusFault&) { caught = true; }
        CHECK(caught);
        // A guest lw at 0xFFFFFFFC must be a clean access fault, not a crash
        auto sys = System(4096);
        sys.cpu.regs.write(2, 0xFFFFFFFC);
        sys.memory.write32(0, 0x00012283);               // lw x5, 0(x2)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ACCESS_FAULT);
        PASS();
    }
    {
        TEST("SimpleMemory::load() rejects lengths beyond the memory size");
        SimpleMemory mem(64);
        static uint8_t src[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        bool caught = false;
        try { mem.load(60, src, 8); } catch (const BusFault&) { caught = true; }
        CHECK(caught);
        mem.load(56, src, 8);        // exactly at the end: OK
        CHECK_EQ(mem.read8(63), 8u);
        PASS();
    }
    {
        TEST("RegFile masks out-of-range indices (no OOB write)");
        RegFile r;
        r.write(40, 0xABCD);         // 40 & 0x1F = 8
        CHECK_EQ(r.read(8), 0xABCDu);
        CHECK_EQ(r.read(40), 0xABCDu);
        r.write(32, 0x999);          // 32 & 0x1F = 0 -> x0 stays 0
        CHECK_EQ(r.read(0), 0u);
        PASS();
    }
}

// ============================================================================
// B. RV32I decode strictness (regressions)
// ============================================================================

static void test_rv32i_decode() {
    printf("B. RV32I decode strictness\n");
    rv32i::Decoder dec;
    
    {
        TEST("MRET and WFI decode; SYSTEM garbage is illegal");
        CHECK(dec.decode(0x30200073).type == rv32i::InstrType::MRET);
        CHECK(dec.decode(0x10500073).type == rv32i::InstrType::WFI);
        CHECK(dec.decode(0x00000073).type == rv32i::InstrType::ECALL);
        CHECK(dec.decode(0x00100073).type == rv32i::InstrType::EBREAK);
        // Previously: everything != ECALL decoded as EBREAK
        CHECK(dec.decode(0x00200073).type == rv32i::InstrType::ILLEGAL);
        CHECK(dec.decode(0x10200073).type == rv32i::InstrType::ILLEGAL);  // SRET
        CHECK(dec.decode(0x7FF00073).type == rv32i::InstrType::ILLEGAL);
        PASS();
    }
    {
        TEST("OP opcode: non-canonical funct7 no longer decodes as ADD");
        // add x1, x2, x3 with funct7 = 0000010 (reserved)
        uint32_t bad_add = (0x02u << 25) | (3 << 20) | (2 << 15) | (0 << 12) | (1 << 7) | 0x33;
        CHECK(dec.decode(bad_add).type == rv32i::InstrType::ILLEGAL);
        // SUB pattern with funct3 = 001 (no such instruction)
        uint32_t bad_sub = (0x20u << 25) | (3 << 20) | (2 << 15) | (1 << 12) | (1 << 7) | 0x33;
        CHECK(dec.decode(bad_sub).type == rv32i::InstrType::ILLEGAL);
        // Canonical ADD/SUB still fine
        uint32_t add = (3 << 20) | (2 << 15) | (1 << 7) | 0x33;
        CHECK(dec.decode(add).type == rv32i::InstrType::ADD);
        uint32_t sub = (0x20u << 25) | (3 << 20) | (2 << 15) | (1 << 7) | 0x33;
        CHECK(dec.decode(sub).type == rv32i::InstrType::SUB);
        PASS();
    }
    {
        TEST("Shift immediates: reserved shamt/funct7 encodings are illegal");
        // slli x1, x2, 33 (imm[5] set)
        uint32_t slli33 = (33u << 20) | (2 << 15) | (1 << 12) | (1 << 7) | 0x13;
        CHECK(dec.decode(slli33).type == rv32i::InstrType::ILLEGAL);
        // srli with funct7 = 0000001
        uint32_t bad_srli = (0x01u << 25) | (4 << 20) | (2 << 15) | (5 << 12) | (1 << 7) | 0x13;
        CHECK(dec.decode(bad_srli).type == rv32i::InstrType::ILLEGAL);
        // canonical slli/srai fine
        uint32_t slli4 = (4u << 20) | (2 << 15) | (1 << 12) | (1 << 7) | 0x13;
        CHECK(dec.decode(slli4).type == rv32i::InstrType::SLLI);
        uint32_t srai4 = (0x20u << 25) | (4 << 20) | (2 << 15) | (5 << 12) | (1 << 7) | 0x13;
        CHECK(dec.decode(srai4).type == rv32i::InstrType::SRAI);
        PASS();
    }
    {
        TEST("JALR requires funct3 = 000; other funct3 values are illegal");
        // jalr x1, 0(x2) canonical encoding
        CHECK(dec.decode(0x000100E7).type == rv32i::InstrType::JALR);
        // Same encoding with funct3 = 1 / 7 is reserved, not JALR.
        CHECK(dec.decode(0x000110E7).type == rv32i::InstrType::ILLEGAL);
        CHECK(dec.decode(0x000170E7).type == rv32i::InstrType::ILLEGAL);
        PASS();
    }
    {
        TEST("JALR with funct3 != 0 traps as illegal through the CPU");
        auto sys = make_sys();
        sys.memory.write32(0, 0x000110E7);   // jalr x1, 0(x2) with funct3 = 1
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(r.trap_value, 0x000110E7u);
        PASS();
    }
    {
        TEST("MISC-MEM: only FENCE decodes here; other funct3 illegal");
        CHECK(dec.decode(0x0FF0000F).type == rv32i::InstrType::FENCE);
        CHECK(dec.decode(0x0000100F).type == rv32i::InstrType::ILLEGAL); // fence.i -> Zifencei
        CHECK(dec.decode(0x0000200F).type == rv32i::InstrType::ILLEGAL);
        PASS();
    }
    {
        TEST("Golden RV32I encodings still decode");
        auto d = dec.decode(0x00310093);   // addi x1, x2, 3
        CHECK(d.type == rv32i::InstrType::ADDI);
        CHECK_EQ(d.rd, 1); CHECK_EQ(d.rs1, 2); CHECK_EQ((uint32_t)d.imm, 3u);
        d = dec.decode(0x00812283);        // lw x5, 8(x2)
        CHECK(d.type == rv32i::InstrType::LW);
        CHECK_EQ(d.rd, 5); CHECK_EQ((uint32_t)d.imm, 8u);
        PASS();
    }
}

// ============================================================================
// C. RV32I execution: misalignment, faults, IALIGN
// ============================================================================

static void test_rv32i_exec() {
    printf("C. RV32I execution\n");
    
    {
        TEST("Misaligned LW traps with cause 4 and mtval = address");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x101);                    // base
        sys.memory.write32(0, 0x00012283);               // lw x5, 0(x2)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ADDR_MISALIGNED);
        CHECK_EQ(r.trap_value, 0x101u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MTVAL), 0x101u);
        PASS();
    }
    {
        TEST("allow_misaligned_data = true executes misaligned LW");
        CPUConfig cfg; cfg.allow_misaligned_data = true;
        auto sys = make_sys(64 * 1024, cfg);
        sys.memory.write32(0x100, 0xAABBCCDD);
        sys.memory.write32(0x104, 0x11223344);
        sys.cpu.regs.write(2, 0x101);
        sys.memory.write32(0, 0x00012283);               // lw x5, 0(x2)
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(5), 0x44AABBCCu);     // little-endian
        PASS();
    }
    {
        TEST("Misaligned SH traps with cause 6");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x101);
        sys.memory.write32(0, 0x00511023);               // sh x5, 0(x2)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::STORE_ADDR_MISALIGNED);
        PASS();
    }
    {
        TEST("Load beyond memory becomes LOAD_ACCESS_FAULT, not a C++ throw");
        auto sys = make_sys(4096);
        sys.cpu.regs.write(2, 0x100000);                 // way out of range
        sys.memory.write32(0, 0x00012283);               // lw x5, 0(x2)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0x100000u);
        PASS();
    }
    {
        TEST("JALR to 2-misaligned target traps when C disabled, rd unwritten");
        CPUConfig cfg; cfg.enable_c_extension = false;
        auto sys = make_sys(64 * 1024, cfg);
        sys.cpu.regs.write(2, 0x102);                    // target = 0x102
        sys.cpu.regs.write(1, 0x55555555);
        sys.memory.write32(0, 0x000100E7);               // jalr x1, 0(x2)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::INSTR_ADDR_MISALIGNED);
        CHECK_EQ(r.trap_value, 0x102u);
        CHECK_EQ(sys.cpu.regs.read(1), 0x55555555u);     // link NOT written
        PASS();
    }
    {
        TEST("Same JALR target is fine with C enabled (IALIGN=16)");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x102);
        sys.memory.write32(0, 0x000100E7);               // jalr x1, 0(x2)
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 0x102u);
        CHECK_EQ(sys.cpu.regs.read(1), 4u);
        PASS();
    }
    {
        TEST("EBREAK sets mtval = pc; illegal sets mtval = instruction");
        auto sys = make_sys();
        sys.memory.write32(0, 0x00000013);               // nop
        sys.memory.write32(4, 0x00100073);               // ebreak
        sys.step();
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::BREAKPOINT);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MTVAL), 4u);
        
        auto sys2 = make_sys();
        sys2.memory.write32(0, 0xFFFFFFFF);              // illegal
        auto r2 = sys2.step();
        CHECK(r2.trap);
        CHECK_EQ(r2.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(sys2.cpu.csrs.read(zicsr::csr_addr::MTVAL), 0xFFFFFFFFu);
        PASS();
    }
    {
        TEST("WFI executes as a NOP");
        auto sys = make_sys();
        sys.memory.write32(0, 0x10500073);               // wfi
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 4u);
        PASS();
    }
}

// ============================================================================
// D. RV32C
// ============================================================================

static void test_rv32c() {
    printf("D. RV32C\n");
    rv32c::Decoder dec;
    
    {
        TEST("c.jalr ra jumps to the OLD value of ra (regression)");
        auto sys = make_sys();
        sys.cpu.regs.write(1, 0x200);                    // ra = 0x200
        sys.memory.write16(0, 0x9082);                   // c.jalr x1
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 0x200u);                    // old ra, not pc+2
        CHECK_EQ(sys.cpu.regs.read(1), 2u);              // link = pc + 2
        PASS();
    }
    {
        TEST("Reserved C encodings are illegal");
        CHECK(dec.decode(0x8002).type == rv32c::InstrType::ILLEGAL); // c.jr x0
        CHECK(dec.decode(0x4002).type == rv32c::InstrType::ILLEGAL); // c.lwsp x0
        CHECK(dec.decode(0x6081).type == rv32c::InstrType::ILLEGAL); // c.lui x1, 0
        CHECK(dec.decode(0x6101).type == rv32c::InstrType::ILLEGAL); // c.addi16sp sp, 0
        CHECK(dec.decode(0x6105).type == rv32c::InstrType::C_ADDI16SP); // c.addi16sp sp, 32
        // c.slli x1, 32+ (bit 12 set)
        CHECK(dec.decode(0x1082).type == rv32c::InstrType::ILLEGAL);
        // c.srli bit12: 100 1 00 000 00000 01 = 0x9001
        CHECK(dec.decode(0x9001).type == rv32c::InstrType::ILLEGAL);
        // c.srai bit12: 100 1 01 000 00000 01 = 0x9401
        CHECK(dec.decode(0x9401).type == rv32c::InstrType::ILLEGAL);
        // ...and the valid variants remain valid
        CHECK(dec.decode(0x8082).type == rv32c::InstrType::C_JR);    // c.jr ra
        CHECK(dec.decode(0x4082).type == rv32c::InstrType::C_LWSP);   // c.lwsp x1
        PASS();
    }
    {
        TEST("C.LUI x0 with nzimm != 0 is a HINT (executes as NOP)");
        auto sys = make_sys();
        sys.memory.write16(0, 0x6005);   // c.lui x0, 1
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 2u);
        sys.memory.write16(4, 0x707D);   // c.lui x0, -1
        sys.cpu.pc = 4;
        r = sys.step();
        CHECK(!r.trap);
        PASS();
    }
    {
        TEST("C.LW misaligned traps");
        auto sys = make_sys();
        sys.cpu.regs.write(8, 0x102);                    // x8 base
        sys.memory.write16(0, 0x4000 | (0 << 7) | (0 << 2)); // c.lw x8, 0(x8)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ADDR_MISALIGNED);
        PASS();
    }
    {
        TEST("Compressed instruction in the last halfword executes (no throw)");
        auto sys = make_sys(0x1000);
        sys.memory.write16(0x0FFE, 0x0001);              // c.nop at the very end
        sys.cpu.pc = 0x0FFE;
        auto r = sys.step();                              // must not throw
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 0x1000u);
        PASS();
    }
    {
        TEST("Instruction fetch out of bounds becomes INSTR_ACCESS_FAULT");
        auto sys = make_sys(0x1000);
        sys.cpu.pc = 0x2000;
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::INSTR_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0x2000u);
        PASS();
    }
    {
        TEST("Fault on the SECOND parcel: mtval = pc + 2, mepc = pc");
        auto sys = make_sys(0x1000);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800);
        // 32-bit instruction starting in the last halfword: lower parcel
        // has bits[1:0] = 11, upper parcel is out of bounds.
        sys.memory.write16(0x0FFE, 0x0073);               // bits[1:0] = 11
        sys.cpu.pc = 0x0FFE;
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::INSTR_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0x1000u);                  // faulting portion
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 0x0FFEu);  // start
        PASS();
    }
    {
        TEST("disasm() never throws on unmapped addresses");
        auto sys = make_sys(0x1000);
        CHECK(sys.disasm(0x10000) == "<fetch fault>");
        sys.memory.write16(0x0FFE, 0x0073);               // 32-bit word cut off
        CHECK(sys.disasm(0x0FFE) == "<fetch fault>");
        PASS();
    }
}

// ============================================================================
// E. A extension through the CPU (regression: was never dispatched)
// ============================================================================

static void test_rv32a() {
    printf("E. A extension via CPU\n");
    
    {
        TEST("AMOADD.W executes through CPU::step");
        auto sys = make_sys();
        sys.memory.write32(0x100, 10);
        sys.cpu.regs.write(5, 0x100);
        sys.cpu.regs.write(4, 32);
        sys.memory.write32(0, 0x0042A1AF);               // amoadd.w x3, x4, (x5)
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(3), 10u);
        CHECK_EQ(sys.memory.read32(0x100), 42u);
        PASS();
    }
    {
        TEST("LR.W / SC.W pair succeeds; SC without reservation fails");
        auto sys = make_sys();
        sys.memory.write32(0x100, 7);
        sys.cpu.regs.write(5, 0x100);
        sys.cpu.regs.write(4, 99);
        // lr.w x3, (x5): 00010 00 00000 rs1=5 010 rd=3 0101111
        sys.memory.write32(0, 0x1002A1AF);
        // sc.w x6, x4, (x5): 00011 00 rs2=4 rs1=5 010 rd=6 0101111
        sys.memory.write32(4, 0x1842A32F);
        sys.step();
        CHECK_EQ(sys.cpu.regs.read(3), 7u);
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(6), 0u);              // success
        CHECK_EQ(sys.memory.read32(0x100), 99u);
        // second SC without a reservation fails
        sys.cpu.pc = 4;
        sys.step();
        CHECK_EQ(sys.cpu.regs.read(6), 1u);
        PASS();
    }
    {
        TEST("Trap entry (exception) clears the LR/SC reservation");
        auto sys = make_sys();
        sys.memory.write32(0x100, 7);
        sys.cpu.regs.write(5, 0x100);
        sys.cpu.regs.write(4, 99);
        sys.memory.write32(0, 0x1002A1AF);               // lr.w x3, (x5)
        sys.memory.write32(4, 0x00000073);               // ecall
        sys.memory.write32(8, 0x1842A32F);               // sc.w x6, x4, (x5)
        sys.step();
        CHECK(sys.cpu.reservation.has_reservation());
        auto r = sys.step();
        CHECK(r.trap);
        CHECK(!sys.cpu.reservation.has_reservation());   // spec: traps clear it
        // SC after the trap must fail (rd = 1), even to the same address.
        sys.cpu.pc = 8;
        sys.step();
        CHECK_EQ(sys.cpu.regs.read(6), 1u);
        CHECK_EQ(sys.memory.read32(0x100), 7u);          // no store happened
        PASS();
    }
    {
        TEST("Trap entry (interrupt) clears the LR/SC reservation");
        auto sys = make_sys();
        sys.memory.write32(0x100, 7);
        sys.cpu.regs.write(5, 0x100);
        sys.cpu.regs.write(4, 99);
        sys.memory.write32(0, 0x1002A1AF);               // lr.w x3, (x5)
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200u);
        sys.step();
        CHECK(sys.cpu.reservation.has_reservation());
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        sys.cpu.set_timer_interrupt(true);
        auto r = sys.step();
        CHECK(r.interrupt);
        CHECK(!sys.cpu.reservation.has_reservation());
        // SC in the trap handler must fail (rd = 1).
        sys.memory.write32(0x200, 0x1842A32F);           // sc.w x6, x4, (x5)
        sys.step();
        CHECK_EQ(sys.cpu.regs.read(6), 1u);
        PASS();
    }
    {
        TEST("Misaligned AMO traps with cause 6, misaligned LR with cause 4");
        auto sys = make_sys();
        sys.cpu.regs.write(5, 0x102);
        sys.memory.write32(0, 0x0042A1AF);               // amoadd.w
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::STORE_ADDR_MISALIGNED);
        CHECK_EQ(r.trap_value, 0x102u);
        
        auto sys2 = make_sys();
        sys2.cpu.regs.write(5, 0x102);
        sys2.memory.write32(0, 0x1002A1AF);              // lr.w
        auto r2 = sys2.step();
        CHECK(r2.trap);
        CHECK_EQ(r2.trap_cause, exception::LOAD_ADDR_MISALIGNED);
        PASS();
    }
    {
        TEST("MISA advertises I, M, A, F, C");
        auto sys = make_sys();
        uint32_t misa = sys.cpu.csrs.read(zicsr::csr_addr::MISA);
        CHECK_EQ(misa, 0x40001125u);   // RV32 | I | M | A | F | C
        PASS();
    }
}

// ============================================================================
// F. Zbb / Zicond encodings and semantics
// ============================================================================

static void test_bitmanip_zicond() {
    printf("F. Zbb / Zicond\n");
    
    {
        TEST("ROR/ROL/RORI by 0 are identity (no UB; run under UBSan)");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0xDEADBEEF);
        sys.cpu.regs.write(3, 0);                        // shamt 0
        sys.memory.write32(0, zbb::encode::ror(1, 2, 3));
        sys.memory.write32(4, zbb::encode::rol(4, 2, 3));
        sys.memory.write32(8, zbb::encode::rori(5, 2, 0));
        sys.run(3);
        CHECK_EQ(sys.cpu.regs.read(1), 0xDEADBEEFu);
        CHECK_EQ(sys.cpu.regs.read(4), 0xDEADBEEFu);
        CHECK_EQ(sys.cpu.regs.read(5), 0xDEADBEEFu);
        PASS();
    }
    {
        TEST("czero.nez uses the ratified encoding (funct7 0000111/funct3 111)");
        CHECK_EQ(zicond::encode::czero_eqz(1, 2, 3), 0x0E3150B3u);
        CHECK_EQ(zicond::encode::czero_nez(1, 2, 3), 0x0E3170B3u);
        zicond::Decoder zd;
        CHECK(zd.decode(0x0E3170B3).type == zicond::InstrType::CZERO_NEZ);
        // Old (wrong) czero.nez encoding == MINU; must now be Zbb only
        uint32_t minu = (0x05u << 25) | (3 << 20) | (2 << 15) | (5 << 12) | (1 << 7) | 0x33;
        CHECK(!zd.is_zicond_instruction(minu));
        zbb::Decoder bd;
        CHECK(bd.decode(minu).type == zbb::InstrType::MINU);
        PASS();
    }
    {
        TEST("czero semantics through the CPU (incl. MINU disambiguation)");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 1234);
        sys.cpu.regs.write(3, 0);
        sys.memory.write32(0, zicond::encode::czero_eqz(1, 2, 3));  // rs2==0 -> 0
        sys.memory.write32(4, zicond::encode::czero_nez(4, 2, 3));  // rs2==0 -> rs1
        uint32_t minu = (0x05u << 25) | (3 << 20) | (2 << 15) | (5 << 12) | (6 << 7) | 0x33;
        sys.memory.write32(8, minu);                                // minu x6, x2, x3
        sys.run(3);
        CHECK_EQ(sys.cpu.regs.read(1), 0u);
        CHECK_EQ(sys.cpu.regs.read(4), 1234u);
        CHECK_EQ(sys.cpu.regs.read(6), 0u);              // min(1234, 0) unsigned
        PASS();
    }
    {
        TEST("Zba sh1add/sh2add/sh3add through the CPU");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x10);
        sys.cpu.regs.write(3, 0x1);
        sys.memory.write32(0, zba::encode::sh1add(1, 2, 3));
        sys.memory.write32(4, zba::encode::sh2add(4, 2, 3));
        sys.memory.write32(8, zba::encode::sh3add(5, 2, 3));
        sys.run(3);
        CHECK_EQ(sys.cpu.regs.read(1), 0x21u);
        CHECK_EQ(sys.cpu.regs.read(4), 0x41u);
        CHECK_EQ(sys.cpu.regs.read(5), 0x81u);
        PASS();
    }
    {
        TEST("Zbs bset/bclr/bext through the CPU");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x0F0);
        sys.cpu.regs.write(3, 4);
        sys.memory.write32(0, zbs::encode::bset(1, 2, 3));
        sys.memory.write32(4, zbs::encode::bclr(4, 2, 3));
        sys.memory.write32(8, zbs::encode::bext(5, 2, 3));
        sys.run(3);
        CHECK_EQ(sys.cpu.regs.read(1), 0x0F0u);          // bit 4 already set
        CHECK_EQ(sys.cpu.regs.read(4), 0x0E0u);
        CHECK_EQ(sys.cpu.regs.read(5), 1u);
        PASS();
    }
    {
        TEST("Disabled extensions trap as illegal");
        CPUConfig cfg;
        cfg.enable_zbb = false;
        cfg.enable_zicond = false;
        auto sys = make_sys(64 * 1024, cfg);
        sys.memory.write32(0, zbb::encode::rori(1, 2, 5));
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        sys.cpu.pc = 4;
        sys.memory.write32(4, zicond::encode::czero_eqz(1, 2, 3));
        r = sys.step();
        CHECK(r.trap);
        PASS();
    }
}

// ============================================================================
// G. F extension
// ============================================================================

static void test_rv32f() {
    printf("G. F extension\n");
    
    {
        TEST("Arithmetic NaN results are canonicalized to 0x7FC00000");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(INFINITY));
        sys.cpu.fregs.write_bits(2, f2b(-INFINITY));
        sys.memory.write32(0, rv32f::encode::fadd_s(3, 1, 2));  // inf + -inf
        // NaN with payload propagated through fadd:
        sys.cpu.fregs.write_bits(4, 0x7F800001);         // sNaN
        sys.cpu.fregs.write_bits(5, f2b(1.0f));
        sys.memory.write32(4, rv32f::encode::fadd_s(6, 4, 5));
        sys.run(2);
        CHECK_EQ(sys.cpu.fregs.read_bits(3), 0x7FC00000u);
        CHECK_EQ(sys.cpu.fregs.read_bits(6), 0x7FC00000u);
        // NV must be latched in fcsr for both
        CHECK((sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS) & 0x10) != 0);
        PASS();
    }
    {
        TEST("FCVT.W.S of exactly -2^31 is valid (no NV)");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(-2147483648.0f));
        sys.memory.write32(0, rv32f::encode::fcvt_w_s(5, 1, 1)); // RTZ
        sys.run(1);
        CHECK_EQ(sys.cpu.regs.read(5), 0x80000000u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0u);
        PASS();
    }
    {
        TEST("FCVT.W.S of 2^31 saturates to INT32_MAX with NV");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(2147483648.0f));
        sys.memory.write32(0, rv32f::encode::fcvt_w_s(5, 1, 1));
        sys.run(1);
        CHECK_EQ(sys.cpu.regs.read(5), 0x7FFFFFFFu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x10u);  // NV only
        PASS();
    }
    {
        TEST("FCVT.W.S of 1.5 (RTZ) = 1 and raises NX");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(1.5f));
        sys.memory.write32(0, rv32f::encode::fcvt_w_s(5, 1, 1));
        sys.run(1);
        CHECK_EQ(sys.cpu.regs.read(5), 1u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x01u);  // NX
        PASS();
    }
    {
        TEST("FCVT.WU.S of -0.5 (RTZ) = 0 with NX only, -1.0 raises NV");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(-0.5f));
        sys.memory.write32(0, rv32f::encode::fcvt_wu_s(5, 1, 1));
        sys.run(1);
        CHECK_EQ(sys.cpu.regs.read(5), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x01u);  // NX, no NV
        
        auto sys2 = make_sys();
        sys2.cpu.fregs.write_bits(1, f2b(-1.0f));
        sys2.memory.write32(0, rv32f::encode::fcvt_wu_s(5, 1, 1));
        sys2.run(1);
        CHECK_EQ(sys2.cpu.regs.read(5), 0u);
        CHECK_EQ(sys2.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x10u); // NV
        PASS();
    }
    {
        TEST("FCVT.W.S of NaN = INT32_MAX with NV");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, 0x7FC00000);
        sys.memory.write32(0, rv32f::encode::fcvt_w_s(5, 1, 1));
        sys.run(1);
        CHECK_EQ(sys.cpu.regs.read(5), 0x7FFFFFFFu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x10u);
        PASS();
    }
    {
        TEST("Reserved static rm (101/110) is an illegal instruction");
        rv32f::Decoder fd;
        CHECK(fd.decode(rv32f::encode::fadd_s(1, 2, 3, 0b101)).type
              == rv32f::InstrType::ILLEGAL);
        CHECK(fd.decode(rv32f::encode::fadd_s(1, 2, 3, 0b110)).type
              == rv32f::InstrType::ILLEGAL);
        // ...but rm is irrelevant for non-rounding ops like FSGNJ (funct3 is
        // the operation selector there)
        CHECK(fd.decode(rv32f::encode::fsgnj_s(1, 2, 3)).type
              == rv32f::InstrType::FSGNJ_S);
        PASS();
    }
    {
        TEST("DYN rounding with invalid frm traps as illegal");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::FRM, 0b111);   // invalid dynamic rm
        sys.cpu.fregs.write_bits(1, f2b(1.0f));
        sys.cpu.fregs.write_bits(2, f2b(2.0f));
        sys.memory.write32(0, rv32f::encode::fadd_s(3, 1, 2, 0b111)); // DYN
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        PASS();
    }
    {
        TEST("Host FP rounding mode is restored after execution");
        std::fesetround(FE_UPWARD);
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(1.0f));
        sys.cpu.fregs.write_bits(2, f2b(3.0f));
        sys.memory.write32(0, rv32f::encode::fdiv_s(3, 1, 2, 0b001)); // RTZ
        sys.run(1);
        CHECK_EQ(std::fegetround(), FE_UPWARD);
        std::fesetround(FE_TONEAREST);
        PASS();
    }
    {
        TEST("Directed rounding actually applies (fdiv 1/3 RUP vs RDN differ)");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(1.0f));
        sys.cpu.fregs.write_bits(2, f2b(3.0f));
        sys.memory.write32(0, rv32f::encode::fdiv_s(3, 1, 2, 0b011)); // RUP
        sys.memory.write32(4, rv32f::encode::fdiv_s(4, 1, 2, 0b010)); // RDN
        sys.run(2);
        uint32_t up = sys.cpu.fregs.read_bits(3);
        uint32_t dn = sys.cpu.fregs.read_bits(4);
        CHECK_EQ(up, dn + 1);   // adjacent floats around 1/3
        // NX flag latched
        CHECK((sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS) & 0x01) != 0);
        PASS();
    }
    {
        TEST("FMIN/FMAX: signed zeros and NaN operands per spec");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(-0.0f));
        sys.cpu.fregs.write_bits(2, f2b(+0.0f));
        sys.cpu.fregs.write_bits(3, 0x7FC00000);          // qNaN
        sys.cpu.fregs.write_bits(4, f2b(5.0f));
        sys.memory.write32(0,  rv32f::encode::fmin_s(5, 2, 1));  // min(+0,-0) = -0
        sys.memory.write32(4,  rv32f::encode::fmax_s(6, 1, 2));  // max(-0,+0) = +0
        sys.memory.write32(8,  rv32f::encode::fmin_s(7, 3, 4));  // min(NaN,5) = 5
        sys.run(3);
        CHECK_EQ(sys.cpu.fregs.read_bits(5), 0x80000000u);
        CHECK_EQ(sys.cpu.fregs.read_bits(6), 0x00000000u);
        CHECK_EQ(sys.cpu.fregs.read_bits(7), f2b(5.0f));
        // qNaN operands do not raise NV for fmin/fmax
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS) & 0x10u, 0u);
        PASS();
    }
    {
        TEST("FLW/FSW through the CPU; misaligned FLW traps");
        auto sys = make_sys();
        sys.memory.write32(0x100, f2b(2.5f));
        sys.cpu.regs.write(2, 0x100);
        sys.memory.write32(0, rv32f::encode::flw(1, 2, 0));      // flw f1, 0(x2)
        sys.memory.write32(4, rv32f::encode::fadd_s(2, 1, 1));   // f2 = 5.0
        sys.memory.write32(8, rv32f::encode::fsw(2, 2, 4));      // fsw f2, 4(x2)
        sys.run(3);
        CHECK_EQ(sys.memory.read32(0x104), f2b(5.0f));
        
        auto sys2 = make_sys();
        sys2.cpu.regs.write(2, 0x101);
        sys2.memory.write32(0, rv32f::encode::flw(1, 2, 0));
        auto r = sys2.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ADDR_MISALIGNED);
        PASS();
    }
    {
        TEST("FLW/FSW negative immediates are sign-extended correctly");
        // Regression: the 12-bit immediate was sign-extended from bit 12
        // instead of bit 11, turning negative offsets into large positive
        // ones (flw f9, -164(s5) computed s5 + 3932).
        rv32f::Decoder dec;
        CHECK_EQ(dec.decode(rv32f::encode::flw(10, 5, -4)).imm, -4);
        CHECK_EQ(dec.decode(rv32f::encode::fsw(10, 5, -8)).imm, -8);
        CHECK_EQ(dec.decode(rv32f::encode::flw(10, 5, -2048)).imm, -2048);
        CHECK_EQ(dec.decode(rv32f::encode::flw(10, 5, 2047)).imm, 2047);

        auto sys = make_sys();
        sys.cpu.regs.write(5, 0x400);
        sys.memory.write32(0x3FC, f2b(1.0f));
        sys.memory.write32(0, rv32f::encode::flw(10, 5, -4));  // flw f10, -4(x5)
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(10), f2b(1.0f));
        sys.memory.write32(4, rv32f::encode::fsw(10, 5, -8));  // fsw f10, -8(x5)
        r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.memory.read32(0x3F8), f2b(1.0f));
        PASS();
    }
    {
        TEST("FMADD single-rounding and FCLASS through the CPU");
        auto sys = make_sys();
        sys.cpu.fregs.write_bits(1, f2b(3.0f));
        sys.cpu.fregs.write_bits(2, f2b(4.0f));
        sys.cpu.fregs.write_bits(3, f2b(5.0f));
        sys.memory.write32(0, rv32f::encode::fmadd_s(4, 1, 2, 3)); // 3*4+5
        sys.memory.write32(4, rv32f::encode::fclass_s(5, 4));
        sys.run(2);
        CHECK_EQ(b2f(sys.cpu.fregs.read_bits(4)), 17.0f);
        CHECK_EQ(sys.cpu.regs.read(5), 1u << 6);          // positive normal
        PASS();
    }
    {
        TEST("F disabled: FLW and fcsr access trap; MISA lacks F");
        CPUConfig cfg; cfg.enable_f_extension = false;
        auto sys = make_sys(64 * 1024, cfg);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MISA) & (1u << 5), 0u);
        sys.memory.write32(0, rv32f::encode::flw(1, 2, 0));
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        sys.cpu.pc = 4;
        // csrr x1, fcsr
        sys.memory.write32(4, (0x003u << 20) | (0 << 15) | (2 << 12) | (1 << 7) | 0x73);
        r = sys.step();
        CHECK(r.trap);
        PASS();
    }
    {
        TEST("SoftFloat: FNMADD/FNMSUB negate before rounding (RUP/RDN + zero sign)");
        auto sys = make_sys();
        // -(1.0 * 1.0) - 1e-10 = -1.0000000001; RUP toward +inf MUST be -1.0 (0xBF800000).
        sys.cpu.fregs.write(1, 1.0f);
        sys.cpu.fregs.write(2, 1.0f);
        sys.cpu.fregs.write(3, 1e-10f);
        sys.memory.write32(0, rv32f::encode::fnmadd_s(4, 1, 2, 3, 0b011)); // RUP
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(4), 0xBF800000u);

        // -(1.0 * 1.0) + 1e-10 = -0.9999999999; RDN toward -inf MUST be -1.0 (0xBF800000).
        sys.memory.write32(4, rv32f::encode::fnmsub_s(5, 1, 2, 3, 0b010)); // RDN
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(5), 0xBF800000u);

        // Exact cancellation under RDN must produce -0.0 (0x80000000): -(1*1) - (-1) = 0
        sys.cpu.fregs.write(3, -1.0f);
        sys.memory.write32(8, rv32f::encode::fnmadd_s(6, 1, 2, 3, 0b010)); // RDN
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(6), 0x80000000u);
        PASS();
    }
    {
        TEST("SoftFloat: RMM exact ties (FADD, FMUL, FMA, FCVT.S.W/WU)");
        auto sys = make_sys();
        // FCVT.S.W: 2^24 + 1 = 0x01000001 is exact tie between 2^24 and 2^24+2
        // RNE -> 0x4B800000, RMM -> 0x4B800001
        sys.cpu.regs.write(1, 0x01000001u);
        sys.memory.write32(0, rv32f::encode::fcvt_s_w(1, 1, 0b000));  // RNE
        sys.memory.write32(4, rv32f::encode::fcvt_s_w(2, 1, 0b100));  // RMM
        sys.memory.write32(8, rv32f::encode::fcvt_s_wu(3, 1, 0b100)); // RMM
        sys.run(3);
        CHECK_EQ(sys.cpu.fregs.read_bits(1), 0x4B800000u);
        CHECK_EQ(sys.cpu.fregs.read_bits(2), 0x4B800001u);
        CHECK_EQ(sys.cpu.fregs.read_bits(3), 0x4B800001u);

        // Negative tie: -(2^24 + 1) -> RMM rounds away from zero to -(2^24 + 2)
        sys.cpu.regs.write(2, static_cast<uint32_t>(-0x01000001));
        sys.memory.write32(12, rv32f::encode::fcvt_s_w(4, 2, 0b100));
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(4), 0xCB800001u);

        // FADD.S exact tie: 2.0 + 2^-23 -> RNE=0x40000000, RMM=0x40000001
        sys.cpu.fregs.write_bits(5, 0x40000000u);
        sys.cpu.fregs.write_bits(6, 0x34000000u);
        sys.memory.write32(16, rv32f::encode::fadd_s(7, 5, 6, 0b000)); // RNE
        sys.memory.write32(20, rv32f::encode::fadd_s(8, 5, 6, 0b100)); // RMM
        sys.run(2);
        CHECK_EQ(sys.cpu.fregs.read_bits(7), 0x40000000u);
        CHECK_EQ(sys.cpu.fregs.read_bits(8), 0x40000001u);
        PASS();
    }
    {
        TEST("SoftFloat: IEEE 754-2008 after-rounding tininess & FMA(0,inf,qNaN)");
        auto sys = make_sys();
        // (1 + 2^-23)*2^-126 * (1 - 2^-23) = (1 - 2^-46)*2^-126:
        // tiny before rounding, NOT tiny after rounding -> 0x00800000, NX=1, UF=0.
        sys.cpu.fregs.write_bits(1, 0x00800001u);
        sys.cpu.fregs.write_bits(2, 0x3F7FFFFEu);
        sys.memory.write32(0, rv32f::encode::fmul_s(3, 1, 2, 0b000));
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(3), 0x00800000u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x01u); // NX only, no UF

        // 2^-126 * (1 - 2^-24) = (2 - 2^-23)*2^-127:
        // tiny even after 24-bit unbounded rounding -> 0x00800000, NX=1, UF=1.
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        sys.cpu.fregs.write_bits(1, 0x00800000u);
        sys.cpu.fregs.write_bits(2, 0x3F7FFFFFu);
        sys.memory.write32(4, rv32f::encode::fmul_s(3, 1, 2, 0b000));
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(3), 0x00800000u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x03u); // UF | NX

        // FMADD(0, +inf, qNaN) must raise NV=1 and return canonical qNaN
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        sys.cpu.fregs.write_bits(1, 0x00000000u);
        sys.cpu.fregs.write_bits(2, 0x7F800000u);
        sys.cpu.fregs.write_bits(3, 0x7FC00000u);
        sys.memory.write32(8, rv32f::encode::fmadd_s(4, 1, 2, 3, 0b000));
        sys.step();
        CHECK_EQ(sys.cpu.fregs.read_bits(4), 0x7FC00000u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x10u); // NV
        PASS();
    }
    {
        TEST("mstatus.FS tracking: Off traps F/Zcf/fcsr, state writes mark Dirty/SD");
        auto sys = make_sys();
        // Reset default: FS = Initial (01), SD = 0
        uint32_t ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ((ms >> 13) & 3u, 1u);
        CHECK_EQ(ms & zicsr::CSRFile::MSTATUS_SD, 0u);

        // Set FS = Clean (10): non-modifying FSW / FCLASS / csrr fcsr keep Clean
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 2u << 13);
        sys.cpu.regs.write(2, 0x200);
        sys.memory.write32(0, rv32f::encode::fsw(1, 2, 0));
        sys.memory.write32(4, rv32f::encode::fclass_s(3, 1));
        sys.memory.write32(8, zicsr::encode::csrr(4, zicsr::csr_addr::FCSR));
        sys.run(3);
        ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ((ms >> 13) & 3u, 2u);
        CHECK_EQ(ms & zicsr::CSRFile::MSTATUS_SD, 0u);

        // Modifying FP state (FLW or FADD.S) transitions FS -> Dirty (11), SD = 1
        sys.memory.write32(12, rv32f::encode::flw(1, 2, 0));
        sys.step();
        ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ((ms >> 13) & 3u, 3u);
        CHECK(ms & zicsr::CSRFile::MSTATUS_SD);

        // Set FS = Off (00): F, Zcf, and fcsr/fflags/frm accesses must all trap
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 0);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) & zicsr::CSRFile::MSTATUS_FS, 0u);
        sys.cpu.pc = 0x100;
        auto r = sys.cpu.step(sys.memory, rv32f::encode::fadd_s(1, 2, 3));
        CHECK(r.trap); CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        sys.cpu.pc = 0x100;
        r = sys.cpu.step(sys.memory, rv32fc::encode::c_flwsp(1, 0));
        CHECK(r.trap); CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        sys.cpu.pc = 0x100;
        r = sys.cpu.step(sys.memory, zicsr::encode::csrr(1, zicsr::csr_addr::FCSR));
        CHECK(r.trap); CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        PASS();
    }
}

// ============================================================================
// H. FC (compressed floating-point)
// ============================================================================

static void test_rv32fc() {
    printf("H. FC compressed floating-point\n");
    
    {
        TEST("C.FLWSP with rd = f0 is VALID (regression)");
        rv32fc::Decoder dec;
        auto d = dec.decode(0x6002);                      // c.flwsp f0, 0(sp)
        CHECK(d.type == rv32fc::InstrType::C_FLWSP);
        CHECK_EQ(d.rd, 0);
        
        auto sys = make_sys();
        sys.memory.write32(0x100, f2b(1.5f));
        sys.cpu.regs.write(2, 0x100);                     // sp
        sys.memory.write16(0, 0x6002);
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(0), f2b(1.5f));
        PASS();
    }
    {
        TEST("C.FLW / C.FSW / C.FSWSP execute through the CPU");
        auto sys = make_sys();
        sys.memory.write32(0x100, f2b(2.0f));
        sys.cpu.regs.write(8, 0x100);                     // x8 base
        sys.cpu.regs.write(2, 0x200);                     // sp
        // c.flw f8, 0(x8)
        sys.memory.write16(0, rv32fc::encode::c_flw(8, 8, 0));
        // c.fsw f8, 4(x8)
        sys.memory.write16(2, rv32fc::encode::c_fsw(8, 8, 4));
        // c.fswsp f8, 0(sp)
        sys.memory.write16(4, rv32fc::encode::c_fswsp(8, 0));
        sys.run(3);
        CHECK_EQ(sys.memory.read32(0x104), f2b(2.0f));
        CHECK_EQ(sys.memory.read32(0x200), f2b(2.0f));
        PASS();
    }
    {
        TEST("C.FLW misaligned traps; FC round-trips via opgen");
        auto sys = make_sys();
        sys.cpu.regs.write(8, 0x101);
        sys.memory.write16(0, rv32fc::encode::c_flw(8, 8, 0));
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ADDR_MISALIGNED);
        
        rv32fc::Decoder dec;
        rv32fc::opgen::OpcodeGenerator gen(42);
        for (int i = 0; i < 5000; i++) {
            uint16_t op = gen.generate_random();
            CHECK(dec.is_compressed_float(op));
            CHECK(dec.decode(op).type != rv32fc::InstrType::ILLEGAL);
        }
        PASS();
    }
}

// ============================================================================
// H2. Zcb / Zcmp / Zcmt (Zc code-size family)
// ============================================================================

static void test_zc_extensions() {
    printf("H2. Zcb / Zcmp / Zcmt\n");
    
    // ---- Zcb ------------------------------------------------------------
    
    {
        TEST("Zcb golden encodings decode with correct fields");
        zcb::Decoder dec;
        // c.lbu x9, 2(x8)
        CHECK_EQ(zcb::encode::c_lbu(9, 8, 2), 0x8024u);
        auto d = dec.decode(0x8024);
        CHECK(d.type == zcb::InstrType::C_LBU);
        CHECK_EQ(d.rd, 9); CHECK_EQ(d.rs1, 8); CHECK_EQ(d.uimm, 2u);
        // c.lh x8, 2(x9)
        CHECK_EQ(zcb::encode::c_lh(8, 9, 2), 0x84E0u);
        d = dec.decode(0x84E0);
        CHECK(d.type == zcb::InstrType::C_LH);
        CHECK_EQ(d.rd, 8); CHECK_EQ(d.rs1, 9); CHECK_EQ(d.uimm, 2u);
        // c.sh x9, 2(x8)
        CHECK_EQ(zcb::encode::c_sh(9, 8, 2), 0x8C24u);
        d = dec.decode(0x8C24);
        CHECK(d.type == zcb::InstrType::C_SH);
        CHECK_EQ(d.rs2, 9); CHECK_EQ(d.rs1, 8); CHECK_EQ(d.uimm, 2u);
        // Unary group and c.mul
        CHECK_EQ(zcb::encode::c_zext_b(8), 0x9C61u);
        CHECK_EQ(zcb::encode::c_mul(8, 9), 0x9C45u);
        CHECK(dec.decode(0x9C61).type == zcb::InstrType::C_ZEXT_B);
        d = dec.decode(0x9C45);
        CHECK(d.type == zcb::InstrType::C_MUL);
        CHECK_EQ(d.rd, 8); CHECK_EQ(d.rs2, 9);
        PASS();
    }
    {
        TEST("Zcb load/store semantics (byte/halfword, sign/zero)");
        auto sys = make_sys();
        sys.memory.write32(0x100, 0x8000FF7F);
        sys.cpu.regs.write(8, 0x100);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcb::encode::c_lbu(9, 8, 1));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(9), 0xFFu);
        r = sys.cpu.step(sys.memory, zcb::encode::c_lhu(9, 8, 2));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(9), 0x8000u);
        r = sys.cpu.step(sys.memory, zcb::encode::c_lh(9, 8, 2));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(9), 0xFFFF8000u);   // sign-extended
        sys.cpu.regs.write(9, 0xAABBCCDD);
        r = sys.cpu.step(sys.memory, zcb::encode::c_sb(9, 8, 0));
        CHECK(!r.trap);
        CHECK_EQ(sys.memory.read8(0x100), 0xDDu);
        r = sys.cpu.step(sys.memory, zcb::encode::c_sh(9, 8, 2));
        CHECK(!r.trap);
        CHECK_EQ(sys.memory.read16(0x102), 0xCCDDu);
        PASS();
    }
    {
        TEST("Zcb unary ops and c.mul semantics");
        auto sys = make_sys();
        sys.cpu.pc = 0x40;
        sys.cpu.regs.write(8, 0xDEADBE80);
        CHECK(!sys.cpu.step(sys.memory, zcb::encode::c_zext_b(8)).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0x80u);
        sys.cpu.regs.write(8, 0xDEADBE80);
        CHECK(!sys.cpu.step(sys.memory, zcb::encode::c_sext_b(8)).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0xFFFFFF80u);
        sys.cpu.regs.write(8, 0xDEADBE80);
        CHECK(!sys.cpu.step(sys.memory, zcb::encode::c_zext_h(8)).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0xBE80u);
        sys.cpu.regs.write(8, 0xDEADBE80);
        CHECK(!sys.cpu.step(sys.memory, zcb::encode::c_sext_h(8)).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0xFFFFBE80u);
        sys.cpu.regs.write(8, 0xDEADBE80);
        CHECK(!sys.cpu.step(sys.memory, zcb::encode::c_not(8)).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0x2152417Fu);
        sys.cpu.regs.write(8, 7);
        sys.cpu.regs.write(9, 6);
        CHECK(!sys.cpu.step(sys.memory, zcb::encode::c_mul(8, 9)).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 42u);
        PASS();
    }
    {
        TEST("Zcb misaligned halfword accesses trap with mtval = address");
        auto sys = make_sys();
        sys.cpu.regs.write(8, 0x101);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcb::encode::c_lh(9, 8, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ADDR_MISALIGNED);
        CHECK_EQ(r.trap_value, 0x101u);
        r = sys.cpu.step(sys.memory, zcb::encode::c_sh(9, 8, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::STORE_ADDR_MISALIGNED);
        CHECK_EQ(r.trap_value, 0x101u);
        PASS();
    }
    {
        TEST("Zcb reserved sub-encodings decode as ILLEGAL");
        zcb::Decoder dec;
        // Quadrant 0 funct3 = 100, slots 12..10 = 100-111
        for (uint32_t sub = 4; sub < 8; sub++) {
            CHECK(dec.decode(static_cast<uint16_t>(
                      (0b100u << 13) | (sub << 10) | 0xFCu)).type ==
                  zcb::InstrType::ILLEGAL);
        }
        // c.sh with bit6 = 1
        CHECK(dec.decode(static_cast<uint16_t>(
                  (0b100u << 13) | (0b011u << 10) | (1u << 6) | 0x80u)).type ==
              zcb::InstrType::ILLEGAL);
        // RV64 slots c.subw / c.addw (funct2 = 00 / 01)
        for (uint32_t f2 = 0; f2 < 2; f2++) {
            CHECK(dec.decode(static_cast<uint16_t>(
                      (0b100u << 13) | (1u << 12) | (0b11u << 10) |
                      (f2 << 5) | 0x01u)).type == zcb::InstrType::ILLEGAL);
        }
        // Unary 100 (c.zext.w, RV64-only), 110, 111
        const uint32_t bad_unary[] = {4u, 6u, 7u};
        for (uint32_t op : bad_unary) {
            CHECK(dec.decode(static_cast<uint16_t>(
                      (0b100u << 13) | (0b111u << 10) | (0b11u << 5) |
                      (op << 2) | 0x01u)).type == zcb::InstrType::ILLEGAL);
        }
        PASS();
    }
    {
        TEST("Zcb prerequisite gating: c.mul needs M, sext/zext.h need Zbb");
        // M disabled: c.mul illegal, the rest of Zcb still works
        CPUConfig cfg; cfg.enable_m_extension = false;
        auto sys = make_sys(64 * 1024, cfg);
        sys.cpu.regs.write(8, 0x11);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcb::encode::c_mul(8, 9));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(r.trap_value, (uint32_t)zcb::encode::c_mul(8, 9));
        r = sys.cpu.step(sys.memory, zcb::encode::c_zext_b(8));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0x11u);
        
        // Zbb disabled: c.sext.b/c.zext.h/c.sext.h illegal;
        // c.zext.b/c.not/c.mul remain valid.
        CPUConfig cfg2; cfg2.enable_zbb = false;
        auto sys2 = make_sys(64 * 1024, cfg2);
        sys2.cpu.regs.write(8, 0x80);
        sys2.cpu.pc = 0x40;
        const uint16_t zbb_dep[] = {zcb::encode::c_sext_b(8),
                                    zcb::encode::c_zext_h(8),
                                    zcb::encode::c_sext_h(8)};
        for (uint16_t op : zbb_dep) {
            r = sys2.cpu.step(sys2.memory, op);
            CHECK(r.trap);
            CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
            CHECK_EQ(r.trap_value, (uint32_t)op);
        }
        CHECK(!sys2.cpu.step(sys2.memory, zcb::encode::c_zext_b(8)).trap);
        CHECK_EQ(sys2.cpu.regs.read(8), 0x80u);
        CHECK(!sys2.cpu.step(sys2.memory, zcb::encode::c_not(8)).trap);
        CHECK_EQ(sys2.cpu.regs.read(8), ~0x80u);
        sys2.cpu.regs.write(9, 3);
        CHECK(!sys2.cpu.step(sys2.memory, zcb::encode::c_mul(8, 9)).trap);
        CHECK_EQ(sys2.cpu.regs.read(8), (~0x80u) * 3u);
        PASS();
    }
    {
        TEST("Zcb disabled: Zcb encodings trap as illegal (mtval = parcel)");
        CPUConfig cfg; cfg.enable_zcb = false;
        auto sys = make_sys(64 * 1024, cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcb::encode::c_zext_b(8));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(r.trap_value, (uint32_t)zcb::encode::c_zext_b(8));
        PASS();
    }
    
    // ---- Zcmp -----------------------------------------------------------
    
    {
        TEST("Zcmp golden encodings (spec examples) and stack_adj table");
        zcmp::Decoder dec;
        // From the Zcmp spec: cm.push {ra, s0-s11}, -96 = 0xb8fa
        CHECK_EQ(zcmp::encode::cm_push(15, 2), 0xB8FAu);
        // cm.popretz {ra, s0-s11}, 96 = 0xbcfa
        CHECK_EQ(zcmp::encode::cm_popretz(15, 2), 0xBCFAu);
        auto d = dec.decode(0xB8FA);
        CHECK(d.type == zcmp::InstrType::CM_PUSH);
        CHECK_EQ(d.rlist, 15); CHECK_EQ(d.spimm, 2);
        CHECK_EQ(d.stack_adj(), 96u);
        d = dec.decode(0xBCFA);
        CHECK(d.type == zcmp::InstrType::CM_POPRETZ);
        CHECK_EQ(d.stack_adj(), 96u);
        // stack_adj_base table (RV32I)
        CHECK_EQ(zcmp::stack_adj_base(4), 16u);
        CHECK_EQ(zcmp::stack_adj_base(7), 16u);
        CHECK_EQ(zcmp::stack_adj_base(8), 32u);
        CHECK_EQ(zcmp::stack_adj_base(11), 32u);
        CHECK_EQ(zcmp::stack_adj_base(12), 48u);
        CHECK_EQ(zcmp::stack_adj_base(14), 48u);
        CHECK_EQ(zcmp::stack_adj_base(15), 64u);
        PASS();
    }
    {
        TEST("cm.push {ra, s0-s2}, -64 expands per the spec example");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x1000);   // sp
        sys.cpu.regs.write(1, 0xAAAA);   // ra
        sys.cpu.regs.write(8, 0x1111);   // s0
        sys.cpu.regs.write(9, 0x2222);   // s1
        sys.cpu.regs.write(18, 0x3333);  // s2
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_push(7, 3));
        CHECK(!r.trap);
        CHECK_EQ(sys.memory.read32(0xFFCu), 0x3333u);  // s2 at -4(sp)
        CHECK_EQ(sys.memory.read32(0xFF8u), 0x2222u);  // s1 at -8(sp)
        CHECK_EQ(sys.memory.read32(0xFF4u), 0x1111u);  // s0 at -12(sp)
        CHECK_EQ(sys.memory.read32(0xFF0u), 0xAAAAu);  // ra at -16(sp)
        CHECK_EQ(sys.cpu.regs.read(2), 0x1000u - 64u); // sp -= 64
        PASS();
    }
    {
        TEST("cm.pop {ra, s0-s3}, 48 expands per the spec example");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x100);    // sp
        sys.memory.write32(0x12C, 0xD3); // s3 at 44(sp)
        sys.memory.write32(0x128, 0xD2); // s2 at 40(sp)
        sys.memory.write32(0x124, 0xD1); // s1 at 36(sp)
        sys.memory.write32(0x120, 0xD0); // s0 at 32(sp)
        sys.memory.write32(0x11C, 0xDA); // ra at 28(sp)
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_pop(8, 1));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(19), 0xD3u);  // s3
        CHECK_EQ(sys.cpu.regs.read(18), 0xD2u);  // s2
        CHECK_EQ(sys.cpu.regs.read(9), 0xD1u);   // s1
        CHECK_EQ(sys.cpu.regs.read(8), 0xD0u);   // s0
        CHECK_EQ(sys.cpu.regs.read(1), 0xDAu);   // ra
        CHECK_EQ(sys.cpu.regs.read(2), 0x100u + 48u);
        CHECK(!r.branch_taken);
        PASS();
    }
    {
        TEST("cm.push/cm.pop round trip preserves the full register list");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x2000);
        const int list[13] = {1, 8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
        uint32_t vals[13];
        for (int i = 0; i < 13; i++) {
            vals[i] = 0xC0DE0000u + i;
            sys.cpu.regs.write(list[i], vals[i]);
        }
        sys.cpu.pc = 0x40;
        CHECK(!sys.cpu.step(sys.memory, zcmp::encode::cm_push(15, 0)).trap);
        CHECK_EQ(sys.cpu.regs.read(2), 0x2000u - 64u);
        for (int r_ : list) sys.cpu.regs.write(r_, 0xDEAD);   // clobber
        CHECK(!sys.cpu.step(sys.memory, zcmp::encode::cm_pop(15, 0)).trap);
        CHECK_EQ(sys.cpu.regs.read(2), 0x2000u);
        for (int i = 0; i < 13; i++)
            CHECK_EQ(sys.cpu.regs.read(list[i]), vals[i]);
        PASS();
    }
    {
        TEST("cm.popret returns to the loaded ra; cm.popretz also clears a0");
        auto sys = make_sys();
        sys.cpu.regs.write(2, 0x100);
        sys.memory.write32(0x10C, 0x246);  // ra at 12(sp), rlist=4, adj=16
        sys.cpu.regs.write(10, 0xFFFF);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_popret(4, 0));
        CHECK(!r.trap);
        CHECK(r.branch_taken);
        CHECK_EQ(r.next_pc, 0x246u);
        CHECK_EQ(sys.cpu.regs.read(2), 0x110u);
        CHECK_EQ(sys.cpu.regs.read(10), 0xFFFFu);   // untouched by popret
        
        sys.cpu.regs.write(2, 0x100);
        sys.cpu.pc = 0x40;
        r = sys.cpu.step(sys.memory, zcmp::encode::cm_popretz(4, 0));
        CHECK(!r.trap);
        CHECK(r.branch_taken);
        CHECK_EQ(r.next_pc, 0x246u);
        CHECK_EQ(sys.cpu.regs.read(10), 0u);        // a0 cleared
        PASS();
    }
    {
        TEST("cm.mvsa01 / cm.mva01s move a0-a1 atomically");
        auto sys = make_sys();
        sys.cpu.regs.write(10, 0xA0);
        sys.cpu.regs.write(11, 0xA1);
        sys.cpu.pc = 0x40;
        // cm.mvsa01 s0, s2: s0 = a0, s2 = a1
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_mvsa01(0, 2));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0xA0u);
        CHECK_EQ(sys.cpu.regs.read(18), 0xA1u);
        // cm.mva01s s1, s3: a0 = s1, a1 = s3
        sys.cpu.regs.write(9, 0xB0);
        sys.cpu.regs.write(19, 0xB1);
        r = sys.cpu.step(sys.memory, zcmp::encode::cm_mva01s(1, 3));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(10), 0xB0u);
        CHECK_EQ(sys.cpu.regs.read(11), 0xB1u);
        // sreg mapping: 0->s0 (x8), 1->s1 (x9), 2-7->s2-s7 (x18-x23)
        CHECK_EQ(zcmp::sreg_to_xreg(0), 8);
        CHECK_EQ(zcmp::sreg_to_xreg(1), 9);
        CHECK_EQ(zcmp::sreg_to_xreg(2), 18);
        CHECK_EQ(zcmp::sreg_to_xreg(7), 23);
        PASS();
    }
    {
        TEST("Zcmp reserved encodings decode as ILLEGAL");
        zcmp::Decoder dec;
        // rlist 0-3 reserved for all four push/pop slots
        for (uint8_t rlist = 0; rlist < 4; rlist++) {
            CHECK(dec.decode(zcmp::encode::cm_push(rlist, 0)).type == zcmp::InstrType::ILLEGAL);
            CHECK(dec.decode(zcmp::encode::cm_pop(rlist, 0)).type == zcmp::InstrType::ILLEGAL);
            CHECK(dec.decode(zcmp::encode::cm_popretz(rlist, 0)).type == zcmp::InstrType::ILLEGAL);
            CHECK(dec.decode(zcmp::encode::cm_popret(rlist, 0)).type == zcmp::InstrType::ILLEGAL);
        }
        // cm.mvsa01 with r1s' == r2s' is reserved; cm.mva01s allows it
        CHECK(dec.decode(zcmp::encode::cm_mvsa01(3, 3)).type == zcmp::InstrType::ILLEGAL);
        CHECK(dec.decode(zcmp::encode::cm_mva01s(3, 3)).type == zcmp::InstrType::CM_MVA01S);
        // Unallocated slots: 12..8 = 11001, and 12..10 = 011 with 6..5 = 00
        CHECK(dec.decode(static_cast<uint16_t>(
                  (0b101u << 13) | (0b11001u << 8) | 0xFEu)).type ==
              zcmp::InstrType::ILLEGAL);
        CHECK(dec.decode(static_cast<uint16_t>(
                  (0b101u << 13) | (0b011u << 10) | (0b00u << 5) | 0x92u)).type ==
              zcmp::InstrType::ILLEGAL);
        PASS();
    }
    {
        TEST("cm.push store fault: sp not committed, mepc = pc, mtval = address");
        auto sys = make_sys(4096);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200);
        sys.cpu.regs.write(2, 0x10);     // sp too small for 13 registers
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_push(15, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::STORE_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0xFFFFFFFCu);   // first faulting store address
        CHECK_EQ(sys.cpu.regs.read(2), 0x10u); // sp NOT adjusted
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 0x40u);
        PASS();
    }
    {
        TEST("cm.pop load fault: sp not committed, mtval = faulting address");
        auto sys = make_sys(4096);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200);
        sys.cpu.regs.write(2, 0xFC0);    // sp + adj - 4 lands outside memory
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_pop(15, 3));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0xFC0u + 112u - 4u);
        CHECK_EQ(sys.cpu.regs.read(2), 0xFC0u);
        PASS();
    }
    {
        TEST("cm.push with misaligned sp traps cause 6, sp unchanged");
        auto sys = make_sys(4096);
        sys.cpu.regs.write(2, 0x102);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_push(4, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::STORE_ADDR_MISALIGNED);
        CHECK_EQ(r.trap_value, 0xFEu);
        CHECK_EQ(sys.cpu.regs.read(2), 0x102u);
        PASS();
    }
    {
        TEST("Zcmp disabled: cm.push traps as illegal (mtval = parcel)");
        CPUConfig cfg; cfg.enable_zcmp = false;
        auto sys = make_sys(64 * 1024, cfg);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_push(15, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(r.trap_value, (uint32_t)zcmp::encode::cm_push(15, 0));
        PASS();
    }
    
    // ---- Zcmt -----------------------------------------------------------
    
    {
        TEST("Zcmt golden encodings and decode");
        zcmt::Decoder dec;
        CHECK_EQ(zcmt::encode::cm_jt(0), 0xA002u);
        CHECK_EQ(zcmt::encode::cm_jt(31), 0xA07Eu);
        CHECK_EQ(zcmt::encode::cm_jalt(32), 0xA082u);
        CHECK_EQ(zcmt::encode::cm_jalt(255), 0xA3FEu);
        auto d = dec.decode(0xA002);
        CHECK(d.type == zcmt::InstrType::CM_JT);
        CHECK_EQ(d.index, 0);
        d = dec.decode(0xA082);
        CHECK(d.type == zcmt::InstrType::CM_JALT);
        CHECK_EQ(d.index, 32);
        PASS();
    }
    {
        TEST("cm.jt / cm.jalt jump through the table; cm.jalt links ra");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::JVT, 0x1000);
        sys.memory.write32(0x1000 + 5 * 4, 0x2001);   // entry 5 -> 0x2000
        sys.memory.write32(0x1000 + 40 * 4, 0x3003);  // entry 40 -> 0x3002
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmt::encode::cm_jt(5));
        CHECK(!r.trap);
        CHECK(r.branch_taken);
        CHECK_EQ(r.next_pc, 0x2000u);                 // bit 0 cleared
        CHECK_EQ(sys.cpu.regs.read(1), 0u);           // no link
        sys.cpu.pc = 0x40;
        r = sys.cpu.step(sys.memory, zcmt::encode::cm_jalt(40));
        CHECK(!r.trap);
        CHECK_EQ(r.next_pc, 0x3002u);
        CHECK_EQ(sys.cpu.regs.read(1), 0x42u);        // ra = pc + 2
        PASS();
    }
    {
        TEST("Table fetch fault: cause 1, mtval = table address, mepc = pc");
        auto sys = make_sys(4096);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200);
        sys.cpu.csrs.write(zicsr::csr_addr::JVT, 0x1000);  // outside memory
        sys.cpu.regs.write(1, 0x55);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmt::encode::cm_jalt(7));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::INSTR_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0x1000u + 7u * 4u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 0x40u);
        CHECK_EQ(sys.cpu.regs.read(1), 0x55u);   // link NOT written on fault
        PASS();
    }
    {
        TEST("jvt CSR: reset 0, base RW, mode WARL hardwired to 0");
        auto sys = make_sys();
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::JVT), 0u);
        sys.cpu.pc = 0x40;
        // csrrw x5, jvt, x6 with x6 = 0xFFFFFFFF -> base kept, mode = 0
        sys.cpu.regs.write(6, 0xFFFFFFFF);
        auto r = sys.cpu.step(sys.memory,
                              zicsr::encode::csrrw(5, zicsr::csr_addr::JVT, 6));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(5), 0u);            // old value
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::JVT), 0xFFFFFFC0u);
        // Write mode bits only -> reads back 0 (only jump table mode exists)
        sys.cpu.regs.write(6, 0x3F);
        r = sys.cpu.step(sys.memory,
                         zicsr::encode::csrrw(0, zicsr::csr_addr::JVT, 6));
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::JVT), 0u);
        PASS();
    }
    {
        TEST("Zcmt disabled: cm.jt illegal and jvt CSR does not exist");
        CPUConfig cfg; cfg.enable_zcmt = false;
        auto sys = make_sys(64 * 1024, cfg);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmt::encode::cm_jt(1));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(r.trap_value, (uint32_t)zcmt::encode::cm_jt(1));
        r = sys.cpu.step(sys.memory,
                         zicsr::encode::csrrs(5, zicsr::csr_addr::JVT, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        PASS();
    }
    
    // ---- Cross-cutting ---------------------------------------------------
    
    {
        TEST("OpcodeClassifier covers Zcb / Zcmp / Zcmt exactly");
        OpcodeClassifier cl;
        CHECK(cl.opcode_is_zcb(0x9C61));        // c.zext.b x8
        CHECK(cl.opcode_is_zcb(0x8024));        // c.lbu x9, 2(x8)
        CHECK(cl.opcode_is_zcmp(0xB8FA));       // cm.push {ra,s0-s11},-96
        CHECK(cl.opcode_is_zcmp(zcmp::encode::cm_mva01s(1, 2)));
        CHECK(cl.opcode_is_zcmt(0xA002));       // cm.jt 0
        CHECK(cl.opcode_is_zcmt(0xA3FE));       // cm.jalt 255
        // No cross-claims; base C does not claim the new encodings
        CHECK(!cl.opcode_is_rv32c(0x9C61));
        CHECK(!cl.opcode_is_rv32c(0xB8FA));
        CHECK(!cl.opcode_is_rv32c(0xA002));
        CHECK(!cl.opcode_is_zcb(0x0001));       // c.nop
        CHECK(!cl.opcode_is_zcmp(0x0001));
        CHECK(!cl.opcode_is_zcmt(0x0001));
        CHECK(cl.opcode_is_rv32c(0x0001));
        // Reserved sub-encodings classify false everywhere
        CHECK(!cl.opcode_is_zcb((0b100u << 13) | (0b111u << 10) |
                                (0b11u << 5) | (0b110u << 2) | 0x01u));
        CHECK(!cl.opcode_is_zcmp(zcmp::encode::cm_push(2, 0)));
        PASS();
    }
    {
        TEST("disasm() renders the new compressed mnemonics");
        auto sys = make_sys();
        sys.memory.write16(0x100, 0x9C61);
        CHECK(sys.disasm(0x100) == "c.zext.b s0");
        sys.memory.write16(0x100, 0xB8FA);
        CHECK(sys.disasm(0x100) == "cm.push {ra, s0-s11}, -96");
        sys.memory.write16(0x100, 0xA002);
        CHECK(sys.disasm(0x100) == "cm.jt 0");
        PASS();
    }
}

// ============================================================================
// I. Zicsr behavior
// ============================================================================

static void test_zicsr() {
    printf("I. Zicsr\n");
    
    {
        TEST("Unimplemented CSRs trap (0x7C0, sscratch); time is an alias of mcycle");
        auto sys = make_sys();
        auto csrr = [](uint16_t csr, uint8_t rd) {
            return (uint32_t(csr) << 20) | (2u << 12) | (uint32_t(rd) << 7) | 0x73u;
        };
        sys.memory.write32(0, csrr(0x7C0, 1));
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK_EQ(r.trap_value, csrr(0x7C0, 1));

        sys.cpu.pc = 4;
        sys.memory.write32(4, csrr(0x140, 1));            // sscratch (S-mode)
        CHECK(sys.step().trap);
        sys.cpu.pc = 8;
        sys.memory.write32(8, csrr(0xC01, 1));            // time is now an alias
        auto mcycle_before = sys.cpu.csrs.read(zicsr::csr_addr::MCYCLE);
        CHECK(!sys.step().trap);
        CHECK_EQ(sys.cpu.regs.read(1), mcycle_before);
        PASS();
    }
    {
        TEST("mepc WARL: bit 0 cleared (C on), bits 1:0 cleared (C off)");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MEPC, 0x1003);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 0x1002u);
        
        CPUConfig cfg; cfg.enable_c_extension = false;
        auto sys2 = make_sys(4096, cfg);
        sys2.cpu.csrs.write(zicsr::csr_addr::MEPC, 0x1003);
        CHECK_EQ(sys2.cpu.csrs.read(zicsr::csr_addr::MEPC), 0x1000u);
        PASS();
    }
    {
        TEST("misa ignores writes; mtvec legalizes reserved modes");
        auto sys = make_sys();
        uint32_t misa = sys.cpu.csrs.read(zicsr::csr_addr::MISA);
        sys.cpu.csrs.write(zicsr::csr_addr::MISA, 0xDEADBEEF);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MISA), misa);
        
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x1000 | 3); // reserved mode
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MTVEC), 0x1000u);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x1000 | 1); // vectored OK
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MTVEC), 0x1001u);
        PASS();
    }
    {
        TEST("mstatus WARL: MIE/MPIE/FS writable; MPP=11 hardwired; SD tracks FS==11");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 0xFFFFFFFF);
        uint32_t ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ(ms, (1u << 3) | (1u << 7) | (3u << 11) | (3u << 13) | (1u << 31));
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 0);
        ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ(ms, (3u << 11));  // only MPP=11 hardwired; FS=00 clears SD
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 2u << 13); // FS = Clean
        ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ(ms, (3u << 11) | (2u << 13)); // SD remains 0
        PASS();
    }
    {
        TEST("fflags/frm are aliases of fcsr");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::FCSR, 0xFF);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0x1Fu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FRM), 0x7u);
        sys.cpu.csrs.write(zicsr::csr_addr::FRM, 0b010);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FCSR), (0b010u << 5) | 0x1F);
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FCSR), 0b010u << 5);
        PASS();
    }
    {
        TEST("CSRRW with rd = x0 performs no CSR read (side-effect check)");
        zicsr::CSRFile csrs;
        int reads = 0;
        csrs.set_read_callback([&](uint16_t addr) -> uint32_t {
            reads++;
            return csrs.get(addr);
        });
        zicsr::Decoder dec;
        zicsr::Executor ex;
        RegFile regs;
        regs.write(5, 0x123);
        // csrrw x0, mscratch, x5
        uint32_t instr = (0x340u << 20) | (5u << 15) | (1u << 12) | (0u << 7) | 0x73u;
        auto r = ex.execute(dec.decode(instr), regs, csrs);
        CHECK(r.valid);
        CHECK_EQ(reads, 0);
        CHECK(!r.csr_read);
        CHECK_EQ(csrs.get(zicsr::csr_addr::MSCRATCH), 0x123u);
        // csrrw x1, mscratch, x5 DOES read
        instr = (0x340u << 20) | (5u << 15) | (1u << 12) | (1u << 7) | 0x73u;
        r = ex.execute(dec.decode(instr), regs, csrs);
        CHECK_EQ(reads, 1);
        PASS();
    }
    {
        TEST("Read-only CSRs: pure read OK, write attempt traps");
        auto sys = make_sys();
        // csrrs x1, mhartid, x0 (pure read)
        uint32_t rd_ok = (0xF14u << 20) | (0u << 15) | (2u << 12) | (1u << 7) | 0x73u;
        sys.memory.write32(0, rd_ok);
        CHECK(!sys.step().trap);
        // csrrs x1, mhartid, x2 (write attempt)
        uint32_t wr_bad = (0xF14u << 20) | (2u << 15) | (2u << 12) | (1u << 7) | 0x73u;
        sys.memory.write32(4, wr_bad);
        CHECK(sys.step().trap);
        PASS();
    }
    {
        TEST("cycle/instret are read-only aliases of mcycle/minstret");
        auto sys = make_sys();
        for (int i = 0; i < 5; i++) sys.memory.write32(i * 4, 0x00000013);
        sys.run(5);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::CYCLE),
                 sys.cpu.csrs.read(zicsr::csr_addr::MCYCLE));
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::INSTRET),
                 sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET));
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET), 5u);
        PASS();
    }
    {
        TEST("minstret does not count trapped instructions; mcycle does");
        auto sys = make_sys();
        sys.memory.write32(0, 0x00000013);                // nop (retires)
        sys.memory.write32(4, 0xFFFFFFFF);                // illegal (traps)
        sys.step();
        sys.step();
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET), 1u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCYCLE), 2u);
        PASS();
    }
    {
        TEST("Priv-1.12 CSRs exist as WARL zero (mstatush/menvcfg/mconfigptr)");
        auto sys = make_sys();
        auto csrr = [](uint16_t csr, uint8_t rd) {
            return (uint32_t(csr) << 20) | (2u << 12) | (uint32_t(rd) << 7) | 0x73u;
        };
        // Reads succeed and return 0
        sys.memory.write32(0, csrr(0x310, 1));            // mstatush
        sys.memory.write32(4, csrr(0x30A, 1));            // menvcfg
        sys.memory.write32(8, csrr(0x31A, 1));            // menvcfgh
        sys.memory.write32(12, csrr(0xF15, 1));           // mconfigptr
        for (int i = 0; i < 4; i++) CHECK(!sys.step().trap);
        // Writes to the RW ones are legal but ignored (WARL zero)
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUSH, 0xFFFFFFFF);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSTATUSH), 0u);
        sys.cpu.csrs.write(zicsr::csr_addr::MENVCFG, 0xFFFFFFFF);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MENVCFG), 0u);
        // mconfigptr is read-only by address: a write attempt traps
        uint32_t wr = (0xF15u << 20) | (2u << 15) | (1u << 12) | (1u << 7) | 0x73u;
        sys.memory.write32(16, wr);
        CHECK(sys.step().trap);
        PASS();
    }
    {
        TEST("Read callback preserves fflags/frm/cycle aliasing");
        zicsr::CSRFile csrs;
        csrs.write(zicsr::csr_addr::FCSR, 0xFF);
        int calls = 0;
        csrs.set_read_callback([&](uint16_t addr) -> uint32_t {
            calls++;
            return csrs.get(addr);
        });
        CHECK_EQ(csrs.read(zicsr::csr_addr::FFLAGS), 0x1Fu);   // was 0 before fix
        CHECK_EQ(csrs.read(zicsr::csr_addr::FRM), 0x7u);
        CHECK_EQ(csrs.read(zicsr::csr_addr::CYCLE),
                 csrs.read(zicsr::csr_addr::MCYCLE));
        CHECK(calls >= 3);   // callback observed the backing registers
        PASS();
    }
    {
        TEST("allow_misaligned_data toggles between steps without reset()");
        auto sys = make_sys();
        sys.memory.write32(0x100, 0xAABBCCDD);
        sys.memory.write32(0x104, 0x11223344);
        sys.cpu.regs.write(2, 0x101);
        sys.memory.write32(0, 0x00012283);                // lw x5, 0(x2)
        CHECK(sys.step().trap);                            // default: traps
        sys.cpu.config.allow_misaligned_data = true;       // toggle live
        sys.cpu.pc = 0;
        auto r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.regs.read(5), 0x44AABBCCu);
        PASS();
    }
    {
        TEST("Zicsr opgen produces trap-free stimulus on the model");
        auto sys = make_sys();
        zicsr::opgen::OpcodeGenerator gen(1234);
        for (int i = 0; i < 3000; i++) {
            // Keep mstatus.FS != Off so random mstatus writes don't disable FP CSRs.
            uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
            if ((ms & zicsr::CSRFile::MSTATUS_FS) == 0)
                sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS, ms | (1u << 13));
            uint32_t op = gen.generate_random();
            sys.cpu.pc = 0;
            sys.memory.write32(0, op);
            auto r = sys.step();
            if (r.trap) {
                printf("FAIL\n        trap on generated %08X (%s)\n",
                       op, r.mnemonic.c_str());
                g_failures++;
                return;
            }
        }
        PASS();
    }
    {
        TEST("Explicit CSRW to minstret/mcycle does not double-increment");
        auto sys = make_sys();
        sys.cpu.regs.write(1, 100);
        sys.cpu.regs.write(2, 500);
        sys.memory.write32(0, zicsr::encode::csrw(zicsr::csr_addr::MINSTRET, 1));
        sys.memory.write32(4, zicsr::encode::csrr(3, zicsr::csr_addr::MINSTRET));
        sys.memory.write32(8, zicsr::encode::csrw(zicsr::csr_addr::MCYCLE, 2));
        sys.step();
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET), 100u);
        sys.step();
        CHECK_EQ(sys.cpu.regs.read(3), 100u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET), 101u); // read-only CSRRS increments
        sys.step();
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCYCLE), 500u);
        PASS();
    }
    {
        TEST("CSRFile::get() resolves aliases; write_callback ignores reset/traps");
        CPUConfig cfg;
        cfg.enable_s_mode = true;
        cfg.enable_u_mode = true;
        auto sys = make_sys(4096, cfg);
        int wr_calls = 0;
        sys.cpu.csrs.set_write_callback([&](uint16_t, uint32_t) { wr_calls++; });
        sys.cpu.reset();
        CHECK_EQ(wr_calls, 0);   // reset must not fire write_callback

        // Trigger a synchronous trap (ECALL): trap CSR updates bypass write_callback
        sys.memory.write32(0, 0x00000073u);
        sys.step();
        CHECK_EQ(wr_calls, 0);

        // get() resolves aliases (sstatus, fflags, frm, cycle, sie, sip)
        sys.cpu.csrs.write(zicsr::csr_addr::FCSR, 0xA5u);
        CHECK_EQ(sys.cpu.csrs.get(zicsr::csr_addr::FFLAGS), 0x05u);
        CHECK_EQ(sys.cpu.csrs.get(zicsr::csr_addr::FRM), 0x05u);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS,
                           zicsr::CSRFile::MSTATUS_SIE | zicsr::CSRFile::MSTATUS_FS);
        CHECK_EQ(sys.cpu.csrs.get(zicsr::csr_addr::SSTATUS),
                 zicsr::CSRFile::MSTATUS_SIE | zicsr::CSRFile::MSTATUS_FS |
                 zicsr::CSRFile::MSTATUS_SD);
        CHECK_EQ(sys.cpu.csrs.get(zicsr::csr_addr::CYCLE),
                 sys.cpu.csrs.get(zicsr::csr_addr::MCYCLE));

        // csr_name covers Priv-1.12 CSRs
        CHECK(zicsr::csr_name(zicsr::csr_addr::MSTATUSH) == "mstatush");
        CHECK(zicsr::csr_name(zicsr::csr_addr::MENVCFG) == "menvcfg");
        CHECK(zicsr::csr_name(zicsr::csr_addr::MENVCFGH) == "menvcfgh");
        CHECK(zicsr::csr_name(zicsr::csr_addr::MCONFIGPTR) == "mconfigptr");
        CHECK(zicsr::csr_name(zicsr::csr_addr::SENVCFG) == "senvcfg");
        PASS();
    }
    {
        TEST("Config prerequisites: C=false hides jvt; S=true implies U=true");
        {
            CPUConfig cfg;
            cfg.enable_c_extension = false; // enable_zcmt left true by default
            auto sys = make_sys(4096, cfg);
            CHECK(!sys.cpu.csrs.exists(zicsr::csr_addr::JVT));
            // Misaligned PC fetch raises INSTR_ADDR_MISALIGNED
            sys.cpu.pc = 2;
            auto r = sys.step();
            CHECK(r.trap);
            CHECK_EQ(r.trap_cause, exception::INSTR_ADDR_MISALIGNED);
            CHECK_EQ(r.trap_value, 2u);
        }
        {
            CPUConfig cfg;
            cfg.enable_s_mode = true;
            cfg.enable_u_mode = false;
            auto sys = make_sys(4096, cfg);
            CHECK(sys.cpu.csrs.has_u_mode());
            CHECK(sys.cpu.csrs.read(zicsr::csr_addr::MISA) & (1u << 20)); // U bit set
        }
        PASS();
    }
}

// ============================================================================
// J. Traps, MRET, interrupts
// ============================================================================

static void test_traps_interrupts() {
    printf("J. Traps, MRET, interrupts\n");
    
    {
        TEST("ECALL -> handler -> MRET round trip with MIE save/restore");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x100);
        // enable interrupts so MIE save/restore is observable
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        sys.memory.write32(0, 0x00000013);                // nop
        sys.memory.write32(4, 0x00000073);                // ecall
        sys.memory.write32(8, 0x00100093);                // addi x1, x0, 1
        // handler at 0x100: mepc += 4; mret
        sys.memory.write32(0x100, (0x341u << 20) | (2u << 12) | (5u << 7) | 0x73); // csrrs x5, mepc, x0
        sys.memory.write32(0x104, 0x00428293);            // addi x5, x5, 4
        sys.memory.write32(0x108, (0x341u << 20) | (5u << 15) | (1u << 12) | 0x73); // csrrw x0, mepc, x5
        sys.memory.write32(0x10C, 0x30200073);            // mret
        
        sys.step();                                        // nop
        auto r = sys.step();                               // ecall
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ECALL_FROM_M);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 4u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MTVAL), 0u);
        CHECK_EQ(sys.cpu.pc, 0x100u);
        // MIE cleared, MPIE = old MIE
        uint32_t ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK_EQ(ms & zicsr::CSRFile::MSTATUS_MIE, 0u);
        CHECK(ms & zicsr::CSRFile::MSTATUS_MPIE);
        
        sys.run(4);                                        // handler + mret
        CHECK_EQ(sys.cpu.pc, 8u);
        ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK(ms & zicsr::CSRFile::MSTATUS_MIE);           // restored
        sys.step();
        CHECK_EQ(sys.cpu.regs.read(1), 1u);                // resumed correctly
        PASS();
    }
    {
        TEST("Interrupt gating: needs mstatus.MIE and mie bit");
        auto sys = make_sys();
        sys.memory.write32(0, 0x00000013);
        sys.cpu.set_timer_interrupt(true);
        auto r = sys.step();                               // MIE off -> no irq
        CHECK(!r.interrupt);
        
        sys.cpu.pc = 0;
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        r = sys.step();                                    // mie.MTIE off
        CHECK(!r.interrupt);
        
        sys.cpu.pc = 0;
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(r.trap_cause, 0x80000007u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 0u);
        PASS();
    }
    {
        TEST("Vectored mtvec: interrupt to base + 4*code, exception to base");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200 | 1);   // vectored
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        sys.cpu.set_timer_interrupt(true);
        auto r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(sys.cpu.pc, 0x200u + 4 * 7);
        
        sys.cpu.set_timer_interrupt(false);
        sys.cpu.pc = 0;
        sys.memory.write32(0, 0xFFFFFFFF);                 // illegal
        r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(sys.cpu.pc, 0x200u);                      // BASE, not vectored
        PASS();
    }
    {
        TEST("Interrupt priority: MEI > MSI > MTI");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MASK);
        sys.cpu.set_timer_interrupt(true);
        sys.cpu.set_software_interrupt(true);
        sys.cpu.set_external_interrupt(true);
        auto r = sys.step();
        CHECK_EQ(r.trap_cause, 0x8000000Bu);               // MEI (11)
        sys.cpu.set_external_interrupt(false);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        r = sys.step();
        CHECK_EQ(r.trap_cause, 0x80000003u);               // MSI (3)
        PASS();
    }
    {
        TEST("Interrupt does not increment minstret (no retirement)");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        sys.cpu.set_timer_interrupt(true);
        auto r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCYCLE), 1u);
        PASS();
    }
    {
        TEST("mip.MSIP/MTIP/MEIP are read-only in mip; driven via interrupt lines");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, 0xFFFFFFFF);
        // Without S-mode, no mip bits are software-writable via CSR write (priv 1.12 §3.1.9).
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), 0u);
        sys.cpu.set_software_interrupt(true);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), zicsr::CSRFile::MI_MSI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, 0); // cannot clear MSIP via CSR write
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), zicsr::CSRFile::MI_MSI);
        sys.cpu.set_software_interrupt(false);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), 0u);
        PASS();
    }
    {
        TEST("mip SSIP/STIP/SEIP M-writable with S; SEIP ORs ext pin & sw bit");
        CPUConfig cfg;
        cfg.enable_s_mode = true;
        cfg.enable_u_mode = true;
        auto sys = make_sys(4096, cfg);
        // Priv 1.12 §3.1.9: SSIP/STIP/SEIP are M-writable in mip; MSIP/MTIP/MEIP RO.
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, 0xFFFFFFFFu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP),
                 zicsr::CSRFile::MI_SSI | zicsr::CSRFile::MI_STI |
                 zicsr::CSRFile::MI_SEI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, 0);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), 0u);

        // SEIP logical-OR semantics: external pin and software bit are independent
        sys.cpu.set_supervisor_external_interrupt(true);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), zicsr::CSRFile::MI_SEI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, 0); // clearing sw bit must NOT clear ext pin
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), zicsr::CSRFile::MI_SEI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, zicsr::CSRFile::MI_SEI); // also set sw bit
        sys.cpu.set_supervisor_external_interrupt(false); // dropping ext pin preserves sw bit
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), zicsr::CSRFile::MI_SEI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIP, 0);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), 0u);

        // Delegate all S interrupts; a sip write of SSI|STI|SEI must only
        // set SSIP (STIP/SEIP are read-only in the S-mode view of mip).
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG,
                           zicsr::CSRFile::MI_SSI | zicsr::CSRFile::MI_STI |
                           zicsr::CSRFile::MI_SEI);
        sys.cpu.csrs.write(zicsr::csr_addr::SIP,
                           zicsr::CSRFile::MI_SSI | zicsr::CSRFile::MI_STI |
                           zicsr::CSRFile::MI_SEI);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIP), zicsr::CSRFile::MI_SSI);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SIP), zicsr::CSRFile::MI_SSI);
        // The CPU input lines still drive the same mip bits via the backdoor.
        sys.cpu.set_supervisor_timer_interrupt(true);
        CHECK(sys.cpu.csrs.read(zicsr::csr_addr::MIP) & zicsr::CSRFile::MI_STI);
        PASS();
    }
}

// ============================================================================
// K. Cross-extension program + opgen round trips
// ============================================================================

static void test_integration() {
    printf("K. Integration\n");
    
    {
        TEST("Mixed-extension program runs to ECALL with expected state");
        auto sys = make_sys();
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800);
        uint32_t p = 0;
        auto emit32 = [&](uint32_t w) { sys.memory.write32(p, w); p += 4; };
        auto emit16 = [&](uint16_t h) { sys.memory.write16(p, h); p += 2; };
        
        emit32(0x00500093);                                // addi x1, x0, 5
        emit32(0x00300113);                                // addi x2, x0, 3
        emit32(0x022081B3);                                // mul x3, x1, x2      (15)
        emit32(zba::encode::sh1add(4, 3, 1));              // x4 = 15*2+5 = 35
        emit32(zbb::encode::rori(5, 4, 1));                // x5 = ror(35,1)
        emit32(zicond::encode::czero_nez(6, 4, 2));        // x2!=0 -> x6 = 0
        emit32(0x10000393);                                // addi x7, x0, 0x100
        // amoadd.w x8, x4, (x7): 00000 00 rs2=4 rs1=7 010 rd=8 0101111
        emit32((0x00u << 27) | (4u << 20) | (7u << 15) | (2u << 12) | (8u << 7) | 0x2F);
        emit32(rv32f::encode::fcvt_s_w(1, 1));             // f1 = (float)x1
        emit32(rv32f::encode::fadd_s(2, 1, 1));            // f2 = 2*f1
        emit32(rv32f::encode::fcvt_w_s(9, 2));             // x9 = int(f2)
        emit16(0x0505);                                    // c.addi x10, 1
        emit16(0x0001);                                    // c.nop
        emit32(0x0000100F);                                // fence.i
        emit32((0x340u << 20) | (9u << 15) | (1u << 12) | 0x73); // csrrw x0, mscratch, x9
        emit32(0x00000073);                                // ecall
        
        sys.memory.write32(0x100, 7);                      // AMO target
        uint64_t executed = sys.run(100, /*stop_on_trap=*/true);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCAUSE),
                 exception::ECALL_FROM_M);
        CHECK(executed <= 20);
        CHECK_EQ(sys.cpu.regs.read(3), 15u);
        CHECK_EQ(sys.cpu.regs.read(4), 35u);
        CHECK_EQ(sys.cpu.regs.read(5), (35u >> 1) | (35u << 31));
        CHECK_EQ(sys.cpu.regs.read(6), 0u);
        CHECK_EQ(sys.cpu.regs.read(8), 7u);                // old AMO value
        CHECK_EQ(sys.memory.read32(0x100), 42u);           // 7 + 35
        CHECK_EQ(sys.cpu.regs.read(9), 10u);               // 2 * 5
        CHECK_EQ(sys.cpu.regs.read(10), 1u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSCRATCH), 10u);
        PASS();
    }
    {
        TEST("Opgen round trips decode as valid in their own modules");
        {
            rv32i::opgen::OpcodeGenerator g(1); rv32i::Decoder d;
            for (int i = 0; i < 5000; i++) {
                uint32_t op = g.generate_random();
                // FENCE.I now belongs to Zifencei
                zifencei::Decoder zd;
                bool ok = (d.decode(op).type != rv32i::InstrType::ILLEGAL) ||
                          zd.is_zifencei_instruction(op);
                if (!ok) { printf("FAIL\n        i opgen %08X\n", op); g_failures++; return; }
            }
        }
        {
            rv32m::opgen::OpcodeGenerator g(2); rv32m::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != rv32m::InstrType::ILLEGAL);
        }
        {
            rv32a::opgen::OpcodeGenerator g(3); rv32a::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != rv32a::InstrType::ILLEGAL);
        }
        {
            rv32c::opgen::OpcodeGenerator g(4); rv32c::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != rv32c::InstrType::ILLEGAL);
        }
        {
            rv32f::opgen::OpcodeGenerator g(5); rv32f::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != rv32f::InstrType::ILLEGAL);
        }
        {
            zba::opgen::OpcodeGenerator g(6); zba::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != zba::InstrType::ILLEGAL);
        }
        {
            zbb::opgen::OpcodeGenerator g(7); zbb::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != zbb::InstrType::ILLEGAL);
        }
        {
            zbs::opgen::OpcodeGenerator g(8); zbs::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != zbs::InstrType::ILLEGAL);
        }
        {
            zicond::opgen::OpcodeGenerator g(9); zicond::Decoder d;
            for (int i = 0; i < 5000; i++)
                CHECK(d.decode(g.generate_random()).type != zicond::InstrType::ILLEGAL);
        }
        {
            zifencei::opgen::OpcodeGenerator g(10); zifencei::Decoder d;
            for (int i = 0; i < 2000; i++)
                CHECK(d.decode(g.generate_random()).type != zifencei::InstrType::ILLEGAL);
        }
        PASS();
    }
    {
        TEST("c.j / c.jal opgen reaches the full offset range incl. -2048");
        rv32c::opgen::RNG rng(11);
        rv32c::Decoder d;
        int32_t min_seen = 0, max_seen = 0;
        for (int i = 0; i < 20000; i++) {
            uint16_t op = rv32c::opgen::gen_c_j(rng);
            auto dec = d.decode(op);
            CHECK(dec.type == rv32c::InstrType::C_J);
            min_seen = std::min(min_seen, dec.imm);
            max_seen = std::max(max_seen, dec.imm);
        }
        CHECK_EQ(min_seen, -2048);
        CHECK_EQ(max_seen, 2046);
        PASS();
    }
    {
        TEST("Random F opgen stimulus executes trap-free on the CPU");
        auto sys = make_sys();
        rv32f::opgen::OpcodeGenerator gen(77);
        for (int i = 0; i < 3000; i++) {
            uint32_t op = gen.generate_random();
            sys.cpu.pc = 0;
            // Re-anchor base registers each iteration so random offsets stay
            // in range (executed instructions overwrite integer registers)
            for (int r = 1; r < 32; r++) sys.cpu.regs.write(r, 0x8000);
            sys.memory.write32(0, op);
            auto res = sys.cpu.step(sys.memory);
            if (res.trap) {
                // Misaligned FLW/FSW from random offsets are expected and
                // architecturally correct; x0-based FLW/FSW with a negative
                // offset correctly access-fault outside the test memory
                // (rs1 = x0 is never re-anchored). Anything else is a bug.
                bool mem_trap = res.trap_cause == exception::LOAD_ADDR_MISALIGNED ||
                                res.trap_cause == exception::STORE_ADDR_MISALIGNED;
                bool x0_access_fault =
                    (res.trap_cause == exception::LOAD_ACCESS_FAULT ||
                     res.trap_cause == exception::STORE_ACCESS_FAULT) &&
                    ((op >> 15) & 0x1F) == 0;
                if (!mem_trap && !x0_access_fault) {
                    printf("FAIL\n        F trap cause %u on %08X (%s)\n",
                           res.trap_cause, op, res.mnemonic.c_str());
                    g_failures++;
                    return;
                }
                sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0);  // stay at 0
            }
        }
        PASS();
    }
    {
        TEST("Disassembler covers every extension");
        auto sys = make_sys();
        sys.memory.write32(0, zicond::encode::czero_eqz(1, 2, 3));
        CHECK(sys.disasm(0).find("czero.eqz") != std::string::npos);
        sys.memory.write32(0, rv32f::encode::fmadd_s(1, 2, 3, 4));
        CHECK(sys.disasm(0).find("fmadd.s") != std::string::npos);
        sys.memory.write32(0, 0x30200073);
        CHECK(sys.disasm(0) == "mret");
        sys.memory.write16(0, 0x6002);
        CHECK(sys.disasm(0).find("c.flwsp") != std::string::npos);
        sys.memory.write32(0, 0x0000100F);
        CHECK(sys.disasm(0).find("fence.i") != std::string::npos);
        PASS();
    }
}

// ============================================================================
// L. Supervisor / User mode support
// ============================================================================

static void enter_mode(System& sys, PrivilegeLevel target, uint32_t target_pc) {
    sys.memory.write32(sys.cpu.pc, 0x30200073u);                    // mret
    sys.cpu.csrs.write(zicsr::csr_addr::MEPC, target_pc);
    uint32_t mstatus = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
    mstatus &= ~(zicsr::CSRFile::MSTATUS_MPP | zicsr::CSRFile::MSTATUS_MPRV);
    uint32_t mpp = (target == PrivilegeLevel::USER) ? 0u :
                   (target == PrivilegeLevel::SUPERVISOR) ? 1u : 3u;
    mstatus |= (mpp << 11) | zicsr::CSRFile::MSTATUS_MPIE;
    sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS, mstatus);
    auto r = sys.step();
    CHECK(!r.trap && !r.interrupt);
    CHECK_EQ(sys.cpu.csrs.get_privilege(), target);
    CHECK_EQ(sys.cpu.pc, target_pc);
}

static void test_supervisor_user_mode() {
    printf("L. Supervisor / User mode\n");

    CPUConfig su_cfg;
    su_cfg.enable_s_mode = true;
    su_cfg.enable_u_mode = true;

    {
        TEST("mstatus S/U fields are present and WARL-legalized");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 0xFFFFFFFFu);
        uint32_t ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK(ms & zicsr::CSRFile::MSTATUS_SIE);
        CHECK(ms & zicsr::CSRFile::MSTATUS_SPIE);
        CHECK(ms & zicsr::CSRFile::MSTATUS_SPP);
        CHECK(ms & zicsr::CSRFile::MSTATUS_MPRV);
        CHECK(ms & zicsr::CSRFile::MSTATUS_SUM);
        CHECK(ms & zicsr::CSRFile::MSTATUS_MXR);
        CHECK(ms & zicsr::CSRFile::MSTATUS_TVM);
        CHECK(ms & zicsr::CSRFile::MSTATUS_TW);
        CHECK(ms & zicsr::CSRFile::MSTATUS_TSR);
        CHECK_EQ(ms & zicsr::CSRFile::MSTATUS_MPP, zicsr::CSRFile::MSTATUS_MPP);
        CHECK_EQ(ms & zicsr::CSRFile::MSTATUS_FS, zicsr::CSRFile::MSTATUS_FS);
        PASS();
    }

    {
        TEST("S/U CSR existence and MISA S/U bits");
        auto sys = make_sys(4096, su_cfg);
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SSTATUS));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SIE));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::STVEC));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SEPC));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SCAUSE));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::STVAL));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SATP));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::MEDELEG));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::MIDELEG));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::MCOUNTEREN));
        CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SCOUNTEREN));
        uint32_t misa = sys.cpu.csrs.read(zicsr::csr_addr::MISA);
        CHECK(misa & (1u << 18));  // S
        CHECK(misa & (1u << 20));  // U
        PASS();
    }

    {
        TEST("ECALL from U/S/M reports correct cause when not delegated");
        for (auto mode : {PrivilegeLevel::MACHINE,
                          PrivilegeLevel::SUPERVISOR,
                          PrivilegeLevel::USER}) {
            auto sys = make_sys(4096, su_cfg);
            uint32_t handler = 0x800u;
            sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, handler);
            enter_mode(sys, mode, 0x100u);
            sys.memory.write32(0x100u, 0x00000073u);     // ecall
            auto r = sys.step();
            CHECK(r.trap);
            uint32_t expected = (mode == PrivilegeLevel::MACHINE)   ? exception::ECALL_FROM_M :
                                (mode == PrivilegeLevel::SUPERVISOR) ? exception::ECALL_FROM_S :
                                                                          exception::ECALL_FROM_U;
            CHECK_EQ(r.trap_cause, expected);
            // Non-delegated traps land in M mode.
            CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::MACHINE);
            CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCAUSE), expected);
            CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEPC), 0x100u);
            uint32_t mpp = (sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) >> 11) & 3u;
            uint32_t expected_mpp = (mode == PrivilegeLevel::MACHINE) ? 3u :
                                    (mode == PrivilegeLevel::SUPERVISOR) ? 1u : 0u;
            CHECK_EQ(mpp, expected_mpp);
        }
        PASS();
    }

    {
        TEST("Exception delegation: ECALL from U traps to S mode");
        auto sys = make_sys(4096, su_cfg);
        uint32_t m_handler = 0x800u;
        uint32_t s_handler = 0x900u;
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, m_handler);
        sys.cpu.csrs.write(zicsr::csr_addr::STVEC, s_handler);
        // Delegate ECALL-from-U (cause 8) to S mode.
        sys.cpu.csrs.write(zicsr::csr_addr::MEDELEG, 1u << 8);
        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        sys.memory.write32(0x100u, 0x00000073u);     // ecall
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ECALL_FROM_U);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::SUPERVISOR);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SCAUSE), exception::ECALL_FROM_U);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SEPC), 0x100u);
        CHECK_EQ(sys.cpu.pc, s_handler);
        // SPP should be 0 because previous mode was U.
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) & zicsr::CSRFile::MSTATUS_SPP, 0u);
        PASS();
    }

    {
        TEST("MRET returns to S/U and SRET returns to U");
        auto sys = make_sys(4096, su_cfg);
        // Drop to S mode.
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        // Trap from S back to M with ECALL-from-S.
        sys.memory.write32(0x100u, 0x00000073u);     // ecall
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::MACHINE);
        // The ECALL saved MEPC=0x100.  Move it past the ECALL, then MRET
        // back to S.
        sys.cpu.csrs.write(zicsr::csr_addr::MEPC, 0x104u);
        sys.memory.write32(sys.cpu.pc, 0x30200073u); // mret
        r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::SUPERVISOR);
        CHECK_EQ(sys.cpu.pc, 0x104u);
        // SRET back to U.  SPP was 0 because the S->M trap does not save
        // into SPP; the previous SPP was cleared on the M->S transition.
        sys.cpu.csrs.write(zicsr::csr_addr::SEPC, 0x104u);
        sys.memory.write32(sys.cpu.pc, 0x10200073u); // sret
        r = sys.step();
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::USER);
        CHECK_EQ(sys.cpu.pc, 0x104u);
        PASS();
    }

    {
        TEST("SRET illegal in U mode and when mstatus.TSR=1 in S mode");
        auto sys = make_sys(4096, su_cfg);
        // U mode SRET -> illegal
        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        sys.memory.write32(0x100u, 0x10200073u);
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);

        // S mode with TSR=1 -> illegal
        sys.cpu.reset();
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS,
            zicsr::CSRFile::MSTATUS_TSR | zicsr::CSRFile::MSTATUS_SIE);
        sys.memory.write32(0x100u, 0x10200073u);
        r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);

        // S mode with TSR=0 -> allowed (no MMU effect).
        sys.cpu.reset();
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.memory.write32(0x100u, 0x10200073u);
        r = sys.step();
        CHECK(!r.trap);
        PASS();
    }

    {
        TEST("WFI illegal in U mode and when mstatus.TW=1 in S mode");
        auto sys = make_sys(4096, su_cfg);
        // U mode WFI -> illegal
        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        sys.memory.write32(0x100u, 0x10500073u);
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);

        // S mode with TW=1 -> illegal
        sys.cpu.reset();
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_TW);
        sys.memory.write32(0x100u, 0x10500073u);
        r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);

        // S mode with TW=0 -> allowed.
        sys.cpu.reset();
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.memory.write32(0x100u, 0x10500073u);
        r = sys.step();
        CHECK(!r.trap);
        PASS();
    }

    {
        TEST("SFENCE.VMA allowed in M/S; illegal with TVM=1 in S mode");
        auto sys = make_sys(4096, su_cfg);
        // M mode -> allowed
        sys.memory.write32(sys.cpu.pc, 0x12000073u);
        CHECK(!sys.step().trap);

        // S mode, TVM=0 -> allowed
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.memory.write32(0x100u, 0x12000073u);
        auto r = sys.step();
        CHECK(!r.trap);

        // S mode, TVM=1 -> illegal
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_TVM);
        sys.memory.write32(sys.cpu.pc, 0x12000073u);
        r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        PASS();
    }

    {
        TEST("S-mode interrupt delegation and stvec vectored delivery");
        auto sys = make_sys(4096, su_cfg);
        uint32_t s_base = 0x900u;
        sys.cpu.csrs.write(zicsr::csr_addr::STVEC, s_base | 1u); // vectored
        // Delegate supervisor software interrupt to S mode.
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG, zicsr::CSRFile::MI_SSI);
        // Enter S mode with SIE enabled and SSIP pending.
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_SSI);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_SIE);
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.cpu.set_supervisor_software_interrupt(true);
        auto r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::SUPERVISOR);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SCAUSE), exception::S_SOFTWARE_INTERRUPT);
        CHECK_EQ(sys.cpu.pc, s_base + 4 * 1);
        // SPP should be 1 because previous mode was S.
        CHECK(sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) & zicsr::CSRFile::MSTATUS_SPP);
        PASS();
    }

    {
        TEST("sip/sie are subsets visible via mideleg");
        auto sys = make_sys(4096, su_cfg);
        // Delegate SSI and STI to S mode; leave SEI undelegated.
        uint32_t deleg = zicsr::CSRFile::MI_SSI | zicsr::CSRFile::MI_STI;
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG, deleg);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MASK);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SIE), deleg);
        // Write to sie should only affect delegated bits.
        sys.cpu.csrs.write(zicsr::csr_addr::SIE, zicsr::CSRFile::MI_MASK);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIE) & zicsr::CSRFile::MI_MASK,
                 zicsr::CSRFile::MI_MASK);
        // But only the delegated bits appear back in sie.
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SIE), deleg);
        PASS();
    }

    {
        TEST("Counter access from U gated by mcounteren/scounteren");
        uint32_t u_pc = 0x100u;
        uint32_t inst = zicsr::encode::csrr(3, zicsr::csr_addr::CYCLE); // csrr x3, cycle

        // Case 1: mcounteren.cycle = 0 -> trap
        {
            auto sys = make_sys(4096, su_cfg);
            enter_mode(sys, PrivilegeLevel::USER, u_pc);
            sys.memory.write32(u_pc, inst);
            sys.cpu.csrs.write(zicsr::csr_addr::MCOUNTEREN, 0);
            auto r = sys.step();
            CHECK(r.trap);
            CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        }

        // Case 2: mcounteren.cycle = 1 but scounteren.cycle = 0 -> still trap in U
        {
            auto sys = make_sys(4096, su_cfg);
            enter_mode(sys, PrivilegeLevel::USER, u_pc);
            sys.memory.write32(u_pc, inst);
            sys.cpu.csrs.write(zicsr::csr_addr::MCOUNTEREN, 1u);
            sys.cpu.csrs.write(zicsr::csr_addr::SCOUNTEREN, 0);
            auto r = sys.step();
            CHECK(r.trap);
            CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        }

        // Case 3: both enabled -> success
        {
            auto sys = make_sys(4096, su_cfg);
            enter_mode(sys, PrivilegeLevel::USER, u_pc);
            sys.memory.write32(u_pc, inst);
            sys.cpu.csrs.write(zicsr::csr_addr::MCOUNTEREN, 1u);
            sys.cpu.csrs.write(zicsr::csr_addr::SCOUNTEREN, 1u);
            auto r = sys.step();
            CHECK(!r.trap);
        }
        PASS();
    }

    {
        TEST("U-mode counters without S mode are gated by mcounteren alone");
        CPUConfig u_cfg;
        u_cfg.enable_u_mode = true;   // no S mode: scounteren does not exist
        uint32_t inst = zicsr::encode::csrr(3, zicsr::csr_addr::TIME);
        // mcounteren.TM = 0 -> trap
        {
            auto sys = make_sys(4096, u_cfg);
            enter_mode(sys, PrivilegeLevel::USER, 0x100u);
            sys.memory.write32(0x100u, inst);
            sys.cpu.csrs.write(zicsr::csr_addr::MCOUNTEREN, 0);
            auto r = sys.step();
            CHECK(r.trap);
            CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        }
        // mcounteren.TM = 1 -> success (no scounteren to consult)
        {
            auto sys = make_sys(4096, u_cfg);
            enter_mode(sys, PrivilegeLevel::USER, 0x100u);
            sys.memory.write32(0x100u, inst);
            sys.cpu.csrs.write(zicsr::csr_addr::MCOUNTEREN, 2u);
            auto r = sys.step();
            CHECK(!r.trap);
        }
        PASS();
    }

    {
        TEST("Exceptions taken in M mode are never delegated to S");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        sys.cpu.csrs.write(zicsr::csr_addr::STVEC, 0x900u);
        // Delegate breakpoint (cause 3) to S mode, then take it in M mode.
        sys.cpu.csrs.write(zicsr::csr_addr::MEDELEG, 1u << 3);
        sys.memory.write32(sys.cpu.pc, 0x00100073u);   // ebreak (M mode)
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::BREAKPOINT);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::MACHINE);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCAUSE), exception::BREAKPOINT);
        CHECK_EQ(sys.cpu.pc, 0x800u);
        // scause must remain untouched.
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SCAUSE), 0u);
        PASS();
    }

    {
        TEST("medeleg bit 11 (ECALL-from-M) is read-only zero");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MEDELEG, 0xFFFFu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEDELEG) & (1u << 11), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MEDELEG), 0xF7FFu);
        PASS();
    }

    {
        TEST("MRET sets MPP to the least-privileged supported mode");
        auto sys = make_sys(4096, su_cfg);   // U-mode supported
        enter_mode(sys, PrivilegeLevel::MACHINE, 0x100u);
        CHECK_EQ((sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) >> 11) & 3u, 0u); // U

        CPUConfig m_only;                     // M-only: least privileged is M
        auto sys2 = make_sys(4096, m_only);
        sys2.cpu.csrs.write(zicsr::csr_addr::MEPC, 0x100u);
        sys2.cpu.csrs.set(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MPIE);
        sys2.memory.write32(sys2.cpu.pc, 0x30200073u);   // mret
        CHECK(!sys2.step().trap);
        CHECK_EQ((sys2.cpu.csrs.read(zicsr::csr_addr::MSTATUS) >> 11) & 3u, 3u); // M
        PASS();
    }

    {
        TEST("Interrupt priority order: MEI > MSI > MTI and SEI > SSI");
        const uint32_t NOP = 0x00000013u;

        // M-mode priorities (nothing delegated): MEI, MSI, MTI all pending.
        {
            auto sys = make_sys(4096, su_cfg);
            sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
            sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MASK);
            sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
            sys.cpu.set_external_interrupt(true);
            sys.cpu.set_software_interrupt(true);
            sys.cpu.set_timer_interrupt(true);

            const struct { uint32_t cause; int line; } order[] = {
                { 11u, 0 },  // MEI
                { 3u,  1 },  // MSI
                { 7u,  2 },  // MTI
            };
            for (auto& o : order) {
                auto r = sys.step();
                CHECK(r.interrupt);
                CHECK_EQ(r.trap_cause, exception::INTERRUPT_BIT | o.cause);
                // Trap entry cleared MIE; clear the line and re-enable.
                if (o.line == 0) sys.cpu.set_external_interrupt(false);
                if (o.line == 1) sys.cpu.set_software_interrupt(false);
                if (o.line == 2) sys.cpu.set_timer_interrupt(false);
                uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
                sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS,
                                 ms | zicsr::CSRFile::MSTATUS_MIE);
            }
        }

        // S-mode priorities: delegate SEI and SSI, pend both -> SEI first.
        {
            auto sys = make_sys(4096, su_cfg);
            sys.cpu.csrs.write(zicsr::csr_addr::STVEC, 0x900u);
            sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG,
                               zicsr::CSRFile::MI_SEI | zicsr::CSRFile::MI_SSI);
            sys.cpu.csrs.write(zicsr::csr_addr::MIE,
                               zicsr::CSRFile::MI_SEI | zicsr::CSRFile::MI_SSI);
            sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_SIE);
            enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
            sys.cpu.set_supervisor_external_interrupt(true);
            sys.cpu.set_supervisor_software_interrupt(true);

            auto r = sys.step();
            CHECK(r.interrupt);
            CHECK_EQ(r.trap_cause, exception::S_EXTERNAL_INTERRUPT);

            sys.cpu.set_supervisor_external_interrupt(false);
            uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
            sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS,
                             ms | zicsr::CSRFile::MSTATUS_SIE);
            r = sys.step();
            CHECK(r.interrupt);
            CHECK_EQ(r.trap_cause, exception::S_SOFTWARE_INTERRUPT);
        }
        (void)NOP;
        PASS();
    }

    {
        TEST("M-target interrupts beat delegated S-target; mideleg masks M bits");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        sys.cpu.csrs.write(zicsr::csr_addr::STVEC, 0x900u);
        // Priv 1.12 §3.1.8: M-level interrupt bits (MEI/MSI/MTI) are RO-0 in mideleg.
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG, 0xFFFFFFFFu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MIDELEG),
                 zicsr::CSRFile::MI_SSI | zicsr::CSRFile::MI_STI |
                 zicsr::CSRFile::MI_SEI);
        // Delegate SEI (code 9, higher cause priority) to S mode; leave STI
        // (code 5, lower cause priority) M-targeted. Pend both in S mode.
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG, zicsr::CSRFile::MI_SEI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE,
                           zicsr::CSRFile::MI_SEI | zicsr::CSRFile::MI_STI);
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
        sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS,
                         ms | zicsr::CSRFile::MSTATUS_SIE);
        sys.cpu.set_supervisor_external_interrupt(true); // SEI -> delegated to S
        sys.cpu.set_supervisor_timer_interrupt(true);    // STI -> M target
        auto r = sys.step();
        CHECK(r.interrupt);
        // Despite SEI's higher cause priority (9 > 5), the M-target STI wins.
        CHECK_EQ(r.trap_cause, exception::S_TIMER_INTERRUPT);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::MACHINE);
        CHECK_EQ(sys.cpu.pc, 0x800u);
        PASS();
    }
    {
        TEST("M-mode interrupt is taken while executing in S mode (MIE=0)");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        // Global MIE stays 0: interrupts targeting a more privileged mode
        // are taken regardless of mstatus.MIE.
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.cpu.set_timer_interrupt(true);
        auto r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(r.trap_cause, exception::M_TIMER_INTERRUPT);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::MACHINE);
        CHECK_EQ(sys.cpu.pc, 0x800u);
        // MPP records the mode the interrupt was taken from.
        CHECK_EQ((sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) >> 11) & 3u, 1u);
        PASS();
    }

    {
        TEST("S-delegated interrupt is not taken while in M mode");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG, zicsr::CSRFile::MI_SSI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_SSI);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        sys.cpu.set_supervisor_software_interrupt(true);
        sys.memory.write32(sys.cpu.pc, 0x00000013u);   // nop
        auto r = sys.step();
        CHECK(!r.interrupt);
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 4u);   // nop retired normally
        PASS();
    }

    {
        TEST("S interrupt in S mode gated by mstatus.SIE");
        auto sys = make_sys(4096, su_cfg);
        sys.cpu.csrs.write(zicsr::csr_addr::STVEC, 0x900u);
        sys.cpu.csrs.write(zicsr::csr_addr::MIDELEG, zicsr::CSRFile::MI_SSI);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_SSI);
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);  // SIE = 0
        sys.memory.write32(0x100u, 0x00000013u);   // nop
        sys.cpu.set_supervisor_software_interrupt(true);
        auto r = sys.step();
        CHECK(!r.interrupt);
        CHECK(!r.trap);
        CHECK_EQ(sys.cpu.pc, 0x104u);
        // Enable SIE: the pending interrupt is now taken.
        uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
        sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS, ms | zicsr::CSRFile::MSTATUS_SIE);
        r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(r.trap_cause, exception::S_SOFTWARE_INTERRUPT);
        CHECK_EQ(sys.cpu.pc, 0x900u);
        PASS();
    }

    {
        TEST("sstatus reads/writes only the S-visible mstatus subset");
        auto sys = make_sys(4096, su_cfg);
        uint32_t s_bits = zicsr::CSRFile::MSTATUS_SIE  |
                          zicsr::CSRFile::MSTATUS_SPIE |
                          zicsr::CSRFile::MSTATUS_SPP  |
                          zicsr::CSRFile::MSTATUS_SUM  |
                          zicsr::CSRFile::MSTATUS_MXR;
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS,
                           s_bits | zicsr::CSRFile::MSTATUS_FS |
                           zicsr::CSRFile::MSTATUS_MIE |
                           zicsr::CSRFile::MSTATUS_TVM);
        // Read subset: S bits plus FS/SD (F extension enabled).
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SSTATUS),
                 s_bits | zicsr::CSRFile::MSTATUS_FS | zicsr::CSRFile::MSTATUS_SD);
        // Write subset: SIE/SPIE/SPP/SUM/MXR/FS are affected; clearing FS clears SD.
        sys.cpu.csrs.write(zicsr::csr_addr::SSTATUS, zicsr::CSRFile::MSTATUS_SPP);
        uint32_t ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
        CHECK(ms & zicsr::CSRFile::MSTATUS_SPP);
        CHECK(!(ms & zicsr::CSRFile::MSTATUS_SIE));
        CHECK(!(ms & zicsr::CSRFile::MSTATUS_SPIE));
        CHECK(!(ms & zicsr::CSRFile::MSTATUS_SUM));
        CHECK(!(ms & zicsr::CSRFile::MSTATUS_MXR));
        CHECK(!(ms & zicsr::CSRFile::MSTATUS_FS));
        CHECK(!(ms & zicsr::CSRFile::MSTATUS_SD));
        // Non-subset fields are untouched by the sstatus write.
        CHECK(ms & zicsr::CSRFile::MSTATUS_MIE);
        CHECK(ms & zicsr::CSRFile::MSTATUS_TVM);
        PASS();
    }
    {
        TEST("M+U mode (no S): MXR=0, TW writable, no medeleg/mideleg; senvcfg/counteren");
        {
            CPUConfig u_only;
            u_only.enable_s_mode = false;
            u_only.enable_u_mode = true;
            auto sys = make_sys(4096, u_only);
            sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 0xFFFFFFFFu);
            uint32_t ms = sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS);
            CHECK_EQ(ms & zicsr::CSRFile::MSTATUS_MXR, 0u);  // RO-0 without S
            CHECK(ms & zicsr::CSRFile::MSTATUS_TW);          // writable with U
            CHECK(ms & zicsr::CSRFile::MSTATUS_MPRV);
            CHECK(!sys.cpu.csrs.exists(zicsr::csr_addr::MEDELEG));
            CHECK(!sys.cpu.csrs.exists(zicsr::csr_addr::MIDELEG));
            CHECK(!sys.cpu.csrs.exists(zicsr::csr_addr::SENVCFG));
        }
        {
            auto sys = make_sys(4096, su_cfg);
            // senvcfg exists in S mode as WARL all-zero
            CHECK(sys.cpu.csrs.exists(zicsr::csr_addr::SENVCFG));
            sys.cpu.csrs.write(zicsr::csr_addr::SENVCFG, 0xFFFFFFFFu);
            CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SENVCFG), 0u);
            // mcounteren/scounteren mask bits 3..31 to 0 (unimplemented HPMs)
            sys.cpu.csrs.write(zicsr::csr_addr::MCOUNTEREN, 0xFFFFFFFFu);
            CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCOUNTEREN), 0x7u);
            sys.cpu.csrs.write(zicsr::csr_addr::SCOUNTEREN, 0xFFFFFFFFu);
            CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::SCOUNTEREN), 0x7u);
        }
        PASS();
    }

    {
        TEST("SATP access from S mode traps when mstatus.TVM=1");
        auto sys = make_sys(4096, su_cfg);
        uint32_t csrr_satp = zicsr::encode::csrr(3, zicsr::csr_addr::SATP);

        // M mode with TVM=1: allowed (TVM only affects S mode).
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_TVM);
        sys.memory.write32(sys.cpu.pc, csrr_satp);
        CHECK(!sys.step().trap);

        // S mode with TVM=0: allowed.
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, 0);   // clear TVM from step 1
        sys.memory.write32(0x100u, csrr_satp);
        CHECK(!sys.step().trap);

        // S mode with TVM=1: illegal instruction (mnemonic still populated).
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_TVM);
        sys.memory.write32(sys.cpu.pc, csrr_satp);
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        CHECK(!r.mnemonic.empty());
        PASS();
    }

    {
        TEST("satp WARL: Sv32 (MODE=1) writes are ignored entirely (no MMU)");
        auto sys = make_sys(4096, su_cfg);
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);

        // WARL discovery: write all ones, read back. The model implements
        // no translation, so MODE=Sv32 is an unsupported MODE and per
        // privileged spec v1.12 the entire write has no effect: MODE must
        // read back 0 (the hart must not advertise Sv32).
        sys.cpu.regs.write(5, 0xFFFFFFFFu);
        sys.memory.write32(sys.cpu.pc,
                           zicsr::encode::csrw(zicsr::csr_addr::SATP, 5));
        CHECK(!sys.step().trap);
        sys.memory.write32(sys.cpu.pc,
                           zicsr::encode::csrr(6, zicsr::csr_addr::SATP));
        CHECK(!sys.step().trap);
        CHECK_EQ(sys.cpu.regs.read(6), 0u);

        // MODE=Bare writes store the remaining fields (their effect is
        // UNSPECIFIED by the spec; storing is one legal choice).
        sys.cpu.regs.write(5, 0x00048231u);   // ASID/PPN pattern, MODE=0
        sys.memory.write32(sys.cpu.pc,
                           zicsr::encode::csrw(zicsr::csr_addr::SATP, 5));
        CHECK(!sys.step().trap);
        sys.memory.write32(sys.cpu.pc,
                           zicsr::encode::csrr(6, zicsr::csr_addr::SATP));
        CHECK(!sys.step().trap);
        CHECK_EQ(sys.cpu.regs.read(6), 0x00048231u);

        // An Sv32 write must not modify ANY field (no partial
        // legalization to Bare): ASID/PPN keep their previous values.
        sys.cpu.regs.write(5, 0x8FFFFFFFu);
        sys.memory.write32(sys.cpu.pc,
                           zicsr::encode::csrw(zicsr::csr_addr::SATP, 5));
        CHECK(!sys.step().trap);
        sys.memory.write32(sys.cpu.pc,
                           zicsr::encode::csrr(6, zicsr::csr_addr::SATP));
        CHECK(!sys.step().trap);
        CHECK_EQ(sys.cpu.regs.read(6), 0x00048231u);
        PASS();
    }

    {
        TEST("MRET is illegal outside M mode");
        auto sys = make_sys(4096, su_cfg);
        // U mode.
        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        sys.memory.write32(0x100u, 0x30200073u);   // mret
        auto r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);

        // S mode.
        sys.cpu.reset();
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        sys.memory.write32(0x100u, 0x30200073u);
        r = sys.step();
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        PASS();
    }
}

// ============================================================================
// L2. Opcode-injection stepping (step(bus, opcode))
// ============================================================================

// Bus that counts fetch accesses, to prove injection performs none.
class FetchCountingBus : public SimpleMemory {
public:
    int fetches = 0;
    using SimpleMemory::SimpleMemory;
    uint16_t fetch16(uint32_t addr) override {
        fetches++;
        return SimpleMemory::fetch16(addr);
    }
    uint32_t fetch32(uint32_t addr) override {
        fetches++;
        return SimpleMemory::fetch32(addr);
    }
};

static void test_step_opcode_injection() {
    printf("L2. Opcode-injection stepping\n");

    {
        TEST("Injected 32-bit opcode executes without any bus fetch");
        FetchCountingBus bus(4096);
        CPU cpu;
        auto r = cpu.step(bus, 0x00500093u);   // addi x1, x0, 5
        CHECK(!r.trap && !r.interrupt);
        CHECK_EQ(r.instr_size, 4u);
        CHECK(r.mnemonic == "addi ra, zero, 5");
        CHECK_EQ(cpu.regs.read(1), 5u);
        CHECK_EQ(cpu.pc, 4u);
        CHECK_EQ(bus.fetches, 0);
        PASS();
    }
    {
        TEST("Injected compressed opcode executes with instr_size 2");
        FetchCountingBus bus(4096);
        CPU cpu;
        auto r = cpu.step(bus, 0x0089u);   // c.addi x1, 2  (funct3=000,q1)
        CHECK(!r.trap);
        CHECK_EQ(r.instr_size, 2u);
        CHECK_EQ(cpu.regs.read(1), 2u);
        CHECK_EQ(cpu.pc, 2u);
        CHECK_EQ(bus.fetches, 0);
        PASS();
    }
    {
        TEST("Injected load still uses the bus for data access");
        FetchCountingBus bus(4096);
        CPU cpu;
        cpu.regs.write(1, 0x100);
        bus.write32(0x100, 0xCAFEBABE);
        auto r = cpu.step(bus, 0x0000A103u);   // lw x2, 0(x1)
        CHECK(!r.trap);
        CHECK_EQ(cpu.regs.read(2), 0xCAFEBABEu);
        CHECK_EQ(bus.fetches, 0);
        PASS();
    }
    {
        TEST("Injected ecall traps to mtvec like a fetched one");
        FetchCountingBus bus(4096);
        CPU cpu;
        cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        auto r = cpu.step(bus, 0x00000073u);   // ecall
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::ECALL_FROM_M);
        CHECK_EQ(cpu.pc, 0x800u);
        CHECK_EQ(bus.fetches, 0);
        PASS();
    }
    {
        TEST("Interrupts are still sampled before injected execution");
        FetchCountingBus bus(4096);
        CPU cpu;
        cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x800u);
        cpu.csrs.write(zicsr::csr_addr::MSTATUS, zicsr::CSRFile::MSTATUS_MIE);
        cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        cpu.set_timer_interrupt(true);
        auto r = cpu.step(bus, 0x00500093u);   // addi must NOT execute
        CHECK(r.interrupt);
        CHECK_EQ(r.trap_cause, exception::M_TIMER_INTERRUPT);
        CHECK_EQ(cpu.pc, 0x800u);
        CHECK_EQ(cpu.regs.read(1), 0u);
        CHECK_EQ(bus.fetches, 0);
        PASS();
    }
    {
        TEST("Injected stream matches fetched execution state-for-state");
        const uint32_t prog[] = {
            0x00500093u,   // addi x1, x0, 5
            0x00608113u,   // addi x2, x1, 6
            0x002101B3u,   // add  x3, x2, x2
        };
        System sys(4096);
        sys.load_program(0, prog, 3);
        sys.run(3);

        FetchCountingBus bus(4096);
        CPU cpu;
        for (uint32_t op : prog) cpu.step(bus, op);

        CHECK_EQ(cpu.regs.read(1), sys.cpu.regs.read(1));
        CHECK_EQ(cpu.regs.read(2), sys.cpu.regs.read(2));
        CHECK_EQ(cpu.regs.read(3), sys.cpu.regs.read(3));
        CHECK_EQ(cpu.pc, sys.cpu.pc);
        CHECK_EQ(cpu.csrs.get(zicsr::csr_addr::MINSTRET),
                 sys.cpu.csrs.get(zicsr::csr_addr::MINSTRET));
        CHECK_EQ(bus.fetches, 0);
        PASS();
    }
}

// ============================================================================
// main
// ============================================================================

// ============================================================================
// M. Opgen coverage: instruction types and field ranges
// ============================================================================

// Immediate extraction helpers (independent of the decoders under test).
static int32_t opgen_i_imm(uint32_t w) { return (int32_t)w >> 20; }
static int32_t opgen_b_imm(uint32_t w) {
    int32_t v = ((w>>31)&1)<<12 | ((w>>7)&1)<<11 | ((w>>25)&0x3F)<<5 | ((w>>8)&0xF)<<1;
    return (v & 0x1000) ? v | (int32_t)0xFFFFE000 : v;
}
static int32_t opgen_j_imm(uint32_t w) {
    int32_t v = ((w>>31)&1)<<20 | ((w>>12)&0xFF)<<12 | ((w>>20)&1)<<11 | ((w>>21)&0x3FF)<<1;
    return (v & 0x100000) ? v | (int32_t)0xFFE00000 : v;
}
static int32_t opgen_cj_imm(uint16_t w) {
    int32_t v = ((w>>2)&1)<<5 | ((w>>3)&7)<<1 | ((w>>6)&1)<<7 | ((w>>7)&1)<<6 |
                ((w>>8)&1)<<10 | ((w>>9)&3)<<8 | ((w>>11)&1)<<4 | ((w>>12)&1)<<11;
    return (v & 0x800) ? v | (int32_t)0xFFFFF000 : v;
}
static int32_t opgen_cb_imm(uint16_t w) {
    int32_t v = ((w>>2)&1)<<5 | ((w>>3)&3)<<1 | ((w>>5)&3)<<6 | ((w>>10)&3)<<3 |
                ((w>>12)&1)<<8;
    return (v & 0x100) ? v | (int32_t)0xFFFFFE00 : v;
}
static int32_t opgen_addi16sp_imm(uint16_t w) {
    int32_t v = ((w>>2)&1)<<5 | ((w>>3)&3)<<7 | ((w>>5)&1)<<6 | ((w>>6)&1)<<4 |
                ((w>>12)&1)<<9;
    return (v & 0x200) ? v | (int32_t)0xFFFFFC00 : v;
}

// Is this 16-bit parcel a compressed HINT (or canonical C.NOP)?
// Matches the rv32c opgen's canonical-vs-hint split.
static bool is_c_hint(uint16_t w) {
    uint8_t op = w & 0x3, f3 = (w >> 13) & 0x7;
    uint8_t rd = (w >> 7) & 0x1F, rs2 = (w >> 2) & 0x1F;
    uint32_t shamt = ((w >> 2) & 0x1F) | (((w >> 12) & 1) << 5);
    if (op == 0b01) {
        // c.addi/c.li/c.lui with rd = x0 (incl. c.nop), and c.addi rd!=0, imm=0
        if ((f3 == 0b000 || f3 == 0b010 || f3 == 0b011) && rd == 0) return true;
        if (f3 == 0b000 && rd != 0 && shamt == 0) return true;
        // c.srli64/c.srai64: shamt = 0 in the funct2 = 00/01 shift slots
        if (f3 == 0b100 && shamt == 0 && ((w >> 10) & 0x3) <= 0b01) return true;
    }
    if (op == 0b10) {
        // c.slli with rd = x0 or shamt = 0 (c.slli64)
        if (f3 == 0b000 && (rd == 0 || shamt == 0)) return true;
        // c.mv/c.add with rd = x0
        if (f3 == 0b100 && rd == 0 && rs2 != 0) return true;
    }
    return false;
}

static void test_opgen_coverage() {
    printf("M. Opgen coverage\n");
    const int N = 200000;   // random-sample count per extension
    const int T = 200000;   // targeted per-type sample count

    {
        TEST("RV32I opgen: all 40 types, all registers, no illegal encodings");
        rv32i::opgen::OpcodeGenerator g(101);
        rv32i::Decoder dec;
        std::map<int,int> types;
        std::set<int> regs;
        for (int k = 0; k < N; k++) {
            auto d = dec.decode(g.generate_random());
            CHECK(d.type != rv32i::InstrType::ILLEGAL);
            types[(int)d.type]++;
            regs.insert(d.rd); regs.insert(d.rs1); regs.insert(d.rs2);
        }
        CHECK_EQ((int)types.size(), 40);
        CHECK_EQ(regs.size(), 32u);
        PASS();
    }
    {
        TEST("RV32I opgen: immediate fields reach their full valid ranges");
        rv32i::opgen::OpcodeGenerator g(102);
        int32_t i_lo = 0, i_hi = 0, b_lo = 0, b_hi = 0, j_lo = 0, j_hi = 0;
        for (int k = 0; k < T; k++) {
            uint32_t w = g.generate(rv32i::opgen::InstrType::ADDI);
            i_lo = std::min(i_lo, opgen_i_imm(w)); i_hi = std::max(i_hi, opgen_i_imm(w));
        }
        for (int k = 0; k < T; k++) {
            uint32_t w = g.generate(rv32i::opgen::InstrType::BEQ);
            b_lo = std::min(b_lo, opgen_b_imm(w)); b_hi = std::max(b_hi, opgen_b_imm(w));
        }
        for (int k = 0; k < T; k++) {
            uint32_t w = g.generate(rv32i::opgen::InstrType::JAL);
            j_lo = std::min(j_lo, opgen_j_imm(w)); j_hi = std::max(j_hi, opgen_j_imm(w));
        }
        CHECK_EQ(i_lo, -2048); CHECK_EQ(i_hi, 2047);
        CHECK_EQ(b_lo, -4096); CHECK_EQ(b_hi, 4094);
        // ~1M distinct J offsets: require near-extremes, not exact hits
        CHECK(j_lo <= -1048000); CHECK(j_hi >= 1048000);
        PASS();
    }
    {
        TEST("RV32I opgen: FENCE generates both fm = 0000 and fm = 1000 (TSO)");
        rv32i::opgen::OpcodeGenerator g(103);
        bool fm0 = false, fm8 = false, other = false;
        for (int k = 0; k < 2000; k++) {
            uint32_t w = g.generate(rv32i::opgen::InstrType::FENCE);
            uint32_t fm = w >> 28;
            if (fm == 0) fm0 = true;
            else if (fm == 8) fm8 = true;
            else other = true;
        }
        CHECK(fm0 && fm8 && !other);
        PASS();
    }
    {
        TEST("RV32C opgen: all 27 types, no illegal encodings");
        rv32c::opgen::OpcodeGenerator g(104);
        rv32c::Decoder dec;
        std::map<int,int> types;
        for (int k = 0; k < N; k++) {
            auto d = dec.decode(g.generate_random());
            CHECK(d.type != rv32c::InstrType::ILLEGAL);
            types[(int)d.type]++;
        }
        CHECK_EQ((int)types.size(), 27);
        PASS();
    }
    {
        TEST("RV32C opgen: jump/branch/ADDI16SP immediates reach full ranges");
        rv32c::opgen::OpcodeGenerator g(105);
        int32_t j_lo = 0, j_hi = 0, b_lo = 0, b_hi = 0, sp_lo = 0, sp_hi = 0;
        for (int k = 0; k < T; k++) {
            uint16_t w = g.generate(rv32c::opgen::InstrType::C_J);
            j_lo = std::min(j_lo, opgen_cj_imm(w)); j_hi = std::max(j_hi, opgen_cj_imm(w));
        }
        for (int k = 0; k < T; k++) {
            uint16_t w = g.generate(rv32c::opgen::InstrType::C_BEQZ);
            b_lo = std::min(b_lo, opgen_cb_imm(w)); b_hi = std::max(b_hi, opgen_cb_imm(w));
        }
        for (int k = 0; k < T; k++) {
            uint16_t w = g.generate(rv32c::opgen::InstrType::C_ADDI16SP);
            sp_lo = std::min(sp_lo, opgen_addi16sp_imm(w));
            sp_hi = std::max(sp_hi, opgen_addi16sp_imm(w));
        }
        CHECK_EQ(j_lo, -2048); CHECK_EQ(j_hi, 2046);
        CHECK_EQ(b_lo, -256);  CHECK_EQ(b_hi, 254);
        CHECK_EQ(sp_lo, -512); CHECK_EQ(sp_hi, 496);   // incl. the -512 extreme
        PASS();
    }
    {
        TEST("M/A opgens: all types; A covers all four aq/rl combinations");
        rv32m::opgen::OpcodeGenerator gm(106);
        rv32m::Decoder dm;
        std::map<int,int> m_types;
        for (int k = 0; k < N; k++) {
            auto d = dm.decode(gm.generate_random());
            CHECK(d.type != rv32m::InstrType::ILLEGAL);
            m_types[(int)d.type]++;
        }
        CHECK_EQ((int)m_types.size(), 8);

        rv32a::opgen::OpcodeGenerator ga(107);
        rv32a::Decoder da;
        std::map<int,int> a_types;
        std::set<int> orderings;
        for (int k = 0; k < N; k++) {
            auto d = da.decode(ga.generate_random());
            CHECK(d.type != rv32a::InstrType::ILLEGAL);
            a_types[(int)d.type]++;
            orderings.insert((d.aq ? 2 : 0) | (d.rl ? 1 : 0));
        }
        CHECK_EQ((int)a_types.size(), 11);
        CHECK_EQ(orderings.size(), 4u);
        PASS();
    }
    {
        TEST("F/Zcf opgens: all types, every legal rm, C.FLWSP covers f0-f31");
        rv32f::opgen::OpcodeGenerator gf(108);
        rv32f::Decoder df;
        std::map<int,int> f_types;
        std::set<int> rms;
        for (int k = 0; k < N; k++) {
            auto d = df.decode(gf.generate_random());
            CHECK(d.type != rv32f::InstrType::ILLEGAL);
            f_types[(int)d.type]++;
            if (rv32f::Decoder::uses_rm(d.type)) rms.insert(d.rm);
        }
        CHECK_EQ((int)f_types.size(), 26);
        CHECK(rms == std::set<int>({0, 1, 2, 3, 4, 7}));   // no reserved 5/6

        rv32fc::opgen::OpcodeGenerator gfc(109);
        rv32fc::Decoder dfc;
        std::map<int,int> fc_types;
        std::set<int> flwsp_dests;
        for (int k = 0; k < N; k++) {
            auto d = dfc.decode(gfc.generate_random());
            CHECK(d.type != rv32fc::InstrType::ILLEGAL);
            fc_types[(int)d.type]++;
            if (d.type == rv32fc::InstrType::C_FLWSP) flwsp_dests.insert(d.rd);
        }
        CHECK_EQ((int)fc_types.size(), 4);
        CHECK_EQ(flwsp_dests.size(), 32u);   // f0 is a valid destination
        PASS();
    }
    {
        TEST("Zba/Zbb/Zbs/Zicond opgens: all types; immediate shamt 0 and 31");
        zba::opgen::OpcodeGenerator gzba(110);
        zba::Decoder dzba;
        std::map<int,int> zba_types;
        for (int k = 0; k < N; k++) {
            auto d = dzba.decode(gzba.generate_random());
            CHECK(d.type != zba::InstrType::ILLEGAL);
            zba_types[(int)d.type]++;
        }
        CHECK_EQ((int)zba_types.size(), 3);

        zbb::opgen::OpcodeGenerator gzbb(111);
        zbb::Decoder dzbb;
        std::map<int,int> zbb_types;
        uint32_t rori_lo = 32, rori_hi = 0;
        for (int k = 0; k < N; k++) {
            auto d = dzbb.decode(gzbb.generate_random());
            CHECK(d.type != zbb::InstrType::ILLEGAL);
            zbb_types[(int)d.type]++;
            if (d.type == zbb::InstrType::RORI) {
                rori_lo = std::min(rori_lo, (uint32_t)d.shamt);
                rori_hi = std::max(rori_hi, (uint32_t)d.shamt);
            }
        }
        CHECK_EQ((int)zbb_types.size(), 18);
        CHECK_EQ(rori_lo, 0u); CHECK_EQ(rori_hi, 31u);

        zbs::opgen::OpcodeGenerator gzbs(112);
        zbs::Decoder dzbs;
        std::map<int,int> zbs_types;
        for (int k = 0; k < N; k++) {
            auto d = dzbs.decode(gzbs.generate_random());
            CHECK(d.type != zbs::InstrType::ILLEGAL);
            zbs_types[(int)d.type]++;
        }
        CHECK_EQ((int)zbs_types.size(), 8);

        zicond::opgen::OpcodeGenerator gzc(113);
        zicond::Decoder dzc;
        std::map<int,int> zc_types;
        for (int k = 0; k < N; k++) {
            auto d = dzc.decode(gzc.generate_random());
            CHECK(d.type != zicond::InstrType::ILLEGAL);
            zc_types[(int)d.type]++;
        }
        CHECK_EQ((int)zc_types.size(), 2);
        PASS();
    }
    {
        TEST("Zcb/Zcmp/Zcmt opgens: all types, full field coverage");
        zcb::opgen::OpcodeGenerator gzcb(120);
        zcb::Decoder dzcb;
        std::map<int,int> zcb_types;
        std::set<uint32_t> lbu_imms, lhu_imms;
        for (int k = 0; k < N; k++) {
            auto d = dzcb.decode(gzcb.generate_random());
            CHECK(d.type != zcb::InstrType::ILLEGAL);
            zcb_types[(int)d.type]++;
            if (d.type == zcb::InstrType::C_LBU) lbu_imms.insert(d.uimm);
            if (d.type == zcb::InstrType::C_LHU) lhu_imms.insert(d.uimm);
        }
        CHECK_EQ((int)zcb_types.size(), 11);
        CHECK(lbu_imms == std::set<uint32_t>({0, 1, 2, 3}));
        CHECK(lhu_imms == std::set<uint32_t>({0, 2}));

        zcmp::opgen::OpcodeGenerator gzcmp(121);
        zcmp::Decoder dzcmp;
        std::map<int,int> zcmp_types;
        std::set<int> rlists, spimms;
        for (int k = 0; k < N; k++) {
            auto d = dzcmp.decode(gzcmp.generate_random());
            CHECK(d.type != zcmp::InstrType::ILLEGAL);
            zcmp_types[(int)d.type]++;
            if (d.type == zcmp::InstrType::CM_MVSA01)
                CHECK(d.r1s != d.r2s);   // reserved when equal
            if (d.type == zcmp::InstrType::CM_PUSH ||
                d.type == zcmp::InstrType::CM_POP ||
                d.type == zcmp::InstrType::CM_POPRETZ ||
                d.type == zcmp::InstrType::CM_POPRET) {
                rlists.insert(d.rlist);
                spimms.insert(d.spimm);
            }
        }
        CHECK_EQ((int)zcmp_types.size(), 6);
        CHECK_EQ(rlists.size(), 12u);   // 4..15
        CHECK_EQ(spimms.size(), 4u);

        zcmt::opgen::OpcodeGenerator gzcmt(122);
        zcmt::Decoder dzcmt;
        std::map<int,int> zcmt_types;
        std::set<int> jt_idx, jalt_idx;
        for (int k = 0; k < N; k++) {
            auto d = dzcmt.decode(gzcmt.generate_random());
            CHECK(d.type != zcmt::InstrType::ILLEGAL);
            zcmt_types[(int)d.type]++;
            if (d.type == zcmt::InstrType::CM_JT) jt_idx.insert(d.index);
            else jalt_idx.insert(d.index);
        }
        CHECK_EQ((int)zcmt_types.size(), 2);
        CHECK_EQ(jt_idx.size(), 32u);    // 0..31
        CHECK_EQ(jalt_idx.size(), 224u); // 32..255
        PASS();
    }
    {
        TEST("Zicsr opgen (M-only config) covers every always-implemented CSR");
        zicsr::opgen::OpcodeGenerator g(114);
        zicsr::Decoder dec;
        std::map<int,int> types;
        std::set<int> csrs;
        for (int k = 0; k < N; k++) {
            auto d = dec.decode(g.generate_random());
            CHECK(d.type != zicsr::CSRInstrType::ILLEGAL);
            types[(int)d.type]++;
            csrs.insert(d.csr);
        }
        CHECK_EQ((int)types.size(), 6);
        // 20 writable CSRs (19 M-mode + user-level jvt from Zcmt) + 12
        // read-only ones always exist in the default configuration.
        const uint16_t always[] = {
            0x001, 0x002, 0x003, 0x017, 0x300, 0x304, 0x305, 0x306, 0x310,
            0x30A, 0x31A, 0x340, 0x341, 0x342, 0x343, 0x344,
            0xB00, 0xB02, 0xB80, 0xB82,
            0xC00, 0xC01, 0xC02, 0xC80, 0xC81, 0xC82,
            0xF11, 0xF12, 0xF13, 0xF14, 0xF15, 0x301,
        };
        for (uint16_t a : always)
            CHECK(csrs.count(a));
        // Mode-dependent CSRs must NOT appear in the default config.
        CHECK(!csrs.count(0x302));  // medeleg
        CHECK(!csrs.count(0x303));  // mideleg
        CHECK(!csrs.count(0x100));  // sstatus
        CHECK(!csrs.count(0x180));  // satp
        PASS();
    }
    {
        TEST("Zicsr opgen (S/U config) covers delegation and supervisor CSRs");
        zicsr::opgen::OpcodeGenerator g(115);
        g.set_s_mode(true);
        g.set_u_mode(true);
        std::set<int> csrs;
        for (int k = 0; k < N; k++) {
            uint32_t w = g.generate_random();
            csrs.insert((w >> 20) & 0xFFF);
        }
        const uint16_t su_csrs[] = {
            0x302, 0x303,                          // medeleg, mideleg
            0x100, 0x104, 0x105, 0x106, 0x10A,     // sstatus..scounteren, senvcfg
            0x140, 0x141, 0x142, 0x143, 0x144,     // sscratch..sip
            0x180,                                 // satp
        };
        for (uint16_t a : su_csrs)
            CHECK(csrs.count(a));
        PASS();
    }
    {
        TEST("Zicsr opgen (S/U config) is trap-free on an S/U-mode CPU");
        CPUConfig cfg;
        cfg.enable_s_mode = true;
        cfg.enable_u_mode = true;
        auto sys = make_sys(4096, cfg);
        zicsr::opgen::OpcodeGenerator gen(116);
        gen.set_s_mode(true);
        gen.set_u_mode(true);
        for (int i = 0; i < 3000; i++) {
            // Keep mstatus.FS != Off so random mstatus writes don't disable FP CSRs.
            uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
            if ((ms & zicsr::CSRFile::MSTATUS_FS) == 0)
                sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS, ms | (1u << 13));
            uint32_t op = gen.generate_random();
            sys.cpu.pc = 0;
            sys.memory.write32(0, op);
            auto r = sys.step();
            if (r.trap) {
                printf("FAIL\n        trap on generated %08X (%s)\n",
                       op, r.mnemonic.c_str());
                g_failures++;
                return;
            }
        }
        // Also check set_f_extension(false) / set_zcmt(false) match disabled CPU
        {
            CPUConfig fz_off;
            fz_off.enable_f_extension = false;
            fz_off.enable_zcmt = false;
            auto sys2 = make_sys(4096, fz_off);
            zicsr::opgen::OpcodeGenerator gen2(117);
            gen2.set_f_extension(false);
            gen2.set_zcmt(false);
            for (int i = 0; i < 1000; i++) {
                uint32_t op = gen2.generate_random();
                sys2.cpu.pc = 0;
                sys2.memory.write32(0, op);
                CHECK(!sys2.step().trap);
            }
        }
        PASS();
    }
    {
        TEST("RV32C opgen: all 10 HINT families decode valid and execute as NOPs");
        rv32c::opgen::OpcodeGenerator g(118);
        rv32c::Decoder dec;
        for (int t = 0; t < (int)rv32c::opgen::HintType::COUNT; t++) {
            for (int k = 0; k < 200; k++) {
                uint16_t w = g.generate_hint((rv32c::opgen::HintType)t);
                CHECK(dec.decode(w).type != rv32c::InstrType::ILLEGAL);
                System sys(4096);
                for (int i = 1; i < 32; i++) sys.cpu.regs.write(i, 0x55 + i);
                sys.cpu.pc = 0x40;
                auto r = sys.cpu.step(sys.memory, w);
                if (r.trap) {
                    printf("FAIL\n        HINT type %d encoding 0x%04X trapped\n", t, w);
                    g_failures++;
                    return;
                }
                // HINTs are NOPs: no register may change
                for (int i = 1; i < 32; i++)
                    CHECK_EQ(sys.cpu.regs.read(i), 0x55u + i);
            }
        }
        PASS();
    }
    {
        TEST("RV32C opgen: generate_mixed emits canonical and HINT encodings");
        rv32c::opgen::OpcodeGenerator g(119);
        rv32c::Decoder dec;
        int hints = 0, canonical = 0;
        for (int k = 0; k < 4000; k++) {
            uint16_t w = g.generate_mixed(0.5);
            CHECK(dec.decode(w).type != rv32c::InstrType::ILLEGAL);
            if (is_c_hint(w)) hints++; else canonical++;
        }
        CHECK(hints > 1000);      // ~50% expected
        CHECK(canonical > 1500);
        PASS();
    }
    {
        TEST("Valid opgen stimulus never traps as illegal (cause 2)");
        // Every extension's valid generator executed on the CPU: no sample
        // may raise an illegal-instruction exception. Data-trap-free
        // environment (all regs = 0x800 in 4 KiB RAM, misaligned allowed),
        // so for most streams NO trap at all is expected; the exceptions
        // are ECALL/EBREAK (valid instructions that trap by design).
        const int K = 3000;
        auto preset = [](System& sys) {
            for (int i = 1; i < 32; i++) sys.cpu.regs.write(i, 0x800);
        };
        auto run = [&](uint32_t op, System& sys) {
            preset(sys);
            sys.cpu.pc = 0x40;
            return sys.cpu.step(sys.memory, op);
        };

        // RV32I full stream: only ECALL (11) / EBREAK (3) may trap.
        // Exception: x0-based loads/stores use address = imm directly and
        // may legitimately access-fault (5/7) outside the test memory.
        {
            CPUConfig cfg; cfg.allow_misaligned_data = true;
            auto sys = make_sys(4096, cfg);
            rv32i::opgen::OpcodeGenerator g(401);
            for (int k = 0; k < K; k++) {
                uint32_t op = g.generate_random();
                auto r = run(op, sys);
                CHECK(r.trap_cause != exception::ILLEGAL_INSTRUCTION);
                bool x0_data_trap = r.trap &&
                    (r.trap_cause == 5 || r.trap_cause == 7) &&
                    ((op >> 15) & 0x1F) == 0;
                CHECK(!r.trap || r.trap_cause == 11 || r.trap_cause == 3 ||
                      x0_data_trap);
            }
        }
        // RV32C full stream: only C.EBREAK (3) may trap.
        {
            auto sys = make_sys(4096);
            rv32c::opgen::OpcodeGenerator g(402);
            for (int k = 0; k < K; k++) {
                auto r = run(g.generate_random(), sys);
                CHECK(r.trap_cause != exception::ILLEGAL_INSTRUCTION);
                CHECK(!r.trap || r.trap_cause == 3);
            }
        }
        // Register-only streams: never trap at all.
        {
            auto sys = make_sys(4096);
            rv32m::opgen::OpcodeGenerator g(403);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        {
            auto sys = make_sys(4096);
            zba::opgen::OpcodeGenerator g(404);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        {
            auto sys = make_sys(4096);
            zbb::opgen::OpcodeGenerator g(405);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        {
            auto sys = make_sys(4096);
            zbs::opgen::OpcodeGenerator g(406);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        {
            auto sys = make_sys(4096);
            zicond::opgen::OpcodeGenerator g(407);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        // A stream with aligned in-bounds addresses: never traps.
        {
            auto sys = make_sys(4096);
            rv32a::opgen::OpcodeGenerator g(408);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        // F and Zcf streams (loads/stores included): no trap with the
        // data-safe environment; fresh frm = 0 keeps rm = DYN legal.
        {
            CPUConfig cfg; cfg.allow_misaligned_data = true;
            auto sys = make_sys(4096, cfg);
            rv32f::opgen::OpcodeGenerator g(409);
            for (int k = 0; k < K; k++) {
                uint32_t op = g.generate_random();
                auto r = run(op, sys);
                // x0-based FLW/FSW may legitimately access-fault (5/7)
                bool x0_data_trap = r.trap &&
                    (r.trap_cause == 5 || r.trap_cause == 7) &&
                    ((op >> 15) & 0x1F) == 0;
                CHECK(!r.trap || x0_data_trap);
            }
        }
        {
            CPUConfig cfg; cfg.allow_misaligned_data = true;
            auto sys = make_sys(4096, cfg);
            rv32fc::opgen::OpcodeGenerator g(410);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        // Zcb stream: byte/halfword accesses stay in bounds and aligned
        // (all regs = 0x800, uimm <= 3, halfword offsets even).
        {
            auto sys = make_sys(4096);
            zcb::opgen::OpcodeGenerator g(411);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        // Zcmp stream: sp = 0x800 keeps every frame in bounds; cm.popret
        // returns to ra = 0x800 (no fetch in-step, so no trap possible).
        {
            auto sys = make_sys(4096);
            zcmp::opgen::OpcodeGenerator g(412);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        // Zcmt stream: jvt = 0 -> table reads at index*4 (in bounds);
        // the jump target is not fetched in-step, so no trap possible.
        {
            auto sys = make_sys(4096);
            zcmt::opgen::OpcodeGenerator g(413);
            for (int k = 0; k < K; k++)
                CHECK(!run(g.generate_random(), sys).trap);
        }
        PASS();
    }
    {
        TEST("Zifencei opgen: canonical by default, field-random mode decodes");
        zifencei::opgen::OpcodeGenerator g(117);
        zifencei::Decoder dec;
        for (int k = 0; k < 1000; k++)
            CHECK_EQ(g.generate_random(), 0x0000100Fu);
        g.set_standard_only(false);
        std::set<uint32_t> distinct;
        for (int k = 0; k < 1000; k++) {
            uint32_t w = g.generate_random();
            CHECK(dec.decode(w).type == zifencei::InstrType::FENCE_I);
            distinct.insert(w);
        }
        CHECK(distinct.size() > 100u);   // ignored fields really randomized
        PASS();
    }
}

// ============================================================================
// M2. Opgen enable masks (per-instruction-group configuration)
// ============================================================================

static uint32_t popcount64(uint64_t v) {
    uint32_t n = 0;
    while (v) { n += v & 1; v >>= 1; }
    return n;
}

static void test_opgen_masks() {
    printf("M2. Opgen enable masks\n");

    {
        TEST("RV32I mask: group-only and single-type generation");
        rv32i::opgen::OpcodeGenerator g(501);
        rv32i::Decoder dec;
        g.enable_group(rv32i::opgen::groups::ALL, false);
        g.enable_group(rv32i::opgen::groups::LOADS);
        for (int k = 0; k < 2000; k++) {
            auto t = dec.decode(g.generate_random()).type;
            CHECK(t == rv32i::InstrType::LB || t == rv32i::InstrType::LH ||
                  t == rv32i::InstrType::LW || t == rv32i::InstrType::LBU ||
                  t == rv32i::InstrType::LHU);
        }
        g.enable_group(rv32i::opgen::groups::ALL, false);
        g.enable_group(rv32i::opgen::type_bit(rv32i::opgen::InstrType::SLTIU));
        for (int k = 0; k < 200; k++)
            CHECK(dec.decode(g.generate_random()).type == rv32i::InstrType::SLTIU);
        PASS();
    }
    {
        TEST("Enable masks filter correctly across extensions");
        {
            rv32m::opgen::OpcodeGenerator g(502);
            rv32m::Decoder dec;
            g.enable_group(rv32m::opgen::groups::ALL, false);
            g.enable_group(rv32m::opgen::groups::DIVIDE);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == rv32m::InstrType::DIV || t == rv32m::InstrType::DIVU ||
                      t == rv32m::InstrType::REM || t == rv32m::InstrType::REMU);
            }
        }
        {
            rv32f::opgen::OpcodeGenerator g(503);
            rv32f::Decoder dec;
            g.enable_group(rv32f::opgen::groups::ALL, false);
            g.enable_group(rv32f::opgen::groups::FMA);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == rv32f::InstrType::FMADD_S || t == rv32f::InstrType::FMSUB_S ||
                      t == rv32f::InstrType::FNMADD_S || t == rv32f::InstrType::FNMSUB_S);
            }
        }
        {
            rv32c::opgen::OpcodeGenerator g(504);
            rv32c::Decoder dec;
            g.enable_group(rv32c::opgen::groups::ALL, false);
            g.enable_group(rv32c::opgen::groups::C_FLOW);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == rv32c::InstrType::C_JAL || t == rv32c::InstrType::C_J ||
                      t == rv32c::InstrType::C_BEQZ || t == rv32c::InstrType::C_BNEZ ||
                      t == rv32c::InstrType::C_JR || t == rv32c::InstrType::C_JALR);
            }
        }
        {
            rv32a::opgen::OpcodeGenerator g(505);
            rv32a::Decoder dec;
            g.enable_group(rv32a::opgen::groups::ALL, false);
            g.enable_group(rv32a::opgen::groups::LR_SC);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == rv32a::InstrType::LR_W || t == rv32a::InstrType::SC_W);
            }
        }
        {
            zicsr::opgen::OpcodeGenerator g(506);
            zicsr::Decoder dec;
            g.enable_group(zicsr::opgen::groups::ALL, false);
            g.enable_group(zicsr::opgen::groups::IMM_FORMS);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == zicsr::CSRInstrType::CSRRWI ||
                      t == zicsr::CSRInstrType::CSRRSI ||
                      t == zicsr::CSRInstrType::CSRRCI);
            }
        }
        {
            zbb::opgen::OpcodeGenerator g(507);
            zbb::Decoder dec;
            g.enable_group(zbb::opgen::groups::ALL, false);
            g.enable_group(zbb::opgen::groups::ROTATE);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == zbb::InstrType::ROL || t == zbb::InstrType::ROR ||
                      t == zbb::InstrType::RORI);
            }
        }
        {
            zbs::opgen::OpcodeGenerator g(508);
            zbs::Decoder dec;
            g.enable_group(zbs::opgen::groups::ALL, false);
            g.enable_group(zbs::opgen::groups::SET);
            for (int k = 0; k < 500; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == zbs::InstrType::BSET || t == zbs::InstrType::BSETI);
            }
        }
        {
            zicond::opgen::OpcodeGenerator g(509);
            zicond::Decoder dec;
            g.enable_group(zicond::opgen::groups::ALL, false);
            g.enable_group(zicond::opgen::type_bit(zicond::opgen::InstrType::CZERO_EQZ));
            for (int k = 0; k < 200; k++)
                CHECK(dec.decode(g.generate_random()).type == zicond::InstrType::CZERO_EQZ);
        }
        {
            zba::opgen::OpcodeGenerator g(510);
            zba::Decoder dec;
            g.enable_group(zba::opgen::groups::ALL, false);
            g.enable_group(zba::opgen::type_bit(zba::opgen::InstrType::SH2ADD));
            for (int k = 0; k < 200; k++)
                CHECK(dec.decode(g.generate_random()).type == zba::InstrType::SH2ADD);
        }
        {
            zcb::opgen::OpcodeGenerator g(519);
            zcb::Decoder dec;
            g.enable_group(zcb::opgen::groups::ALL, false);
            g.enable_group(zcb::opgen::groups::MEM);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == zcb::InstrType::C_LBU || t == zcb::InstrType::C_LHU ||
                      t == zcb::InstrType::C_LH || t == zcb::InstrType::C_SB ||
                      t == zcb::InstrType::C_SH);
            }
        }
        {
            zcmp::opgen::OpcodeGenerator g(520);
            zcmp::Decoder dec;
            g.enable_group(zcmp::opgen::groups::ALL, false);
            g.enable_group(zcmp::opgen::groups::PUSH_POP);
            for (int k = 0; k < 1000; k++) {
                auto t = dec.decode(g.generate_random()).type;
                CHECK(t == zcmp::InstrType::CM_PUSH || t == zcmp::InstrType::CM_POP ||
                      t == zcmp::InstrType::CM_POPRETZ ||
                      t == zcmp::InstrType::CM_POPRET);
            }
        }
        {
            zcmt::opgen::OpcodeGenerator g(521);
            zcmt::Decoder dec;
            g.enable_group(zcmt::opgen::groups::ALL, false);
            g.enable_group(zcmt::opgen::type_bit(zcmt::opgen::InstrType::CM_JALT));
            for (int k = 0; k < 200; k++)
                CHECK(dec.decode(g.generate_random()).type == zcmt::InstrType::CM_JALT);
        }
        PASS();
    }
    {
        TEST("RV32C hint mask: restricted hints; mixed falls back to canonical");
        rv32c::opgen::OpcodeGenerator g(511);
        rv32c::Decoder dec;
        g.enable_group(rv32c::opgen::groups::ALL, false);
        g.enable_group(rv32c::opgen::hint_bit(rv32c::opgen::HintType::C_LUI_X0) |
            rv32c::opgen::hint_bit(rv32c::opgen::HintType::C_ADDI_X0));
        for (int k = 0; k < 2000; k++) {
            auto d = dec.decode(g.generate_hint());
            CHECK((d.type == rv32c::InstrType::C_LUI && d.rd == 0) ||
                  (d.type == rv32c::InstrType::C_NOP));
        }
        // Canonical-only mask: generate_mixed's hint path must fall back
        // to canonical types (never emits a HINT).
        g.enable_group(rv32c::opgen::groups::ALL, false);
        g.enable_group(rv32c::opgen::groups::C_FLOW);
        for (int k = 0; k < 2000; k++) {
            uint16_t w = g.generate_mixed(0.9);
            CHECK(!is_c_hint(w));
            auto t = dec.decode(w).type;
            CHECK(t == rv32c::InstrType::C_JAL || t == rv32c::InstrType::C_J ||
                  t == rv32c::InstrType::C_BEQZ || t == rv32c::InstrType::C_BNEZ ||
                  t == rv32c::InstrType::C_JR || t == rv32c::InstrType::C_JALR);
        }
        PASS();
    }
    {
        TEST("Default and explicit ALL masks produce identical streams");
        {
            rv32i::opgen::OpcodeGenerator a(512), b(512);
            b.enable_group(rv32i::opgen::groups::ALL);
            for (int k = 0; k < 1000; k++)
                CHECK_EQ(a.generate_random(), b.generate_random());
        }
        {
            rv32c::opgen::OpcodeGenerator a(513), b(513);
            b.enable_group(rv32c::opgen::groups::ALL);
            for (int k = 0; k < 500; k++) {
                CHECK_EQ(a.generate_random(), b.generate_random());
                CHECK_EQ(a.generate_hint(), b.generate_hint());
            }
        }
        {
            rv32f::opgen::OpcodeGenerator a(514), b(514);
            b.enable_group(rv32f::opgen::groups::ALL);
            for (int k = 0; k < 500; k++)
                CHECK_EQ(a.generate_random(), b.generate_random());
        }
        {
            rv32m::opgen::OpcodeGenerator a(515), b(515);
            b.enable_group(rv32m::opgen::groups::ALL);
            for (int k = 0; k < 200; k++)
                CHECK_EQ(a.generate_random(), b.generate_random());
        }
        {
            zcb::opgen::OpcodeGenerator a(522), b(522);
            b.enable_group(zcb::opgen::groups::ALL);
            for (int k = 0; k < 500; k++)
                CHECK_EQ(a.generate_random(), b.generate_random());
        }
        {
            zcmp::opgen::OpcodeGenerator a(523), b(523);
            b.enable_group(zcmp::opgen::groups::ALL);
            for (int k = 0; k < 500; k++)
                CHECK_EQ(a.generate_random(), b.generate_random());
        }
        {
            zcmt::opgen::OpcodeGenerator a(524), b(524);
            b.enable_group(zcmt::opgen::groups::ALL);
            for (int k = 0; k < 500; k++)
                CHECK_EQ(a.generate_random(), b.generate_random());
        }
        PASS();
    }
    {
        TEST("Empty enable mask is legalized back to ALL");
        rv32i::opgen::OpcodeGenerator g(516);
        rv32i::Decoder dec;
        g.enable_group(rv32i::opgen::groups::ALL, false);
        std::set<int> types;
        for (int k = 0; k < 2000; k++)
            types.insert((int)dec.decode(g.generate_random()).type);
        CHECK(types.size() > 20);   // full space, not an empty/hung stream
        PASS();
    }
    {
        TEST("Auxiliary selectors honor the mask and fall back gracefully");
        rv32i::opgen::OpcodeGenerator g(517);
        rv32i::Decoder dec;
        g.enable_group(rv32i::opgen::groups::ALL, false);
        g.enable_group(rv32i::opgen::groups::LOADS |
                           rv32i::opgen::groups::STORES);
        // generate_alu()/generate_branch() have no enabled type in their
        // lists: they must fall back to generate_random() (loads/stores).
        for (int k = 0; k < 500; k++) {
            auto t = dec.decode(g.generate_alu()).type;
            CHECK(t == rv32i::InstrType::LB || t == rv32i::InstrType::LH ||
                  t == rv32i::InstrType::LW || t == rv32i::InstrType::LBU ||
                  t == rv32i::InstrType::LHU || t == rv32i::InstrType::SB ||
                  t == rv32i::InstrType::SH || t == rv32i::InstrType::SW);
            auto t2 = dec.decode(g.generate_branch()).type;
            CHECK(t2 == rv32i::InstrType::LB || t2 == rv32i::InstrType::LH ||
                  t2 == rv32i::InstrType::LW || t2 == rv32i::InstrType::LBU ||
                  t2 == rv32i::InstrType::LHU || t2 == rv32i::InstrType::SB ||
                  t2 == rv32i::InstrType::SH || t2 == rv32i::InstrType::SW);
        }
        PASS();
    }
    {
        TEST("Group mask constants cover exactly their members");
        namespace ig = rv32i::opgen::groups;
        CHECK_EQ(popcount64(ig::LOADS), 5u);
        CHECK_EQ(popcount64(ig::STORES), 3u);
        CHECK_EQ(popcount64(ig::BRANCHES), 6u);
        CHECK_EQ(popcount64(ig::ALU_IMM), 6u);
        CHECK_EQ(popcount64(ig::SHIFTS), 6u);
        CHECK_EQ(popcount64(ig::ALU_REG), 7u);
        CHECK_EQ(popcount64(ig::LOADS & ig::STORES), 0u);
        for (int t = 0; t < 40; t++)
            CHECK(ig::ALL & rv32i::opgen::type_bit((rv32i::opgen::InstrType)t));
        CHECK_EQ(popcount64(rv32m::opgen::groups::MULTIPLY), 4u);
        CHECK_EQ(popcount64(rv32m::opgen::groups::DIVIDE), 4u);
        CHECK_EQ(popcount64(rv32f::opgen::groups::FMA), 4u);
        CHECK_EQ(popcount64(rv32c::opgen::groups::C_FLOW), 6u);
        CHECK_EQ(popcount64(rv32c::opgen::groups::HINTS), 10u);
        CHECK_EQ(popcount64(rv32c::opgen::groups::C_ALU), 16u);
        CHECK_EQ(popcount64(rv32c::opgen::groups::C_TYPES &
                            rv32c::opgen::groups::HINTS), 0u);
        CHECK_EQ(popcount64(zbb::opgen::groups::COUNT_OPS), 3u);
        CHECK_EQ(popcount64(zbs::opgen::groups::EXTRACT), 2u);
        CHECK_EQ(popcount64(zcb::opgen::groups::MEM), 5u);
        CHECK_EQ(popcount64(zcb::opgen::groups::ALU), 6u);
        CHECK_EQ(popcount64(zcb::opgen::groups::MEM &
                            zcb::opgen::groups::ALU), 0u);
        CHECK_EQ(popcount64(zcmp::opgen::groups::PUSH_POP), 4u);
        CHECK_EQ(popcount64(zcmp::opgen::groups::MOVE), 2u);
        PASS();
    }
    {
        TEST("Disabling all named groups/types never hangs; Zbb/Zbs/Zifencei masks");
        // Disabling every named group without clearing groups::ALL previously
        // left upper bits [63:COUNT] set and caused an infinite loop.
        {
            rv32i::opgen::OpcodeGenerator g(601);
            namespace ig = rv32i::opgen::groups;
            g.enable_group(ig::UPPER | ig::JUMPS | ig::BRANCHES | ig::LOADS |
                           ig::STORES | ig::ALU_IMM | ig::SHIFTS | ig::ALU_REG |
                           ig::FENCE_OP | ig::SYSTEM, false);
            rv32i::Decoder dec;
            for (int k = 0; k < 200; k++)
                CHECK(dec.decode(g.generate_random()).type != rv32i::InstrType::ILLEGAL);
        }
        {
            zbb::opgen::OpcodeGenerator g(602);
            zbb::Decoder dec;
            g.enable_group(zbb::opgen::groups::ALL, false);
            g.enable_group(zbb::opgen::groups::BYTE_OPS);
            for (int k = 0; k < 200; k++) {
                // generate_logical() has no enabled members -> falls back to BYTE_OPS
                auto t = dec.decode(g.generate_logical()).type;
                CHECK(t == zbb::InstrType::ORC_B || t == zbb::InstrType::REV8);
            }
            // Disable all named groups individually -> legalizes to all
            g.enable_group(zbb::opgen::groups::ALL, true);
            g.enable_group(zbb::opgen::groups::LOGIC_NEG | zbb::opgen::groups::COUNT_OPS |
                           zbb::opgen::groups::MINMAX | zbb::opgen::groups::EXTEND |
                           zbb::opgen::groups::ROTATE | zbb::opgen::groups::BYTE_OPS, false);
            CHECK(dec.decode(g.generate_random()).type != zbb::InstrType::ILLEGAL);
        }
        {
            zbs::opgen::OpcodeGenerator g(603);
            zbs::Decoder dec;
            g.enable_group(zbs::opgen::groups::ALL, false);
            g.enable_group(zbs::opgen::groups::EXTRACT);
            for (int k = 0; k < 200; k++) {
                auto t = dec.decode(g.generate_set_clear()).type;
                CHECK(t == zbs::InstrType::BEXT || t == zbs::InstrType::BEXTI);
            }
        }
        {
            zifencei::opgen::OpcodeGenerator g(604);
            CHECK(g.is_enabled(zifencei::opgen::InstrType::FENCE_I));
            g.enable_group(zifencei::opgen::groups::ALL, false);
            CHECK(!g.is_enabled(zifencei::opgen::InstrType::FENCE_I));
            g.enable(zifencei::opgen::InstrType::FENCE_I, true);
            CHECK(g.is_enabled(zifencei::opgen::InstrType::FENCE_I));
            // Also verify zifencei::Executor accepts capturing lambdas
            zifencei::Executor ex;
            int fired = 0;
            ex.set_fence_callback([&]() { fired++; });
            zifencei::Decoder dec;
            CHECK(ex.execute(dec.decode(g.generate_random())).valid);
            CHECK_EQ(fired, 1);
        }
        {
            illegal_opgen::ClassGenerator g(605);
            namespace ig = illegal_opgen::groups;
            g.enable_group(ig::CANONICAL | ig::BASE | ig::CSR | ig::FP |
                           ig::AMO | ig::COMPRESSED, false);
            const illegal_opgen::ClassInfo* info = nullptr;
            (void)g.generate_random(info);
            CHECK(info != nullptr);
        }
        PASS();
    }
    {
        TEST("Illegal-opgen ClassGenerator mask filters classes");
        illegal_opgen::ClassGenerator g(518);
        const illegal_opgen::ClassInfo* info = nullptr;
        rv32c::Decoder cdec;
        g.enable_group(illegal_opgen::groups::ALL, false);
        g.enable_group(illegal_opgen::groups::COMPRESSED);
        for (int k = 0; k < 2000; k++) {
            uint32_t op = g.generate_random(info);
            CHECK(info->compressed);
            CHECK(cdec.decode((uint16_t)(op & 0xFFFF)).type ==
                  rv32c::InstrType::ILLEGAL);
        }
        g.enable_group(illegal_opgen::groups::ALL, false);
        g.enable_group(illegal_opgen::groups::CANONICAL);
        std::set<std::string> names;
        for (int k = 0; k < 200; k++) {
            g.generate_random(info);
            names.insert(info->name);
        }
        for (auto& n : names)
            CHECK(n == "all-zeros" || n == "all-ones" ||
                  n == "reserved major opcode");
        PASS();
    }
}

// ============================================================================
// N. Illegal-opcode stimulus
//
// Every encoding produced by riscv_illegal_opgen.hpp is invalid per the
// spec's encoding tables (independent of the model's decoders) and must
// trap with cause 2, xtval = instruction bits, xepc = faulting pc, and
// no architectural side effects. The full 16-bit parcel space is swept
// exhaustively, with an explicit whitelist of HINT encodings that must
// execute as NOPs. The config matrix checks that encodings valid with an
// extension enabled become illegal when it is disabled.
// ============================================================================

// Check the full trap contract for one injected encoding on a fresh CPU.
// Returns false (printing diagnostics) on any violation.
static bool check_illegal(System& sys, uint32_t op, bool compressed,
                          const char* context) {
    const uint32_t TRAP_PC = 0x40, TVEC = 0x200;
    sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, TVEC);
    for (int i = 1; i < 32; i++) sys.cpu.regs.write(i, TRAP_PC + i * 4);
    sys.cpu.csrs.write(zicsr::csr_addr::FCSR, 0xA5);   // flags + frm preset
    for (uint32_t a = 0; a < 0x40; a += 4)
        sys.memory.write32(a, 0xDEAD0000u + a);        // store sentinel
    sys.cpu.pc = TRAP_PC;

    auto r = sys.cpu.step(sys.memory, op);

    uint32_t expected_mtval = compressed ? (op & 0xFFFFu) : op;
    bool ok = r.trap &&
              r.trap_cause == exception::ILLEGAL_INSTRUCTION &&
              r.trap_value == expected_mtval &&
              sys.cpu.csrs.get(zicsr::csr_addr::MCAUSE) ==
                  exception::ILLEGAL_INSTRUCTION &&
              sys.cpu.csrs.get(zicsr::csr_addr::MEPC) == TRAP_PC &&
              sys.cpu.pc == TVEC &&
              sys.cpu.csrs.read(zicsr::csr_addr::FCSR) == 0xA5u &&
              !sys.cpu.reservation.has_reservation();
    if (ok) {
        for (int i = 1; i < 32 && ok; i++)
            ok = (sys.cpu.regs.read(i) == TRAP_PC + i * 4);
        for (uint32_t a = 0; a < 0x40 && ok; a += 4)
            ok = (sys.memory.read32(a) == 0xDEAD0000u + a);
        ok = ok && sys.cpu.fregs.read_bits(0) == 0 &&
                   sys.cpu.fregs.read_bits(17) == 0;
    }
    if (!ok) {
        printf("FAIL\n        %s: encoding 0x%08X -> trap=%d cause=%u "
               "mtval=0x%X pc=0x%X\n",
               context, op, r.trap, r.trap_cause, r.trap_value, sys.cpu.pc);
    }
    return ok;
}

static void test_illegal_opcodes() {
    printf("N. Illegal-opcode stimulus\n");

    {
        TEST("Constructed illegal encodings all trap precisely, side-effect free");
        size_t n_classes;
        auto* table = illegal_opgen::classes(n_classes);
        illegal_opgen::RNG rng(201);
        for (size_t c = 0; c < n_classes; c++) {
            for (int k = 0; k < 300; k++) {
                System sys(4096);
                uint32_t op = table[c].gen(rng);
                CHECK(check_illegal(sys, op, table[c].compressed, table[c].name));
            }
        }
        PASS();
    }

    {
        TEST("16-bit parcel sweep: precise trap contract for all 65536 encodings");
        System sys(4096);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200u);
        for (uint32_t p = 0; p < 65536; p++) {
            for (int i = 1; i < 32; i++) sys.cpu.regs.write(i, 0x100 + i * 4);
            sys.cpu.pc = 0x40;
            auto r = sys.cpu.step(sys.memory, p);
            if (!r.trap) continue;               // valid instruction / HINT
            // Legitimate trap causes for arbitrary parcels: illegal (2),
            // breakpoint (3, c.ebreak), misaligned data (4/6), data access
            // fault (5/7), ecall from M (11, parcel 0x0073).
            CHECK(r.trap_cause == 2 || r.trap_cause == 3 ||
                  r.trap_cause == 4 || r.trap_cause == 5 ||
                  r.trap_cause == 6 || r.trap_cause == 7 ||
                  r.trap_cause == 11);
            if (r.trap_cause == exception::ILLEGAL_INSTRUCTION) {
                CHECK_EQ(r.trap_value, p);       // mtval = faulting parcel
                for (int i = 1; i < 32; i++)     // no register side effects
                    CHECK_EQ(sys.cpu.regs.read(i), 0x100u + i * 4);
            }
        }
        PASS();
    }

    {
        TEST("Compressed HINT encodings execute as NOPs (whitelist)");
        // Per the C spec these are valid HINTs, not illegal instructions.
        const uint16_t hints[] = {
            0x0001,   // c.nop
            0x0005,   // c.addi x0, 1
            0x107D,   // c.addi x0, -1
            0x4005,   // c.li x0, 1
            0x6005,   // c.lui x0, 1     (HINT; was mis-trapped before the fix)
            0x707D,   // c.lui x0, -1    (HINT)
            0x8006,   // c.mv x0, x1
            0x0006,   // c.slli x0, 1
            0x0082,   // c.slli x1, 0    (c.slli64 HINT)
            0x8001,   // c.srli x8, 0    (c.srli64 HINT)
            0x8401,   // c.srai x8, 0    (c.srai64 HINT)
        };
        for (uint16_t h : hints) {
            System sys(4096);
            sys.cpu.pc = 0x40;
            auto r = sys.cpu.step(sys.memory, h);
            if (r.trap) {
                printf("FAIL\n        HINT 0x%04X trapped (cause %u)\n",
                       h, r.trap_cause);
                g_failures++;
                return;
            }
        }
        PASS();
    }

    {
        TEST("Reserved compressed spot checks trap with mtval = parcel");
        const uint16_t bad[] = {
            0x0000,   // canonical illegal
            0x6101,   // c.addi16sp nzimm = 0
            0x6001,   // c.lui x0, 0 (nzimm = 0)
            0x4002,   // c.lwsp x0, 0(sp)
            0x8002,   // c.jr x0
        };
        for (uint16_t b : bad) {
            System sys(4096);
            sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200u);
            sys.cpu.pc = 0x40;
            auto r = sys.cpu.step(sys.memory, b);
            CHECK(r.trap);
            CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
            CHECK_EQ(r.trap_value, (uint32_t)b);
        }
        PASS();
    }

    {
        TEST("Disabled extensions make their encodings illegal (config matrix)");
        // Each case: valid stimulus from the extension's own opgen must
        // trap as illegal on a CPU with that extension disabled.

        // C disabled: every compressed encoding is illegal (mtval = parcel)
        {
            CPUConfig cfg; cfg.enable_c_extension = false;
            rv32c::opgen::OpcodeGenerator g(301);
            for (int k = 0; k < 400; k++) {
                System sys(4096, cfg);
                uint16_t op = g.generate_random();
                sys.cpu.pc = 0x40;
                auto r = sys.cpu.step(sys.memory, op);
                CHECK(r.trap);
                CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
                CHECK_EQ(r.trap_value, (uint32_t)op);
            }
        }
        // F disabled: FP and compressed-FP encodings are illegal
        {
            CPUConfig cfg; cfg.enable_f_extension = false;
            rv32f::opgen::OpcodeGenerator g(302);
            for (int k = 0; k < 400; k++) {
                System sys(4096, cfg);
                uint32_t op = g.generate_random();
                CHECK(check_illegal(sys, op, false, "F disabled"));
            }
            rv32fc::opgen::OpcodeGenerator gc(303);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                uint16_t op = gc.generate_random();
                sys.cpu.pc = 0x40;
                auto r = sys.cpu.step(sys.memory, op);
                CHECK(r.trap);
                CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
            }
        }
        // M / A disabled
        {
            CPUConfig cfg; cfg.enable_m_extension = false;
            rv32m::opgen::OpcodeGenerator g(304);
            for (int k = 0; k < 300; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "M disabled"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_a_extension = false;
            rv32a::opgen::OpcodeGenerator g(305);
            for (int k = 0; k < 300; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "A disabled"));
            }
        }
        // Zicsr disabled
        {
            CPUConfig cfg; cfg.enable_zicsr = false;
            zicsr::opgen::OpcodeGenerator g(306);
            for (int k = 0; k < 300; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "Zicsr disabled"));
            }
        }
        // Zifencei disabled: FENCE.I (incl. nonzero ignored fields) illegal
        {
            CPUConfig cfg; cfg.enable_zifencei = false;
            zifencei::opgen::OpcodeGenerator g(307);
            g.set_standard_only(false);
            for (int k = 0; k < 100; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "Zifencei disabled"));
            }
        }
        // Zba / Zbb / Zbs / Zicond disabled
        {
            CPUConfig cfg; cfg.enable_zba = false;
            zba::opgen::OpcodeGenerator g(308);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "Zba disabled"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_zbb = false;
            zbb::opgen::OpcodeGenerator g(309);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "Zbb disabled"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_zbs = false;
            zbs::opgen::OpcodeGenerator g(310);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "Zbs disabled"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_zicond = false;
            zicond::opgen::OpcodeGenerator g(311);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), false, "Zicond disabled"));
            }
        }
        // Zcb / Zcmp / Zcmt disabled
        {
            CPUConfig cfg; cfg.enable_zcb = false;
            zcb::opgen::OpcodeGenerator g(313);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), true, "Zcb disabled"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_zcmp = false;
            zcmp::opgen::OpcodeGenerator g(314);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), true, "Zcmp disabled"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_zcmt = false;
            zcmt::opgen::OpcodeGenerator g(315);
            for (int k = 0; k < 200; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate_random(), true, "Zcmt disabled"));
            }
        }
        // Zcb prerequisite gating: c.mul requires M, the sign/zero
        // extends (except c.zext.b) require Zbb.
        {
            CPUConfig cfg; cfg.enable_m_extension = false;
            zcb::opgen::OpcodeGenerator g(316);
            for (int k = 0; k < 100; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate(zcb::opgen::InstrType::C_MUL),
                                    true, "c.mul without M"));
            }
        }
        {
            CPUConfig cfg; cfg.enable_zbb = false;
            zcb::opgen::OpcodeGenerator g(317);
            for (int k = 0; k < 100; k++) {
                System sys(4096, cfg);
                CHECK(check_illegal(sys, g.generate(zcb::opgen::InstrType::C_SEXT_B),
                                    true, "c.sext.b without Zbb"));
                System sys2(4096, cfg);
                CHECK(check_illegal(sys2, g.generate(zcb::opgen::InstrType::C_ZEXT_H),
                                    true, "c.zext.h without Zbb"));
                System sys3(4096, cfg);
                CHECK(check_illegal(sys3, g.generate(zcb::opgen::InstrType::C_SEXT_H),
                                    true, "c.sext.h without Zbb"));
            }
        }
        PASS();
    }

    {
        TEST("SRET/SFENCE.VMA legality follows the S-mode configuration");
        // Default (no S-mode): both are illegal encodings here.
        {
            System sys(4096);
            CHECK(check_illegal(sys, 0x10200073u, false, "SRET, no S-mode"));
        }
        {
            System sys(4096);
            CHECK(check_illegal(sys, 0x12000073u, false, "SFENCE.VMA, no S-mode"));
        }
        // With S-mode: SFENCE.VMA executes as a NOP in M-mode, and SRET
        // performs the privilege transition to SPP (here: U).
        {
            CPUConfig cfg;
            cfg.enable_s_mode = true;
            cfg.enable_u_mode = true;
            auto sys = make_sys(4096, cfg);
            sys.cpu.pc = 0x40;
            auto r = sys.cpu.step(sys.memory, 0x12000073u);   // sfence.vma
            CHECK(!r.trap);
            CHECK_EQ(sys.cpu.pc, 0x44u);

            sys.cpu.csrs.write(zicsr::csr_addr::SEPC, 0x80u);
            sys.cpu.pc = 0x40;
            r = sys.cpu.step(sys.memory, 0x10200073u);        // sret (SPP=0)
            CHECK(!r.trap);
            CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::USER);
            CHECK_EQ(sys.cpu.pc, 0x80u);
        }
        PASS();
    }

    {
        TEST("Random 32-bit words: precise trap contract (robustness)");
        std::mt19937 rng(312);
        System sys(4096);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x200u);
        for (int k = 0; k < 20000; k++) {
            uint32_t op = rng();
            for (int i = 1; i < 32; i++) sys.cpu.regs.write(i, 0x100 + i * 4);
            sys.cpu.pc = 0x40;
            auto r = sys.cpu.step(sys.memory, op);
            if (!r.trap) continue;
            CHECK(r.trap_cause == 2 || r.trap_cause == 3 ||
                  r.trap_cause == 4 || r.trap_cause == 5 ||
                  r.trap_cause == 6 || r.trap_cause == 7 ||
                  r.trap_cause == 11);
            if (r.trap_cause == exception::ILLEGAL_INSTRUCTION) {
                bool compressed = ((op & 0x3) != 0x3);
                CHECK_EQ(r.trap_value, compressed ? (op & 0xFFFFu) : op);
                for (int i = 1; i < 32; i++)
                    CHECK_EQ(sys.cpu.regs.read(i), 0x100u + i * 4);
            }
        }
        PASS();
    }
}

// ============================================================================
// O. Semantic & corner-case completeness
//    (RV32I, RV32M, RV32A, RV32C, Zbb/Zbs, SoftFloat matrix, Priv/CSR/Zc)
// ============================================================================

// Helper bus that faults on writes to a configurable read-only range.
class ReadOnlyRegionBus : public SimpleMemory {
    uint32_t ro_start_, ro_end_;
public:
    ReadOnlyRegionBus(size_t sz, uint32_t ro_start, uint32_t ro_end)
        : SimpleMemory(sz), ro_start_(ro_start), ro_end_(ro_end) {}
    void write8(uint32_t a, uint8_t d) override {
        if (a >= ro_start_ && a < ro_end_) throw BusFault(a);
        SimpleMemory::write8(a, d);
    }
    void write16(uint32_t a, uint16_t d) override {
        if (a >= ro_start_ && a < ro_end_) throw BusFault(a);
        SimpleMemory::write16(a, d);
    }
    void write32(uint32_t a, uint32_t d) override {
        if (a >= ro_start_ && a < ro_end_) throw BusFault(a);
        SimpleMemory::write32(a, d);
    }
};

static void test_rv32i_semantics() {
    printf("O1. RV32I execution semantics\n");
    using namespace rv32i::opgen;

    {
        TEST("RV32I ALU R/I ops: arithmetic, logic, signed/unsigned SLT, x0 discard");
        auto sys = make_sys();
        sys.cpu.regs.write(1, 0x80000000u);   // INT32_MIN
        sys.cpu.regs.write(2, 0x7FFFFFFFu);   // INT32_MAX
        sys.cpu.regs.write(3, 0x00000005u);
        auto step_op = [&](uint32_t op) {
            sys.cpu.pc = 0;
            auto r = sys.cpu.step(sys.memory, op);
            CHECK(!r.trap);
        };
        // ADD wrap, SUB, XOR, OR, AND
        step_op(encode_r_type(0x00, 2, 1, 0b000, 4, opcode::OP)); // ADD -> 0xFFFFFFFF
        CHECK_EQ(sys.cpu.regs.read(4), 0xFFFFFFFFu);
        step_op(encode_r_type(0x20, 2, 1, 0b000, 4, opcode::OP)); // SUB -> 1
        CHECK_EQ(sys.cpu.regs.read(4), 1u);
        step_op(encode_r_type(0x00, 2, 1, 0b100, 4, opcode::OP)); // XOR -> 0xFFFFFFFF
        CHECK_EQ(sys.cpu.regs.read(4), 0xFFFFFFFFu);
        step_op(encode_r_type(0x00, 2, 1, 0b110, 4, opcode::OP)); // OR  -> 0xFFFFFFFF
        CHECK_EQ(sys.cpu.regs.read(4), 0xFFFFFFFFu);
        step_op(encode_r_type(0x00, 2, 1, 0b111, 4, opcode::OP)); // AND -> 0
        CHECK_EQ(sys.cpu.regs.read(4), 0u);
        // SLT vs SLTU at signed/unsigned boundary
        step_op(encode_r_type(0x00, 2, 1, 0b010, 4, opcode::OP)); // SLT(-2^31 < 2^31-1) -> 1
        CHECK_EQ(sys.cpu.regs.read(4), 1u);
        step_op(encode_r_type(0x00, 2, 1, 0b011, 4, opcode::OP)); // SLTU(0x80000000 < 0x7FFFFFFF) -> 0
        CHECK_EQ(sys.cpu.regs.read(4), 0u);
        // SLTI / SLTIU (SLTIU sign-extends imm12 = -1 -> 0xFFFFFFFF before unsigned compare)
        step_op(encode_i_type(0xFFFu, 3, 0b010, 4, opcode::OP_IMM)); // SLTI(5 < -1) -> 0
        CHECK_EQ(sys.cpu.regs.read(4), 0u);
        step_op(encode_i_type(0xFFFu, 3, 0b011, 4, opcode::OP_IMM)); // SLTIU(5 < 0xFFFFFFFF) -> 1
        CHECK_EQ(sys.cpu.regs.read(4), 1u);
        // XORI / ORI / ANDI / ADDI with negative imm12
        step_op(encode_i_type(0xFFFu, 3, 0b100, 4, opcode::OP_IMM)); // XORI 5, -1 -> ~5
        CHECK_EQ(sys.cpu.regs.read(4), ~5u);
        step_op(encode_i_type(0xFF0u, 3, 0b110, 4, opcode::OP_IMM)); // ORI 5, -16 -> 0xFFFFFFF5
        CHECK_EQ(sys.cpu.regs.read(4), 0xFFFFFFF5u);
        step_op(encode_i_type(0xFFEu, 3, 0b111, 4, opcode::OP_IMM)); // ANDI 5, -2 -> 4
        CHECK_EQ(sys.cpu.regs.read(4), 4u);
        step_op(encode_i_type(0xFFFu, 0, 0b000, 0, opcode::OP_IMM)); // ADDI x0, x0, -1 -> x0==0
        CHECK_EQ(sys.cpu.regs.read(0), 0u);
        PASS();
    }
    {
        TEST("RV32I shifts: SLL/SRL/SRA/SLLI/SRLI/SRAI (shamt 0, 31, rs2>=32 mask)");
        auto sys = make_sys();
        sys.cpu.regs.write(1, 0x80000001u);
        sys.cpu.regs.write(2, 32u);           // low 5 bits = 0
        sys.cpu.regs.write(3, 35u);           // low 5 bits = 3
        sys.cpu.regs.write(4, 31u);
        auto step_op = [&](uint32_t op) {
            sys.cpu.pc = 0;
            CHECK(!sys.cpu.step(sys.memory, op).trap);
        };
        // rs2 = 32 -> shift by 0
        step_op(encode_r_type(0x00, 2, 1, 0b001, 5, opcode::OP)); // SLL
        CHECK_EQ(sys.cpu.regs.read(5), 0x80000001u);
        step_op(encode_r_type(0x00, 2, 1, 0b101, 5, opcode::OP)); // SRL
        CHECK_EQ(sys.cpu.regs.read(5), 0x80000001u);
        step_op(encode_r_type(0x20, 2, 1, 0b101, 5, opcode::OP)); // SRA
        CHECK_EQ(sys.cpu.regs.read(5), 0x80000001u);
        // rs2 = 35 -> shift by 3
        step_op(encode_r_type(0x00, 3, 1, 0b001, 5, opcode::OP)); // SLL by 3
        CHECK_EQ(sys.cpu.regs.read(5), 0x00000008u);
        step_op(encode_r_type(0x00, 3, 1, 0b101, 5, opcode::OP)); // SRL by 3
        CHECK_EQ(sys.cpu.regs.read(5), 0x10000000u);
        step_op(encode_r_type(0x20, 3, 1, 0b101, 5, opcode::OP)); // SRA by 3
        CHECK_EQ(sys.cpu.regs.read(5), 0xF0000000u);
        // Immediate shifts by 0 and 31
        step_op(encode_i_type(31u, 1, 0b001, 5, opcode::OP_IMM));         // SLLI 31
        CHECK_EQ(sys.cpu.regs.read(5), 0x80000000u);
        step_op(encode_i_type(31u, 1, 0b101, 5, opcode::OP_IMM));         // SRLI 31
        CHECK_EQ(sys.cpu.regs.read(5), 0x00000001u);
        step_op(encode_i_type(0x400u | 31u, 1, 0b101, 5, opcode::OP_IMM));// SRAI 31
        CHECK_EQ(sys.cpu.regs.read(5), 0xFFFFFFFFu);
        PASS();
    }
    {
        TEST("RV32I loads/stores: LB/LH/LW/LBU/LHU sign-ext and SB/SH/SW lanes");
        auto sys = make_sys();
        sys.cpu.regs.write(1, 0x100u);
        sys.cpu.regs.write(2, 0xAABB8085u);
        auto step_op = [&](uint32_t op) {
            sys.cpu.pc = 0;
            CHECK(!sys.cpu.step(sys.memory, op).trap);
        };
        step_op(encode_s_type(0, 2, 1, 0b010, opcode::STORE)); // SW
        CHECK_EQ(sys.memory.read32(0x100), 0xAABB8085u);
        step_op(encode_i_type(0, 1, 0b000, 3, opcode::LOAD));  // LB -> 0xFFFFFF85
        CHECK_EQ(sys.cpu.regs.read(3), 0xFFFFFF85u);
        step_op(encode_i_type(0, 1, 0b100, 3, opcode::LOAD));  // LBU -> 0x00000085
        CHECK_EQ(sys.cpu.regs.read(3), 0x00000085u);
        step_op(encode_i_type(0, 1, 0b001, 3, opcode::LOAD));  // LH -> 0xFFFF8085
        CHECK_EQ(sys.cpu.regs.read(3), 0xFFFF8085u);
        step_op(encode_i_type(0, 1, 0b101, 3, opcode::LOAD));  // LHU -> 0x00008085
        CHECK_EQ(sys.cpu.regs.read(3), 0x00008085u);
        step_op(encode_i_type(0, 1, 0b010, 3, opcode::LOAD));  // LW
        CHECK_EQ(sys.cpu.regs.read(3), 0xAABB8085u);
        // SB/SH overwrite only targeted lanes
        sys.cpu.regs.write(4, 0x12345678u);
        step_op(encode_s_type(1, 4, 1, 0b000, opcode::STORE)); // SB at +1 -> byte 0x78
        CHECK_EQ(sys.memory.read32(0x100), 0xAABB7885u);
        step_op(encode_s_type(2, 4, 1, 0b001, opcode::STORE)); // SH at +2 -> half 0x5678
        CHECK_EQ(sys.memory.read32(0x100), 0x56787885u);
        PASS();
    }
    {
        TEST("RV32I branches (all 6) & not-taken misaligned branch does not trap");
        CPUConfig cfg;
        cfg.enable_c_extension = false; // IALIGN=32
        auto sys = make_sys(4096, cfg);
        sys.cpu.regs.write(1, 0x80000000u);   // signed min, large unsigned
        sys.cpu.regs.write(2, 0x7FFFFFFFu);   // signed max, smaller unsigned
        sys.cpu.regs.write(3, 0x80000000u);
        auto chk_br = [&](uint32_t f3, uint32_t rs1, uint32_t rs2, int32_t off,
                          bool expect_taken, bool expect_trap = false) {
            sys.cpu.pc = 0x40;
            auto r = sys.cpu.step(sys.memory,
                                  encode_b_type(static_cast<uint32_t>(off), rs2, rs1, f3, opcode::BRANCH));
            CHECK_EQ(r.trap, expect_trap);
            if (!expect_trap) {
                CHECK_EQ(r.branch_taken, expect_taken);
                CHECK_EQ(sys.cpu.pc, expect_taken ? (0x40u + off) : 0x44u);
            } else {
                CHECK_EQ(r.trap_cause, exception::INSTR_ADDR_MISALIGNED);
                CHECK_EQ(r.trap_value, 0x40u + off);
            }
        };
        chk_br(0b000, 1, 3, 16, true);   // BEQ taken
        chk_br(0b000, 1, 2, 16, false);  // BEQ not taken
        chk_br(0b001, 1, 2, -8, true);   // BNE taken (backward)
        chk_br(0b001, 1, 3, 16, false);  // BNE not taken
        chk_br(0b100, 1, 2, 16, true);   // BLT signed (-2^31 < 2^31-1)
        chk_br(0b100, 2, 1, 16, false);
        chk_br(0b101, 2, 1, 16, true);   // BGE signed
        chk_br(0b101, 1, 3, 16, true);   // BGE equal
        chk_br(0b110, 2, 1, 16, true);   // BLTU unsigned (0x7FFFFFFF < 0x80000000)
        chk_br(0b110, 1, 2, 16, false);
        chk_br(0b111, 1, 2, 16, true);   // BGEU unsigned
        chk_br(0b111, 1, 3, 16, true);   // BGEU equal
        // Not-taken branch to 2-byte misaligned target (+6) MUST NOT trap!
        chk_br(0b000, 1, 2, 6, false, false);
        // Taken branch to 2-byte misaligned target (+6) MUST trap!
        chk_br(0b000, 1, 3, 6, false, true);
        PASS();
    }
    {
        TEST("RV32I LUI/AUIPC/JAL/JALR (odd target bit-0 clear, self-link)");
        auto sys = make_sys();
        sys.cpu.pc = 0x100;
        CHECK(!sys.cpu.step(sys.memory, encode_u_type(0xABCDE000u, 1, opcode::LUI)).trap);
        CHECK_EQ(sys.cpu.regs.read(1), 0xABCDE000u);
        CHECK(!sys.cpu.step(sys.memory, encode_u_type(0x00002000u, 2, opcode::AUIPC)).trap);
        CHECK_EQ(sys.cpu.regs.read(2), 0x00002104u);
        // JAL links pc+4 and jumps
        CHECK(!sys.cpu.step(sys.memory, encode_j_type(0x20u, 1, opcode::JAL)).trap);
        CHECK_EQ(sys.cpu.regs.read(1), 0x10Cu);
        CHECK_EQ(sys.cpu.pc, 0x128u);
        // JALR x1, 3(x1): self-link reads old x1 (0x10C), adds 3 -> 0x10F, clears bit 0 -> 0x10E
        CHECK(!sys.cpu.step(sys.memory, encode_i_type(3u, 1, 0b000, 1, opcode::JALR)).trap);
        CHECK_EQ(sys.cpu.regs.read(1), 0x12Cu);
        CHECK_EQ(sys.cpu.pc, 0x10Eu);
        PASS();
    }
}

static void test_rv32m_semantics() {
    printf("O2. RV32M multiply/divide semantics\n");

    {
        TEST("MUL / MULH / MULHSU / MULHU boundary and sign combinations");
        auto sys = make_sys();
        bool any_trap = false;
        auto run_m = [&](uint32_t op, uint32_t a, uint32_t b) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.regs.write(1, a);
            sys.cpu.regs.write(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            return sys.cpu.regs.read(3);
        };
        // MUL: lower 32 bits
        CHECK_EQ(run_m(rv32m::encode::mul(3, 1, 2), 0x12345678u, 0x9ABCDEF0u),
                 static_cast<uint32_t>(0x12345678ULL * 0x9ABCDEF0ULL));
        CHECK_EQ(run_m(rv32m::encode::mul(3, 1, 2), 0x80000000u, 0xFFFFFFFFu), 0x80000000u);
        // MULH: signed * signed -> upper 32 bits
        CHECK_EQ(run_m(rv32m::encode::mulh(3, 1, 2), 0x80000000u, 0x80000000u), 0x40000000u);
        CHECK_EQ(run_m(rv32m::encode::mulh(3, 1, 2), 0xFFFFFFFFu, 0xFFFFFFFFu), 0x00000000u); // (-1)*(-1)=1
        CHECK_EQ(run_m(rv32m::encode::mulh(3, 1, 2), 0xFFFFFFFFu, 0x00000002u), 0xFFFFFFFFu); // (-1)*2=-2
        CHECK_EQ(run_m(rv32m::encode::mulh(3, 1, 2), 0x7FFFFFFFu, 0x7FFFFFFFu), 0x3FFFFFFFu);
        // MULHSU: signed * unsigned -> upper 32 bits
        // (-1) * 0xFFFFFFFF = -4294967295 = 0xFFFFFFFF00000001 -> high = 0xFFFFFFFF
        CHECK_EQ(run_m(rv32m::encode::mulhsu(3, 1, 2), 0xFFFFFFFFu, 0xFFFFFFFFu), 0xFFFFFFFFu);
        // (-2^31) * 0xFFFFFFFF = -2^63 + 2^31 = 0x8000000080000000 -> high = 0x80000000
        CHECK_EQ(run_m(rv32m::encode::mulhsu(3, 1, 2), 0x80000000u, 0xFFFFFFFFu), 0x80000000u);
        // (+2) * 0x80000000 = 0x100000000 -> high = 1
        CHECK_EQ(run_m(rv32m::encode::mulhsu(3, 1, 2), 2u, 0x80000000u), 1u);
        // MULHU: unsigned * unsigned -> upper 32 bits
        // 0xFFFFFFFF * 0xFFFFFFFF = 0xFFFFFFFE00000001 -> high = 0xFFFFFFFE
        CHECK_EQ(run_m(rv32m::encode::mulhu(3, 1, 2), 0xFFFFFFFFu, 0xFFFFFFFFu), 0xFFFFFFFEu);
        CHECK_EQ(run_m(rv32m::encode::mulhu(3, 1, 2), 0x80000000u, 0x80000000u), 0x40000000u);
        CHECK(!any_trap);
        PASS();
    }
    {
        TEST("DIV / DIVU / REM / REMU: div-by-zero, INT32_MIN/-1 overflow, signs");
        auto sys = make_sys();
        bool any_trap = false;
        auto run_m = [&](uint32_t op, uint32_t a, uint32_t b) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.regs.write(1, a);
            sys.cpu.regs.write(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            return sys.cpu.regs.read(3);
        };
        // Division by zero
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), 42u, 0u), 0xFFFFFFFFu);
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), 0u, 0u), 0xFFFFFFFFu);
        CHECK_EQ(run_m(rv32m::encode::divu(3, 1, 2), 42u, 0u), 0xFFFFFFFFu);
        CHECK_EQ(run_m(rv32m::encode::rem(3, 1, 2), 0xFFFFFFF9u, 0u), 0xFFFFFFF9u);
        CHECK_EQ(run_m(rv32m::encode::remu(3, 1, 2), 0x12345678u, 0u), 0x12345678u);
        // Signed overflow: INT32_MIN / -1 = INT32_MIN, INT32_MIN % -1 = 0
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), 0x80000000u, 0xFFFFFFFFu), 0x80000000u);
        CHECK_EQ(run_m(rv32m::encode::rem(3, 1, 2), 0x80000000u, 0xFFFFFFFFu), 0u);
        // All four sign combinations (truncation toward zero, rem matches dividend sign)
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), 7u, 3u), 2u);
        CHECK_EQ(run_m(rv32m::encode::rem(3, 1, 2), 7u, 3u), 1u);
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), 7u, static_cast<uint32_t>(-3)), static_cast<uint32_t>(-2));
        CHECK_EQ(run_m(rv32m::encode::rem(3, 1, 2), 7u, static_cast<uint32_t>(-3)), 1u);
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), static_cast<uint32_t>(-7), 3u), static_cast<uint32_t>(-2));
        CHECK_EQ(run_m(rv32m::encode::rem(3, 1, 2), static_cast<uint32_t>(-7), 3u), static_cast<uint32_t>(-1));
        CHECK_EQ(run_m(rv32m::encode::div(3, 1, 2), static_cast<uint32_t>(-7), static_cast<uint32_t>(-3)), 2u);
        CHECK_EQ(run_m(rv32m::encode::rem(3, 1, 2), static_cast<uint32_t>(-7), static_cast<uint32_t>(-3)), static_cast<uint32_t>(-1));
        // Unsigned large values
        CHECK_EQ(run_m(rv32m::encode::divu(3, 1, 2), 0xFFFFFFFFu, 2u), 0x7FFFFFFFu);
        CHECK_EQ(run_m(rv32m::encode::remu(3, 1, 2), 0xFFFFFFFFu, 2u), 1u);
        CHECK_EQ(run_m(rv32m::encode::divu(3, 1, 2), 0x80000000u, 0xFFFFFFFFu), 0u);
        CHECK_EQ(run_m(rv32m::encode::remu(3, 1, 2), 0x80000000u, 0xFFFFFFFFu), 0x80000000u);
        CHECK(!any_trap);
        PASS();
    }
}

static void test_rv32a_semantics() {
    printf("O3. RV32A atomic completeness\n");

    {
        TEST("All 9 AMOs (swap/add/xor/and/or/min/max/minu/maxu) + rd==rs1/x0");
        auto sys = make_sys();
        auto test_amo = [&](uint32_t op, uint32_t init_mem, uint32_t rs2_val,
                            uint32_t exp_rd, uint32_t exp_mem) {
            sys.cpu.pc = 0;
            sys.memory.write32(0x100, init_mem);
            sys.cpu.regs.write(1, 0x100u);
            sys.cpu.regs.write(2, rs2_val);
            CHECK(!sys.cpu.step(sys.memory, op).trap);
            CHECK_EQ(sys.cpu.regs.read(3), exp_rd);
            CHECK_EQ(sys.memory.read32(0x100), exp_mem);
        };
        test_amo(rv32a::encode::amoswap_w(3, 2, 1), 0x11111111u, 0x22222222u, 0x11111111u, 0x22222222u);
        test_amo(rv32a::encode::amoadd_w(3, 2, 1),  0xFFFFFFF0u, 0x00000020u, 0xFFFFFFF0u, 0x00000010u);
        test_amo(rv32a::encode::amoxor_w(3, 2, 1),  0xF0F000FFu, 0x0FF00F0Fu, 0xF0F000FFu, 0xFF000FF0u);
        test_amo(rv32a::encode::amoand_w(3, 2, 1),  0xF0F000FFu, 0x0FF00F0Fu, 0xF0F000FFu, 0x00F0000Fu);
        test_amo(rv32a::encode::amoor_w(3, 2, 1),   0xF0F000FFu, 0x0FF00F0Fu, 0xF0F000FFu, 0xFFF00FFFu);
        // Signed vs unsigned min/max extremes
        test_amo(rv32a::encode::amomin_w(3, 2, 1),  0x80000000u, 0x7FFFFFFFu, 0x80000000u, 0x80000000u);
        test_amo(rv32a::encode::amomax_w(3, 2, 1),  0x80000000u, 0x7FFFFFFFu, 0x80000000u, 0x7FFFFFFFu);
        test_amo(rv32a::encode::amominu_w(3, 2, 1), 0x80000000u, 0x7FFFFFFFu, 0x80000000u, 0x7FFFFFFFu);
        test_amo(rv32a::encode::amomaxu_w(3, 2, 1), 0x80000000u, 0x7FFFFFFFu, 0x80000000u, 0x80000000u);
        // rd == rs1 and rd == x0
        sys.memory.write32(0x100, 0x55u);
        sys.cpu.regs.write(1, 0x100u);
        sys.cpu.regs.write(2, 0xAAu);
        sys.cpu.pc = 0;
        CHECK(!sys.cpu.step(sys.memory, rv32a::encode::amoor_w(1, 2, 1)).trap);
        CHECK_EQ(sys.cpu.regs.read(1), 0x55u);
        CHECK_EQ(sys.memory.read32(0x100), 0xFFu);
        sys.cpu.regs.write(1, 0x100u);
        sys.cpu.pc = 0;
        CHECK(!sys.cpu.step(sys.memory, rv32a::encode::amoswap_w(0, 2, 1)).trap);
        CHECK_EQ(sys.cpu.regs.read(0), 0u);
        CHECK_EQ(sys.memory.read32(0x100), 0xAAu);
        PASS();
    }
    {
        TEST("AMO write-fault on read-only memory traps with rd unmodified; SC mismatch clears");
        ReadOnlyRegionBus bus(4096, 0x200, 0x300);
        bus.SimpleMemory::write32(0x200, 0xCAFEBABEu);
        CPU cpu;
        cpu.regs.write(1, 0x200u);
        cpu.regs.write(2, 1u);
        cpu.regs.write(3, 0xDEAD0001u);
        auto r = cpu.step(bus, rv32a::encode::amoadd_w(3, 2, 1));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::STORE_ACCESS_FAULT);
        CHECK_EQ(r.trap_value, 0x200u);
        CHECK_EQ(cpu.regs.read(3), 0xDEAD0001u);  // precise: rd untouched
        CHECK_EQ(bus.read32(0x200), 0xCAFEBABEu);

        // LR at 0x100, SC at 0x104 fails AND clears reservation -> SC at 0x100 also fails
        cpu.reset();
        bus.write32(0x100, 0x11u);
        bus.write32(0x104, 0x22u);
        cpu.regs.write(1, 0x100u);
        cpu.regs.write(2, 0x104u);
        cpu.regs.write(4, 0x99u);
        CHECK(!cpu.step(bus, rv32a::encode::lr_w(3, 1)).trap);
        CHECK_EQ(cpu.regs.read(3), 0x11u);
        CHECK(!cpu.step(bus, rv32a::encode::sc_w(5, 4, 2)).trap);
        CHECK_EQ(cpu.regs.read(5), 1u);   // mismatched address fails
        CHECK_EQ(bus.read32(0x104), 0x22u);
        CHECK(!cpu.step(bus, rv32a::encode::sc_w(6, 4, 1)).trap);
        CHECK_EQ(cpu.regs.read(6), 1u);   // reservation was cleared by failed SC
        CHECK_EQ(bus.read32(0x100), 0x11u);
        PASS();
    }
}

static void test_rv32c_semantics() {
    printf("O4. RV32C execution semantics\n");

    {
        TEST("RV32C memory, immediate, shift, ALU, branch, jump & C.EBREAK");
        auto sys = make_sys();
        auto step_c = [&](uint16_t op, uint32_t pc = 0x100) {
            sys.cpu.pc = pc;
            return sys.cpu.step(sys.memory, op);
        };
        // C.ADDI4SPN x8, sp, 16  (nzuimm=16 -> bit11=1, rd'=0 -> x8)
        sys.cpu.regs.write(2, 0x200u);
        CHECK(!step_c(0x0800u).trap);
        CHECK_EQ(sys.cpu.regs.read(8), 0x210u);
        // C.LI x9, -5 (imm6 = -5 = 0b111011 -> bit12=1, rd=9, bits[6:2]=11011, f3=010, op=01)
        CHECK(!step_c(static_cast<uint16_t>((0b010u << 13) | (1u << 12) | (9u << 7) | (0x1Bu << 2) | 0b01)).trap);
        CHECK_EQ(sys.cpu.regs.read(9), static_cast<uint32_t>(-5));
        // C.ADDI16SP sp, -512 (nzimm[9]=1 -> bit12=1, rd=2, f3=011, op=01 -> 0x7101)
        CHECK(!step_c(0x7101u).trap);
        CHECK_EQ(sys.cpu.regs.read(2), 0x200u - 512u);
        // C.ADDI16SP sp, +496 (0x1F0 -> [9]=0,[8:7]=11,[6]=1,[5]=1,[4]=1 -> 0x617D)
        CHECK(!step_c(0x617Du).trap);
        CHECK_EQ(sys.cpu.regs.read(2), 0x200u - 16u);
        // C.LUI x10, -1 (nzimm6 = 0x3F -> 0xFFFFF000)
        CHECK(!step_c(static_cast<uint16_t>((0b011u << 13) | (1u << 12) | (10u << 7) | (0x1Fu << 2) | 0b01)).trap);
        CHECK_EQ(sys.cpu.regs.read(10), 0xFFFFF000u);
        // C.SWSP x10, 4(sp) and C.LWSP x11, 4(sp)
        sys.cpu.regs.write(2, 0x300u);
        CHECK(!step_c(static_cast<uint16_t>((0b110u << 13) | (1u << 9) | (10u << 2) | 0b10)).trap);
        CHECK_EQ(sys.memory.read32(0x304), 0xFFFFF000u);
        CHECK(!step_c(static_cast<uint16_t>((0b010u << 13) | (11u << 7) | (1u << 4) | 0b10)).trap);
        CHECK_EQ(sys.cpu.regs.read(11), 0xFFFFF000u);
        // C.SLLI x11, 4 -> 0xFFFF0000; C.SRLI x11, 4 -> 0x0FFFF000; C.SRAI x10, 4 -> 0xFFFFFF00
        CHECK(!step_c(static_cast<uint16_t>((11u << 7) | (4u << 2) | 0b10)).trap);
        CHECK_EQ(sys.cpu.regs.read(11), 0xFFFF0000u);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0b00u << 10) | ((11u - 8) << 7) | (4u << 2) | 0b01)).trap);
        CHECK_EQ(sys.cpu.regs.read(11), 0x0FFFF000u);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0b01u << 10) | ((10u - 8) << 7) | (4u << 2) | 0b01)).trap);
        CHECK_EQ(sys.cpu.regs.read(10), 0xFFFFFF00u);
        // C.ANDI x10, -16 -> 0xFFFFFF00 & 0xFFFFFFF0 = 0xFFFFFF00; C.ANDI x10, 0x0F -> 0
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (1u << 12) | (0b10u << 10) | ((10u - 8) << 7) | (0x10u << 2) | 0b01)).trap);
        CHECK_EQ(sys.cpu.regs.read(10), 0xFFFFFF00u);
        // C.SUB / C.XOR / C.OR / C.AND on x8, x9
        sys.cpu.regs.write(8, 0x0Fu);
        sys.cpu.regs.write(9, 0x03u);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0b11u << 10) | (0u << 7) | (0b00u << 5) | (1u << 2) | 0b01)).trap); // C.SUB
        CHECK_EQ(sys.cpu.regs.read(8), 0x0Cu);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0b11u << 10) | (0u << 7) | (0b01u << 5) | (1u << 2) | 0b01)).trap); // C.XOR
        CHECK_EQ(sys.cpu.regs.read(8), 0x0Fu);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0b11u << 10) | (0u << 7) | (0b11u << 5) | (1u << 2) | 0b01)).trap); // C.AND
        CHECK_EQ(sys.cpu.regs.read(8), 0x03u);
        sys.cpu.regs.write(9, 0x30u);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0b11u << 10) | (0u << 7) | (0b10u << 5) | (1u << 2) | 0b01)).trap); // C.OR
        CHECK_EQ(sys.cpu.regs.read(8), 0x33u);
        // C.MV x12, x8 and C.ADD x12, x9
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (0u << 12) | (12u << 7) | (8u << 2) | 0b10)).trap);
        CHECK_EQ(sys.cpu.regs.read(12), 0x33u);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (1u << 12) | (12u << 7) | (9u << 2) | 0b10)).trap);
        CHECK_EQ(sys.cpu.regs.read(12), 0x63u);
        // C.J +8 and C.JAL -4 (links ra = pc + 2)
        // C.J +8: imm[3:1]=100 -> bits[5:3]=100 -> 0xA021
        CHECK(!step_c(0xA021u, 0x100).trap);
        CHECK_EQ(sys.cpu.pc, 0x108u);
        // C.JAL -2 (all imm bits 1 -> 0x3FFD)
        CHECK(!step_c(0x3FFDu, 0x100).trap);
        CHECK_EQ(sys.cpu.regs.read(1), 0x102u);
        CHECK_EQ(sys.cpu.pc, 0xFEu);
        // C.JR x12 with odd address clears bit 0
        sys.cpu.regs.write(12, 0x205u);
        CHECK(!step_c(static_cast<uint16_t>((0b100u << 13) | (12u << 7) | 0b10), 0x100).trap);
        CHECK_EQ(sys.cpu.pc, 0x204u);
        // C.BEQZ / C.BNEZ taken and not-taken (+8 -> bit10=1 -> 0xC401 / 0xE401 for x8)
        sys.cpu.regs.write(8, 0u);
        CHECK(!step_c(0xC401u, 0x100).trap); // C.BEQZ x8, +8 -> taken
        CHECK_EQ(sys.cpu.pc, 0x108u);
        CHECK(!step_c(0xE401u, 0x100).trap); // C.BNEZ x8, +8 -> not taken
        CHECK_EQ(sys.cpu.pc, 0x102u);
        sys.cpu.regs.write(8, 1u);
        CHECK(!step_c(0xE401u, 0x100).trap); // C.BNEZ x8, +8 -> taken
        CHECK_EQ(sys.cpu.pc, 0x108u);
        // C.EBREAK traps with cause 3 and mtval = pc
        auto r = step_c(0x9002u, 0x120);
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::BREAKPOINT);
        CHECK_EQ(r.trap_value, 0x120u);
        PASS();
    }
}

static void test_bitmanip_semantics() {
    printf("O5. Zbb & Zbs complete instruction semantics\n");

    {
        TEST("Zbb: all 18 instructions (logic-neg, count, minmax, ext, rot, byte)");
        auto sys = make_sys();
        bool any_trap = false;
        auto run_op = [&](uint32_t op, uint32_t a, uint32_t b = 0) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.regs.write(1, a);
            sys.cpu.regs.write(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            return sys.cpu.regs.read(3);
        };
        // ANDN, ORN, XNOR
        CHECK_EQ(run_op(zbb::encode::andn(3, 1, 2), 0xF0F000FFu, 0x0FF00F0Fu), 0xF00000F0u);
        CHECK_EQ(run_op(zbb::encode::orn(3, 1, 2),  0xF0F000FFu, 0x0FF00F0Fu), 0xF0FFF0FFu);
        CHECK_EQ(run_op(zbb::encode::xnor(3, 1, 2), 0xF0F000FFu, 0x0FF00F0Fu), 0x00FFF00Fu);
        // CLZ, CTZ, CPOP
        CHECK_EQ(run_op(zbb::encode::clz(3, 1), 0u), 32u);
        CHECK_EQ(run_op(zbb::encode::clz(3, 1), 1u), 31u);
        CHECK_EQ(run_op(zbb::encode::clz(3, 1), 0x80000000u), 0u);
        CHECK_EQ(run_op(zbb::encode::ctz(3, 1), 0u), 32u);
        CHECK_EQ(run_op(zbb::encode::ctz(3, 1), 1u), 0u);
        CHECK_EQ(run_op(zbb::encode::ctz(3, 1), 0x80000000u), 31u);
        CHECK_EQ(run_op(zbb::encode::cpop(3, 1), 0u), 0u);
        CHECK_EQ(run_op(zbb::encode::cpop(3, 1), 0xFFFFFFFFu), 32u);
        CHECK_EQ(run_op(zbb::encode::cpop(3, 1), 0xA5A55A5Au), 16u);
        // MIN, MAX, MINU, MAXU
        CHECK_EQ(run_op(zbb::encode::min(3, 1, 2),  0x80000000u, 0x7FFFFFFFu), 0x80000000u);
        CHECK_EQ(run_op(zbb::encode::max(3, 1, 2),  0x80000000u, 0x7FFFFFFFu), 0x7FFFFFFFu);
        CHECK_EQ(run_op(zbb::encode::minu(3, 1, 2), 0x80000000u, 0x7FFFFFFFu), 0x7FFFFFFFu);
        CHECK_EQ(run_op(zbb::encode::maxu(3, 1, 2), 0x80000000u, 0x7FFFFFFFu), 0x80000000u);
        // SEXT.B, SEXT.H, ZEXT.H
        CHECK_EQ(run_op(zbb::encode::sext_b(3, 1), 0x12345680u), 0xFFFFFF80u);
        CHECK_EQ(run_op(zbb::encode::sext_b(3, 1), 0x1234567Fu), 0x0000007Fu);
        CHECK_EQ(run_op(zbb::encode::sext_h(3, 1), 0x12348001u), 0xFFFF8001u);
        CHECK_EQ(run_op(zbb::encode::sext_h(3, 1), 0x12347FFFu), 0x00007FFFu);
        CHECK_EQ(run_op(zbb::encode::zext_h(3, 1), 0xDEAD8001u), 0x00008001u);
        // ROL, ROR, RORI (including rs2 >= 32 masking)
        CHECK_EQ(run_op(zbb::encode::rol(3, 1, 2), 0x12345678u, 36u), 0x23456781u); // shamt 4
        CHECK_EQ(run_op(zbb::encode::ror(3, 1, 2), 0x12345678u, 36u), 0x81234567u); // shamt 4
        CHECK_EQ(run_op(zbb::encode::rori(3, 1, 8), 0x12345678u), 0x78123456u);
        // ORC.B, REV8
        CHECK_EQ(run_op(zbb::encode::orc_b(3, 1), 0x00010080u), 0x00FF00FFu);
        CHECK_EQ(run_op(zbb::encode::orc_b(3, 1), 0x00000000u), 0x00000000u);
        CHECK_EQ(run_op(zbb::encode::rev8(3, 1),  0x12345678u), 0x78563412u);
        CHECK(!any_trap);
        PASS();
    }
    {
        TEST("Zbs: all 8 instructions (BSET/BCLR/BINV/BEXT + I forms + rs2 mask)");
        auto sys = make_sys();
        bool any_trap = false;
        auto run_op = [&](uint32_t op, uint32_t a, uint32_t b = 0) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.regs.write(1, a);
            sys.cpu.regs.write(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            return sys.cpu.regs.read(3);
        };
        CHECK_EQ(run_op(zbs::encode::bset(3, 1, 2),  0u, 63u), 0x80000000u);  // 63 & 31 = 31
        CHECK_EQ(run_op(zbs::encode::bseti(3, 1, 0), 0u), 1u);
        CHECK_EQ(run_op(zbs::encode::bclr(3, 1, 2),  0xFFFFFFFFu, 32u), 0xFFFFFFFEu); // 32 & 31 = 0
        CHECK_EQ(run_op(zbs::encode::bclri(3, 1, 31),0xFFFFFFFFu), 0x7FFFFFFFu);
        CHECK_EQ(run_op(zbs::encode::binv(3, 1, 2),  0x00000000u, 37u), 0x00000020u); // bit 5
        CHECK_EQ(run_op(zbs::encode::binvi(3, 1, 5), 0x00000020u), 0x00000000u);
        CHECK_EQ(run_op(zbs::encode::bext(3, 1, 2),  0x80000000u, 63u), 1u);
        CHECK_EQ(run_op(zbs::encode::bexti(3, 1, 30),0x80000000u), 0u);
        CHECK(!any_trap);
        PASS();
    }
}

static void test_softfloat_matrix() {
    printf("O6. SoftFloat IEEE 754-2008 corner-case matrix\n");

    {
        TEST("Overflow saturation vs +/-inf across all 5 rounding modes");
        auto sys = make_sys();
        bool any_trap = false;
        auto run_fadd = [&](uint32_t a, uint32_t b, uint8_t rm, uint32_t& flags) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
            sys.cpu.fregs.write_bits(1, a);
            sys.cpu.fregs.write_bits(2, b);
            any_trap |= sys.cpu.step(sys.memory, rv32f::encode::fadd_s(3, 1, 2, rm)).trap;
            flags = sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS);
            return sys.cpu.fregs.read_bits(3);
        };
        uint32_t fl;
        const uint32_t MAX_POS = 0x7F7FFFFFu, MAX_NEG = 0xFF7FFFFFu;
        // Positive overflow: RNE/RUP/RMM -> +inf; RTZ/RDN -> +MAX_FINITE; all raise OF|NX (0x05)
        CHECK_EQ(run_fadd(MAX_POS, MAX_POS, 0, fl), 0x7F800000u); CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_POS, MAX_POS, 1, fl), MAX_POS);     CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_POS, MAX_POS, 2, fl), MAX_POS);     CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_POS, MAX_POS, 3, fl), 0x7F800000u); CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_POS, MAX_POS, 4, fl), 0x7F800000u); CHECK_EQ(fl, 0x05u);
        // Negative overflow: RNE/RDN/RMM -> -inf; RTZ/RUP -> -MAX_FINITE; all raise OF|NX (0x05)
        CHECK_EQ(run_fadd(MAX_NEG, MAX_NEG, 0, fl), 0xFF800000u); CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_NEG, MAX_NEG, 1, fl), MAX_NEG);     CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_NEG, MAX_NEG, 2, fl), 0xFF800000u); CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_NEG, MAX_NEG, 3, fl), MAX_NEG);     CHECK_EQ(fl, 0x05u);
        CHECK_EQ(run_fadd(MAX_NEG, MAX_NEG, 4, fl), 0xFF800000u); CHECK_EQ(fl, 0x05u);
        CHECK(!any_trap);
        PASS();
    }
    {
        TEST("Subnormal arithmetic, underflow to +/-0, signed-zero addition");
        auto sys = make_sys();
        bool any_trap = false;
        auto exec_op = [&](uint32_t op, uint32_t a, uint32_t b, uint32_t& fl) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
            sys.cpu.fregs.write_bits(1, a);
            sys.cpu.fregs.write_bits(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            fl = sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS);
            return sys.cpu.fregs.read_bits(3);
        };
        uint32_t fl;
        // Exact subnormal sum: 0x00000001 + 0x00000002 = 0x00000003, no flags (UF=0, NX=0)
        CHECK_EQ(exec_op(rv32f::encode::fadd_s(3, 1, 2, 0), 0x00000001u, 0x00000002u, fl), 0x00000003u);
        CHECK_EQ(fl, 0u);
        // Subnormal + subnormal promoting to min normal (exact)
        CHECK_EQ(exec_op(rv32f::encode::fadd_s(3, 1, 2, 0), 0x007FFFFFu, 0x00000001u, fl), 0x00800000u);
        CHECK_EQ(fl, 0u);
        // Underflow to +0.0 (RNE) vs min subnormal (RUP)
        CHECK_EQ(exec_op(rv32f::encode::fmul_s(3, 1, 2, 0), 0x00000001u, 0x3F000000u, fl), 0x00000000u);
        CHECK_EQ(fl, 0x03u); // UF | NX
        CHECK_EQ(exec_op(rv32f::encode::fmul_s(3, 1, 2, 3), 0x00000001u, 0x3F000000u, fl), 0x00000001u);
        CHECK_EQ(fl, 0x03u); // UF | NX
        // Signed zero addition: (-0)+(-0) = -0 in all modes; (-0)+(+0) = +0 except RDN -> -0
        CHECK_EQ(exec_op(rv32f::encode::fadd_s(3, 1, 2, 0), 0x80000000u, 0x80000000u, fl), 0x80000000u);
        CHECK_EQ(exec_op(rv32f::encode::fadd_s(3, 1, 2, 0), 0x80000000u, 0x00000000u, fl), 0x00000000u);
        CHECK_EQ(exec_op(rv32f::encode::fadd_s(3, 1, 2, 2), 0x80000000u, 0x00000000u, fl), 0x80000000u);
        CHECK(!any_trap);
        PASS();
    }
    {
        TEST("FDIV.S & FSQRT.S special values (DZ, NV, -0.0, subnormal)");
        auto sys = make_sys();
        bool any_trap = false;
        auto exec2 = [&](uint32_t op, uint32_t a, uint32_t b, uint32_t& fl) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
            sys.cpu.fregs.write_bits(1, a);
            sys.cpu.fregs.write_bits(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            fl = sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS);
            return sys.cpu.fregs.read_bits(3);
        };
        uint32_t fl;
        // +1.0 / +0.0 -> +inf, DZ; -1.0 / +0.0 -> -inf, DZ
        CHECK_EQ(exec2(rv32f::encode::fdiv_s(3, 1, 2, 0), 0x3F800000u, 0x00000000u, fl), 0x7F800000u);
        CHECK_EQ(fl, 0x08u); // DZ
        CHECK_EQ(exec2(rv32f::encode::fdiv_s(3, 1, 2, 0), 0xBF800000u, 0x00000000u, fl), 0xFF800000u);
        CHECK_EQ(fl, 0x08u); // DZ
        // 0/0 -> qNaN, NV; inf/inf -> qNaN, NV
        CHECK_EQ(exec2(rv32f::encode::fdiv_s(3, 1, 2, 0), 0x00000000u, 0x00000000u, fl), 0x7FC00000u);
        CHECK_EQ(fl, 0x10u); // NV
        CHECK_EQ(exec2(rv32f::encode::fdiv_s(3, 1, 2, 0), 0x7F800000u, 0xFF800000u, fl), 0x7FC00000u);
        CHECK_EQ(fl, 0x10u); // NV
        // FSQRT(-0.0) = -0.0 (no flags); FSQRT(-1.0) = qNaN + NV; FSQRT(subnormal 2^-148 = 2) = 2^-74
        CHECK_EQ(exec2(rv32f::encode::fsqrt_s(3, 1, 0), 0x80000000u, 0, fl), 0x80000000u);
        CHECK_EQ(fl, 0u);
        CHECK_EQ(exec2(rv32f::encode::fsqrt_s(3, 1, 0), 0xBF800000u, 0, fl), 0x7FC00000u);
        CHECK_EQ(fl, 0x10u); // NV
        // 0x00000002 = 2 * 2^-149 = 2^-148 -> sqrt = 2^-74 = exp(127-74=53) = 0x1A800000 (exact)
        CHECK_EQ(exec2(rv32f::encode::fsqrt_s(3, 1, 0), 0x00000002u, 0, fl), 0x1A800000u);
        CHECK_EQ(fl, 0u);
        CHECK(!any_trap);
        PASS();
    }
    {
        TEST("FEQ/FLT/FLE, FSGNJ*, FMV.*, and FCLASS.S all 10 classes");
        auto sys = make_sys();
        bool any_trap = false;
        auto cmp = [&](uint32_t op, uint32_t a, uint32_t b, uint32_t& fl) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
            sys.cpu.fregs.write_bits(1, a);
            sys.cpu.fregs.write_bits(2, b);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            fl = sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS);
            return sys.cpu.regs.read(3);
        };
        uint32_t fl;
        const uint32_t QNAN_BITS = 0x7FC12345u, SNAN_BITS = 0x7F812345u;
        // -0.0 vs +0.0
        CHECK_EQ(cmp(rv32f::encode::feq_s(3, 1, 2), 0x80000000u, 0x00000000u, fl), 1u); CHECK_EQ(fl, 0u);
        CHECK_EQ(cmp(rv32f::encode::flt_s(3, 1, 2), 0x80000000u, 0x00000000u, fl), 0u); CHECK_EQ(fl, 0u);
        CHECK_EQ(cmp(rv32f::encode::fle_s(3, 1, 2), 0x80000000u, 0x00000000u, fl), 1u); CHECK_EQ(fl, 0u);
        // qNaN: FEQ silent (0, no NV); FLT/FLE raise NV (0, NV=1)
        CHECK_EQ(cmp(rv32f::encode::feq_s(3, 1, 2), QNAN_BITS, 0x3F800000u, fl), 0u); CHECK_EQ(fl, 0u);
        CHECK_EQ(cmp(rv32f::encode::flt_s(3, 1, 2), QNAN_BITS, 0x3F800000u, fl), 0u); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cmp(rv32f::encode::fle_s(3, 1, 2), QNAN_BITS, 0x3F800000u, fl), 0u); CHECK_EQ(fl, 0x10u);
        // sNaN: all 3 raise NV
        CHECK_EQ(cmp(rv32f::encode::feq_s(3, 1, 2), SNAN_BITS, 0x3F800000u, fl), 0u); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cmp(rv32f::encode::flt_s(3, 1, 2), SNAN_BITS, 0x3F800000u, fl), 0u); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cmp(rv32f::encode::fle_s(3, 1, 2), SNAN_BITS, 0x3F800000u, fl), 0u); CHECK_EQ(fl, 0x10u);

        // FSGNJ* & FMV.* preserve sNaN payload untouched without raising NV
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        sys.cpu.fregs.write_bits(1, SNAN_BITS);
        sys.cpu.fregs.write_bits(2, 0x80000000u);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fsgnj_s(3, 1, 2)).trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(3), SNAN_BITS | 0x80000000u);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fsgnjn_s(4, 1, 2)).trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(4), SNAN_BITS);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fsgnjx_s(5, 3, 2)).trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(5), SNAN_BITS);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fmv_x_w(6, 1)).trap);
        CHECK_EQ(sys.cpu.regs.read(6), SNAN_BITS);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fmv_w_x(7, 6)).trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(7), SNAN_BITS);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0u);

        // FCLASS.S all 10 classes
        const uint32_t class_samples[10] = {
            0xFF800000u, // bit 0: -inf
            0xBF800000u, // bit 1: -normal
            0x80000001u, // bit 2: -subnorm
            0x80000000u, // bit 3: -0
            0x00000000u, // bit 4: +0
            0x00000001u, // bit 5: +subnorm
            0x3F800000u, // bit 6: +normal
            0x7F800000u, // bit 7: +inf
            SNAN_BITS,   // bit 8: sNaN
            QNAN_BITS,   // bit 9: qNaN
        };
        for (int i = 0; i < 10; i++) {
            sys.cpu.fregs.write_bits(1, class_samples[i]);
            sys.cpu.pc = 0;
            CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fclass_s(8, 1)).trap);
            CHECK_EQ(sys.cpu.regs.read(8), 1u << i);
        }
        CHECK(!any_trap);
        PASS();
    }
    {
        TEST("FCVT.W.S/WU.S/S.W/S.WU boundary matrix across all 5 rounding modes");
        auto sys = make_sys();
        bool any_trap = false;
        auto cvt_i = [&](bool is_signed, uint32_t fbits, uint8_t rm, uint32_t& fl) -> uint32_t {
            sys.cpu.pc = 0;
            sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
            sys.cpu.fregs.write_bits(1, fbits);
            uint32_t op = is_signed ? rv32f::encode::fcvt_w_s(2, 1, rm)
                                    : rv32f::encode::fcvt_wu_s(2, 1, rm);
            any_trap |= sys.cpu.step(sys.memory, op).trap;
            fl = sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS);
            return sys.cpu.regs.read(2);
        };
        uint32_t fl;
        // +1.5 (0x3FC00000): RNE->2, RTZ->1, RDN->1, RUP->2, RMM->2 (all NX)
        CHECK_EQ(cvt_i(true, 0x3FC00000u, 0, fl), 2u); CHECK_EQ(fl, 1u);
        CHECK_EQ(cvt_i(true, 0x3FC00000u, 1, fl), 1u); CHECK_EQ(fl, 1u);
        CHECK_EQ(cvt_i(true, 0x3FC00000u, 2, fl), 1u); CHECK_EQ(fl, 1u);
        CHECK_EQ(cvt_i(true, 0x3FC00000u, 3, fl), 2u); CHECK_EQ(fl, 1u);
        CHECK_EQ(cvt_i(true, 0x3FC00000u, 4, fl), 2u); CHECK_EQ(fl, 1u);
        // -0.5 (0xBF000000) unsigned: RNE/RTZ/RUP -> 0 + NX; RDN/RMM -> 0 + NV
        CHECK_EQ(cvt_i(false, 0xBF000000u, 0, fl), 0u); CHECK_EQ(fl, 0x01u);
        CHECK_EQ(cvt_i(false, 0xBF000000u, 1, fl), 0u); CHECK_EQ(fl, 0x01u);
        CHECK_EQ(cvt_i(false, 0xBF000000u, 2, fl), 0u); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cvt_i(false, 0xBF000000u, 3, fl), 0u); CHECK_EQ(fl, 0x01u);
        CHECK_EQ(cvt_i(false, 0xBF000000u, 4, fl), 0u); CHECK_EQ(fl, 0x10u);
        // -inf / +inf saturation
        CHECK_EQ(cvt_i(true,  0xFF800000u, 0, fl), 0x80000000u); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cvt_i(true,  0x7F800000u, 0, fl), 0x7FFFFFFFu); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cvt_i(false, 0xFF800000u, 0, fl), 0x00000000u); CHECK_EQ(fl, 0x10u);
        CHECK_EQ(cvt_i(false, 0x7F800000u, 0, fl), 0xFFFFFFFFu); CHECK_EQ(fl, 0x10u);
        // Largest exact float < 2^31 (0x4EFFFFFF = 2^31-128) and < 2^32 (0x4F7FFFFF = 2^32-256)
        CHECK_EQ(cvt_i(true,  0x4EFFFFFFu, 0, fl), 0x7FFFFF80u); CHECK_EQ(fl, 0u);
        CHECK_EQ(cvt_i(false, 0x4F7FFFFFu, 0, fl), 0xFFFFFF00u); CHECK_EQ(fl, 0u);
        CHECK_EQ(cvt_i(false, 0x4F800000u, 0, fl), 0xFFFFFFFFu); CHECK_EQ(fl, 0x10u);
        // FCVT.S.W(INT32_MIN) exact = 0xCF000000; FCVT.S.WU(UINT32_MAX, RTZ vs RNE)
        sys.cpu.regs.write(1, 0x80000000u);
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fcvt_s_w(2, 1, 0)).trap);
        CHECK_EQ(sys.cpu.fregs.read_bits(2), 0xCF000000u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 0u);
        sys.cpu.regs.write(1, 0xFFFFFFFFu);
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fcvt_s_wu(2, 1, 0)).trap); // RNE -> 2^32
        CHECK_EQ(sys.cpu.fregs.read_bits(2), 0x4F800000u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 1u);
        sys.cpu.csrs.write(zicsr::csr_addr::FFLAGS, 0);
        sys.cpu.pc = 0; CHECK(!sys.cpu.step(sys.memory, rv32f::encode::fcvt_s_wu(2, 1, 1)).trap); // RTZ -> 2^32-256
        CHECK_EQ(sys.cpu.fregs.read_bits(2), 0x4F7FFFFFu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::FFLAGS), 1u);
        CHECK(!any_trap);
        PASS();
    }
}

static void test_priv_csr_zc_edge_cases() {
    printf("O7. Privilege, CSR & Zc edge cases\n");

    {
        TEST("64-bit counter rollover (mcycle/minstret -> mcycleh/minstreth + shadows)");
        auto sys = make_sys();
        sys.cpu.csrs.set(zicsr::csr_addr::MCYCLE, 0xFFFFFFFFu);
        sys.cpu.csrs.set(zicsr::csr_addr::MCYCLEH, 0u);
        sys.cpu.csrs.set(zicsr::csr_addr::MINSTRET, 0xFFFFFFFFu);
        sys.cpu.csrs.set(zicsr::csr_addr::MINSTRETH, 0u);
        sys.memory.write32(0, 0x00000013u); // nop
        CHECK(!sys.step().trap);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCYCLE), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MCYCLEH), 1u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::CYCLE), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::CYCLEH), 1u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRET), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MINSTRETH), 1u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::INSTRET), 0u);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::INSTRETH), 1u);
        PASS();
    }
    {
        TEST("CSRRW rd==rs1 atomic swap, CSRRS/CSRRC bits, and privilege violations");
        CPUConfig su; su.enable_s_mode = true; su.enable_u_mode = true;
        auto sys = make_sys(4096, su);
        sys.cpu.csrs.write(zicsr::csr_addr::MSCRATCH, 0xAAAAAAAAu);
        sys.cpu.regs.write(5, 0x55555555u);
        // Atomic swap with rd == rs1 == x5
        CHECK(!sys.cpu.step(sys.memory, zicsr::encode::csrrw(5, zicsr::csr_addr::MSCRATCH, 5)).trap);
        CHECK_EQ(sys.cpu.regs.read(5), 0xAAAAAAAAu);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSCRATCH), 0x55555555u);
        // CSRRS / CSRRC / CSRRSI / CSRRCI
        sys.cpu.regs.write(6, 0x0000000Fu);
        CHECK(!sys.cpu.step(sys.memory, zicsr::encode::csrrs(7, zicsr::csr_addr::MSCRATCH, 6)).trap);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSCRATCH), 0x5555555Fu);
        CHECK(!sys.cpu.step(sys.memory, zicsr::encode::csrrc(7, zicsr::csr_addr::MSCRATCH, 6)).trap);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSCRATCH), 0x55555550u);
        CHECK(!sys.cpu.step(sys.memory, zicsr::encode::csrrsi(7, zicsr::csr_addr::MSCRATCH, 0x15)).trap);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSCRATCH), 0x55555555u);
        CHECK(!sys.cpu.step(sys.memory, zicsr::encode::csrrci(7, zicsr::csr_addr::MSCRATCH, 0x05)).trap);
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSCRATCH), 0x55555550u);

        // Privilege violations: S accessing M CSR traps; U accessing S/M CSR traps
        enter_mode(sys, PrivilegeLevel::SUPERVISOR, 0x100u);
        auto r = sys.cpu.step(sys.memory, zicsr::encode::csrr(1, zicsr::csr_addr::MSCRATCH));
        CHECK(r.trap); CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        r = sys.cpu.step(sys.memory, zicsr::encode::csrr(1, zicsr::csr_addr::SSCRATCH));
        CHECK(r.trap); CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        r = sys.cpu.step(sys.memory, zicsr::encode::csrr(1, zicsr::csr_addr::MSCRATCH));
        CHECK(r.trap); CHECK_EQ(r.trap_cause, exception::ILLEGAL_INSTRUCTION);
        PASS();
    }
    {
        TEST("mstatus.MPRV preserved on MRET->M, cleared on MRET->S/U and SRET");
        CPUConfig su; su.enable_s_mode = true; su.enable_u_mode = true;
        auto sys = make_sys(4096, su);
        // MRET with MPP = M preserves MPRV
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS,
                           zicsr::CSRFile::MSTATUS_MPRV | (3u << 11));
        sys.cpu.csrs.write(zicsr::csr_addr::MEPC, 0x100u);
        CHECK(!sys.cpu.step(sys.memory, 0x30200073u).trap); // mret
        CHECK(sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) & zicsr::CSRFile::MSTATUS_MPRV);
        // MRET with MPP = S clears MPRV
        sys.cpu.csrs.write(zicsr::csr_addr::MSTATUS,
                           zicsr::CSRFile::MSTATUS_MPRV | (1u << 11));
        CHECK(!sys.cpu.step(sys.memory, 0x30200073u).trap); // mret -> S
        CHECK_EQ(sys.cpu.csrs.read(zicsr::csr_addr::MSTATUS) & zicsr::CSRFile::MSTATUS_MPRV, 0u);
        // SRET from S clears MPRV
        sys.cpu.csrs.set_privilege(PrivilegeLevel::SUPERVISOR);
        uint32_t ms = sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS);
        sys.cpu.csrs.set(zicsr::csr_addr::MSTATUS, ms | zicsr::CSRFile::MSTATUS_MPRV);
        sys.cpu.csrs.write(zicsr::csr_addr::SEPC, 0x200u);
        CHECK(!sys.cpu.step(sys.memory, 0x10200073u).trap); // sret -> U
        CHECK_EQ(sys.cpu.csrs.get(zicsr::csr_addr::MSTATUS) & zicsr::CSRFile::MSTATUS_MPRV, 0u);
        PASS();
    }
    {
        TEST("Nested traps: U ECALL -> S handler -> M timer IRQ -> MRET -> SRET -> U");
        CPUConfig su; su.enable_s_mode = true; su.enable_u_mode = true;
        auto sys = make_sys(4096, su);
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x300u);
        sys.cpu.csrs.write(zicsr::csr_addr::STVEC, 0x200u);
        sys.cpu.csrs.write(zicsr::csr_addr::MEDELEG, 1u << exception::ECALL_FROM_U);
        sys.cpu.csrs.write(zicsr::csr_addr::MIE, zicsr::CSRFile::MI_MTI);
        // U code at 0x100: ecall; addi x1, x0, 77
        sys.memory.write32(0x100, 0x00000073u);
        sys.memory.write32(0x104, 0x04D00093u);
        // S handler at 0x200: sepc += 4; sret
        sys.memory.write32(0x200, zicsr::encode::csrr(5, zicsr::csr_addr::SEPC));
        sys.memory.write32(0x204, 0x00428293u);
        sys.memory.write32(0x208, zicsr::encode::csrw(zicsr::csr_addr::SEPC, 5));
        sys.memory.write32(0x20C, 0x10200073u); // sret
        // M handler at 0x300: addi x2, x0, 99; mret
        sys.memory.write32(0x300, 0x06300113u);
        sys.memory.write32(0x304, 0x30200073u); // mret

        enter_mode(sys, PrivilegeLevel::USER, 0x100u);
        auto r = sys.step(); // U ECALL -> S handler at 0x200
        CHECK(r.trap);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::SUPERVISOR);
        CHECK_EQ(sys.cpu.pc, 0x200u);

        // Preempt S handler with M-mode timer interrupt
        sys.cpu.set_timer_interrupt(true);
        r = sys.step();
        CHECK(r.interrupt);
        CHECK_EQ(r.trap_cause, exception::M_TIMER_INTERRUPT);
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::MACHINE);
        CHECK_EQ(sys.cpu.pc, 0x300u);
        sys.cpu.set_timer_interrupt(false);

        sys.run(2); // M handler -> mret back to S at 0x200
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::SUPERVISOR);
        CHECK_EQ(sys.cpu.pc, 0x200u);
        CHECK_EQ(sys.cpu.regs.read(2), 99u);

        sys.run(4); // S handler -> sret back to U at 0x104
        CHECK_EQ(sys.cpu.csrs.get_privilege(), PrivilegeLevel::USER);
        CHECK_EQ(sys.cpu.pc, 0x104u);
        sys.step(); // addi x1, x0, 77
        CHECK_EQ(sys.cpu.regs.read(1), 77u);
        PASS();
    }
    {
        TEST("Zcmp/Zcmt edge cases: CM.POPRETZ fault, CM.MVA01S same reg, odd JVT entry");
        auto sys = make_sys(4096);
        // CM.POPRETZ mid-sequence fault: sp at 4096-16 with rlist=5 (base 16),
        // wait: place sp so one load is out-of-bounds (sp = 4096, addr = 4096+16-4 = 4108 OOB)
        sys.cpu.regs.write(2, 4096u);
        sys.cpu.regs.write(10, 0x12345678u); // a0 must NOT be zeroed on fault
        sys.cpu.csrs.write(zicsr::csr_addr::MTVEC, 0x300u);
        sys.cpu.pc = 0x40;
        auto r = sys.cpu.step(sys.memory, zcmp::encode::cm_popretz(5, 0));
        CHECK(r.trap);
        CHECK_EQ(r.trap_cause, exception::LOAD_ACCESS_FAULT);
        CHECK_EQ(sys.cpu.regs.read(10), 0x12345678u); // a0 untouched
        CHECK_EQ(sys.cpu.regs.read(2), 4096u);        // sp untouched
        CHECK_EQ(sys.cpu.pc, 0x300u);

        // CM.MVA01S with r1s' == r2s' (legal): copies s2 (x18) into both a0 and a1
        sys.cpu.regs.write(18, 0xCAFE1234u);
        sys.cpu.pc = 0x40;
        CHECK(!sys.cpu.step(sys.memory, zcmp::encode::cm_mva01s(2, 2)).trap);
        CHECK_EQ(sys.cpu.regs.read(10), 0xCAFE1234u);
        CHECK_EQ(sys.cpu.regs.read(11), 0xCAFE1234u);

        // Zcmt with non-zero JVT base and odd table entries: bit 0 cleared, CM.JT preserves ra
        sys.cpu.csrs.write(zicsr::csr_addr::JVT, 0x400u);
        sys.memory.write32(0x400u + 5u * 4u, 0x805u);   // odd target for cm.jt 5
        sys.memory.write32(0x400u + 40u * 4u, 0x907u);  // odd target for cm.jalt 40
        sys.cpu.regs.write(1, 0xDEADBEEFu);
        sys.cpu.pc = 0x50;
        CHECK(!sys.cpu.step(sys.memory, zcmt::encode::cm_jt(5)).trap);
        CHECK_EQ(sys.cpu.pc, 0x804u);
        CHECK_EQ(sys.cpu.regs.read(1), 0xDEADBEEFu);    // ra unchanged by cm.jt
        sys.cpu.pc = 0x60;
        CHECK(!sys.cpu.step(sys.memory, zcmt::encode::cm_jalt(40)).trap);
        CHECK_EQ(sys.cpu.pc, 0x906u);
        CHECK_EQ(sys.cpu.regs.read(1), 0x62u);          // ra = pc + 2
        PASS();
    }
    {
        TEST("Unified DecodedInstr fields across all 15 extensions & CPU::decode()");
        // Compile-time check: every extension's DecodedInstr has exact field types
        auto check_types = [](const auto& d) {
            static_assert(std::is_same<decltype(d.rd),     uint8_t>::value, "rd");
            static_assert(std::is_same<decltype(d.rs1),    uint8_t>::value, "rs1");
            static_assert(std::is_same<decltype(d.rs2),    uint8_t>::value, "rs2");
            static_assert(std::is_same<decltype(d.imm),    int32_t>::value, "imm");
            static_assert(std::is_same<decltype(d.funct3), uint8_t>::value, "funct3");
            static_assert(std::is_same<decltype(d.funct7), uint8_t>::value, "funct7");
        };
        check_types(riscv::DecodedInstr{});
        check_types(rv32i::DecodedInstr{});
        check_types(rv32m::DecodedInstr{});
        check_types(rv32a::DecodedInstr{});
        check_types(rv32c::DecodedInstr{});
        check_types(rv32f::DecodedInstr{});
        check_types(rv32fc::DecodedInstr{});
        check_types(zicsr::DecodedInstr{});
        check_types(zifencei::DecodedInstr{});
        check_types(zba::DecodedInstr{});
        check_types(zbb::DecodedInstr{});
        check_types(zbs::DecodedInstr{});
        check_types(zicond::DecodedInstr{});
        check_types(zcb::DecodedInstr{});
        check_types(zcmp::DecodedInstr{});
        check_types(zcmt::DecodedInstr{});

        auto sys = make_sys(4096);
        auto check_cpu_decode = [&](uint32_t op, uint8_t rd, uint8_t rs1, uint8_t rs2,
                                    int32_t imm, uint8_t f3, uint8_t f7) {
            DecodedInstr expected{rd, rs1, rs2, imm, f3, f7};
            DecodedInstr direct = sys.cpu.decode(op);
            CHECK(direct == expected);
            sys.cpu.pc = 0x40;
            for (int i = 1; i < 32; i++) sys.cpu.regs.write(i, 0x800);
            auto r = sys.cpu.step(sys.memory, op);
            CHECK(r.decoded == expected);
        };

        // RV32I: U/J/B/S/I/shift-imm/FENCE/SYSTEM all zero non-applicable fields
        check_cpu_decode(rv32i::opgen::encode_u_type(0xABCDE000u, 7, 0b0110111),
                         7, 0, 0, static_cast<int32_t>(0xABCDE000u), 0, 0);          // LUI
        check_cpu_decode(rv32i::opgen::encode_j_type(0x124u, 1, 0b1101111),
                         1, 0, 0, 0x124, 0, 0);                                       // JAL
        check_cpu_decode(rv32i::opgen::encode_b_type(static_cast<uint32_t>(-16), 5, 4, 0b000, 0b1100011),
                         0, 4, 5, -16, 0b000, 0);                                     // BEQ (rd=0, f7=0)
        check_cpu_decode(rv32i::opgen::encode_s_type(static_cast<uint32_t>(-12), 6, 4, 0b010, 0b0100011),
                         0, 4, 6, -12, 0b010, 0);                                     // SW  (rd=0, f7=0)
        check_cpu_decode(rv32i::opgen::encode_i_type(static_cast<uint32_t>(-5), 4, 0b000, 3, 0b0010011),
                         3, 4, 0, -5, 0b000, 0);                                      // ADDI (rs2=0, f7=0)
        check_cpu_decode(rv32i::opgen::encode_i_type(13u, 5, 0b001, 6, 0b0010011),
                         6, 5, 0, 13, 0b001, 0b0000000);                              // SLLI (rs2=0, shamt in imm)
        check_cpu_decode(0x0FF0000Fu, 0, 0, 0, 0, 0, 0);                              // FENCE
        check_cpu_decode(0x10500073u, 0, 0, 0, 0, 0, 0);                              // WFI
        // RV32M (imm == 0)
        check_cpu_decode(rv32m::encode::mul(3, 4, 5), 3, 4, 5, 0, 0b000, 0b0000001);
        // RV32A (imm == 0, funct7 = funct5|aq|rl)
        check_cpu_decode(rv32a::encode::amoadd_w(3, 5, 4, true, false),
                         3, 4, 5, 0, 0b010, (0b00000u << 2) | 0b10u);
        // RV32C (funct3/funct7 == 0, C.SLLI shamt in imm)
        check_cpu_decode(static_cast<uint16_t>((7u << 7) | (9u << 2) | 0b10),
                         7, 7, 0, 9, 0, 0);
        // RV32F (FLW: rs2=0, f7=0; FSW: rd=0, f7=0; FCVT.WU.S: rs2=0)
        check_cpu_decode(rv32f::encode::flw(2, 4, -8), 2, 4, 0, -8, 0b010, 0);
        check_cpu_decode(rv32f::encode::fsw(6, 4, -12), 0, 4, 6, -12, 0b010, 0);
        check_cpu_decode(rv32f::encode::fcvt_wu_s(3, 5, 0b001), 3, 5, 0, 0, 0b001, 0b1100000);
        // RV32FC (C.FLW offset in imm, funct3/funct7 == 0)
        check_cpu_decode(rv32fc::encode::c_flw(9, 10, 12), 9, 10, 0, 12, 0, 0);
        // Zicsr (csr address in imm, rs2/funct7 == 0)
        check_cpu_decode(zicsr::encode::csrrw(3, zicsr::csr_addr::MSCRATCH, 4),
                         3, 4, 0, 0x340, 0b001, 0);
        // Zifencei (ignored rd/rs1/imm all zeroed even on non-canonical encoding)
        check_cpu_decode(0x1234150Fu, 0, 0, 0, 0, 0b001, 0);
        // Zba (imm == 0)
        check_cpu_decode(zba::encode::sh2add(3, 4, 5), 3, 4, 5, 0, 0b100, 0b0010000);
        // Zbb (OP-IMM: rs2=0, 5-bit bits[24:20] in imm; R-type: imm=0, ZEXT.H rs2=0)
        check_cpu_decode(zbb::encode::rori(3, 4, 17), 3, 4, 0, 17, 0b101, 0b0110000);
        check_cpu_decode(zbb::encode::clz(3, 4),      3, 4, 0, 0,  0b001, 0b0110000);
        check_cpu_decode(zbb::encode::ctz(3, 4),      3, 4, 0, 1,  0b001, 0b0110000);
        check_cpu_decode(zbb::encode::cpop(3, 4),     3, 4, 0, 2,  0b001, 0b0110000);
        check_cpu_decode(zbb::encode::sext_b(3, 4),   3, 4, 0, 4,  0b001, 0b0110000);
        check_cpu_decode(zbb::encode::sext_h(3, 4),   3, 4, 0, 5,  0b001, 0b0110000);
        check_cpu_decode(zbb::encode::orc_b(3, 4),    3, 4, 0, 7,  0b101, 0b0010100);
        check_cpu_decode(zbb::encode::rev8(3, 4),     3, 4, 0, 24, 0b101, 0b0110100);
        check_cpu_decode(zbb::encode::andn(3, 4, 5),  3, 4, 5, 0,  0b111, 0b0100000);
        check_cpu_decode(zbb::encode::zext_h(3, 4),   3, 4, 0, 0,  0b100, 0b0000100);
        // Zbs (BSETI: rs2=0, shamt in imm; BSET: imm == 0)
        check_cpu_decode(zbs::encode::bseti(3, 4, 21), 3, 4, 0, 21, 0b001, 0b0010100);
        check_cpu_decode(zbs::encode::bset(3, 4, 5),   3, 4, 5, 0,  0b001, 0b0010100);
        // Zicond (imm == 0)
        check_cpu_decode(zicond::encode::czero_eqz(3, 4, 5), 3, 4, 5, 0, 0b101, 0b0000111);
        // Zcb (C.LBU uimm in imm, funct3/funct7 == 0)
        check_cpu_decode(zcb::encode::c_lbu(9, 10, 3), 9, 10, 0, 3, 0, 0);
        // Zcmp (CM.PUSH stack_adj in imm, sp in rd/rs1; CM.MVA01S xregs)
        check_cpu_decode(zcmp::encode::cm_push(7, 3), 2, 2, 0, -64, 0, 0);
        check_cpu_decode(zcmp::encode::cm_mva01s(0, 2), 10, 8, 18, 0, 0, 0);
        // Zcmt (index in imm, rd = ra for cm.jalt / 0 for cm.jt)
        check_cpu_decode(zcmt::encode::cm_jt(5),    0, 0, 0, 5,  0, 0);
        check_cpu_decode(zcmt::encode::cm_jalt(40), 1, 0, 0, 40, 0, 0);
        // Illegal encoding -> all-zero DecodedInstr (both via CPU and standalone
        // across all 15 extension decoders, including reserved sub-encodings)
        DecodedInstr zero{};
        CHECK(sys.cpu.decode(0xFFFFFFFFu) == zero);
        CHECK(sys.cpu.decode(0x0000u) == zero);
        CHECK(DecodedInstr::from(rv32i::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(rv32m::Decoder().decode(0xFFFFFFFFu)) == zero);
        // RV32A: non-AMO word, wrong funct3, and LR.W with rs2 != 0
        CHECK(DecodedInstr::from(rv32a::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(rv32a::Decoder().decode(0x1011302Fu)) == zero);
        CHECK(DecodedInstr::from(rv32a::Decoder().decode(0x1011202Fu)) == zero);
        // RV32C: C.ADDI16SP nzimm=0, C.LUI nzimm=0, C.SRLI shamt[5]=1, C1 funct1=1
        CHECK(DecodedInstr::from(rv32c::Decoder().decode(0x6101u)) == zero);
        CHECK(DecodedInstr::from(rv32c::Decoder().decode(0x6301u)) == zero);
        CHECK(DecodedInstr::from(rv32c::Decoder().decode(0x9085u)) == zero);
        CHECK(DecodedInstr::from(rv32c::Decoder().decode(0x9C85u)) == zero);
        CHECK(DecodedInstr::from(rv32f::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(rv32fc::Decoder().decode(0xFFFFu)) == zero);
        CHECK(DecodedInstr::from(zicsr::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(zifencei::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(zba::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(zbb::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(zbb::Decoder().decode(0x60321193u)) == zero);
        CHECK(DecodedInstr::from(zbs::Decoder().decode(0xFFFFFFFFu)) == zero);
        CHECK(DecodedInstr::from(zicond::Decoder().decode(0xFFFFFFFFu)) == zero);
        // Zcb: RV64 C.ZEXT.W slot (bits[4:2]=100) and Zbb-gated C.SEXT.B when Zbb off
        CHECK(DecodedInstr::from(zcb::Decoder().decode(0x9C71u)) == zero);
        {
            zcb::Decoder zcb_no_zbb;
            zcb_no_zbb.zbb_ext_enabled = false;
            CHECK(DecodedInstr::from(zcb_no_zbb.decode(zcb::encode::c_sext_b(9))) == zero);
        }
        // Zcmp: rlist < 4 and CM.MVSA01 with r1s == r2s (common + ext fields zeroed)
        {
            auto d_rlist = zcmp::Decoder().decode(zcmp::encode::cm_push(3, 2));
            CHECK(d_rlist.type == zcmp::InstrType::ILLEGAL);
            CHECK(DecodedInstr::from(d_rlist) == zero);
            CHECK_EQ(d_rlist.rlist, 0u);
            CHECK_EQ(d_rlist.spimm, 0u);
            auto d_mv = zcmp::Decoder().decode(zcmp::encode::cm_mvsa01(2, 2));
            CHECK(d_mv.type == zcmp::InstrType::ILLEGAL);
            CHECK(DecodedInstr::from(d_mv) == zero);
            CHECK_EQ(d_mv.r1s, 0u);
            CHECK_EQ(d_mv.r2s, 0u);
        }
        CHECK(DecodedInstr::from(zcmt::Decoder().decode(0xFFFFu)) == zero);
        PASS();
    }
}

int main() {
    printf("RISC-V reference model test suite\n");
    printf("==================================\n");
    
    test_common();
    test_rv32i_decode();
    test_rv32i_exec();
    test_rv32c();
    test_rv32a();
    test_bitmanip_zicond();
    test_rv32f();
    test_rv32fc();
    test_zc_extensions();
    test_zicsr();
    test_traps_interrupts();
    test_supervisor_user_mode();
    test_integration();
    test_step_opcode_injection();
    test_opgen_coverage();
    test_opgen_masks();
    test_illegal_opcodes();
    test_rv32i_semantics();
    test_rv32m_semantics();
    test_rv32a_semantics();
    test_rv32c_semantics();
    test_bitmanip_semantics();
    test_softfloat_matrix();
    test_priv_csr_zc_edge_cases();

    printf("==================================\n");
    printf("%d tests, %d failures\n", g_tests, g_failures);
    return g_failures == 0 ? 0 : 1;
}
