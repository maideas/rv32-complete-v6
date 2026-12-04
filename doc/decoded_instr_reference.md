# `DecodedInstr` Reference — Common Fields and Execution-Stage Requirements

This document describes the unified `DecodedInstr` field layout shared
across all 15 extension decoders and exposed at the top-level CPU in
[`riscv_cpu.hpp`](../riscv_cpu.hpp), as well as which extensions require
additional information beyond those six fields during execution.

For the full ISA overview and lockstep verification workflow, see
[README.md](../README.md). For CSR behavior, see
[riscv_csr_reference.md](riscv_csr_reference.md).

## Unified `DecodedInstr` Layout

Defined in [`riscv_common.hpp`](../riscv_common.hpp) and mirrored in
every extension's `DecodedInstr` struct (including
`zicsr::DecodedInstr`, aliased to `zicsr::DecodedCSRInstr`):

```cpp
struct DecodedInstr {
    uint8_t rd = 0;
    uint8_t rs1 = 0;
    uint8_t rs2 = 0;
    int32_t imm = 0;
    uint8_t funct3 = 0;
    uint8_t funct7 = 0;
};
```

Conventions:

- Every field not applicable to a given instruction format is set to `0`
  (no raw bit-slices from immediates or sub-opcode selectors leak into
  unused `rd`/`rs1`/`rs2`/`funct3`/`funct7` fields):
  - **U-type / J-type (`LUI`, `AUIPC`, `JAL`)**: `rs1 = rs2 = funct3 = funct7 = 0`.
  - **I-type ALU / Load / JALR / `FLW`**: `rs2 = funct7 = 0`.
  - **Shift-/bit-immediate I-type (`SLLI`, `SRLI`, `SRAI`, `RORI`, `BSETI`, `BCLRI`, `BINVI`, `BEXTI`)**: `rs2 = 0` (`shamt` is in `imm`; `funct7` is kept).
  - **Unary ops (`CLZ`, `CTZ`, `CPOP`, `SEXT.B/H`, `ZEXT.H`, `ORC.B`, `REV8`, `FSQRT.S`, `FCVT.*`, `FMV.*`, `FCLASS.S`)**: `rs2 = 0` (Zbb `OP-IMM` unary ops place their 5-bit `bits[24:20]` sub-opcode selector in `imm`).
  - **S-type / B-type (`SB`/`SH`/`SW`/`FSW`, `BEQ`–`BGEU`)**: `rd = funct7 = 0`.
  - **`FENCE` / `ECALL` / `EBREAK` / `MRET` / `SRET` / `WFI`**: all 6 fields `0` (`SFENCE.VMA` sets `rs1`, `rs2`, `funct7 = 0x09`).
  - **`FENCE.I`**: `rd = rs1 = rs2 = imm = funct7 = 0`, `funct3 = 0b001` (ignored encoding fields are zeroed).
- Immediate-like operands produced by an extension (signed/unsigned
  immediates, shift amounts `shamt`, 12-bit CSR addresses, Zcmp signed
  stack adjustments, and Zcmt jump-table indices) are assigned to `imm`.
- Extension-specific fields (`uimm`, `shamt`, `csr`, `rs3`, `rm`, `aq`,
  `rl`, `funct5`, `rlist`, `spimm`, `r1s`, `r2s`, `index`, `format`,
  `raw`, `type`) remain available on each extension's own `DecodedInstr`.
- Illegal encodings produce an all-zero `DecodedInstr` both at the CPU
  level and when calling any standalone extension decoder.

## Accessing `DecodedInstr` from `riscv_cpu.hpp`

Two entry points are available on `riscv::CPU` in
[`riscv_cpu.hpp`](../riscv_cpu.hpp) for comparing against an RTL
hardware decoder:

```cpp
riscv::CPU cpu(cfg);

// 1. Pure decode (16-bit compressed or 32-bit opcode, no state change):
riscv::DecodedInstr d = cpu.decode(opcode);
// d.rd, d.rs1, d.rs2, d.imm, d.funct3, d.funct7

// 2. Execution result from step(bus) or step(bus, opcode):
riscv::CPUExecResult r = cpu.step(bus, opcode);
// r.decoded == expected_hw_decoded   (operator== / operator!= provided)
```

`CPU::decode()` honors the enabled extensions in `CPUConfig` (including
prerequisite gating such as Zcb's dependency on M/Zbb and Zcmt's
dependency on C and Zicsr). On interrupts or fetch faults,
`CPUExecResult::decoded` is zero-initialized.

## Per-Extension Field Mapping

| Extension | Header | `rd` / `rs1` / `rs2` | `imm` | `funct3` / `funct7` |
|---|---|---|---|---|
| **RV32I** | [`riscv_rv32i.hpp`](../riscv_rv32i.hpp) | Format-valid registers only (`0` if unused) | Decoded immediate (`shamt` for `SLLI`/`SRLI`/`SRAI`; `0` for R-type, `FENCE`, `SYSTEM`) | `funct3` where defined (`0` for U/J/SYSTEM); `funct7` for R-type, shifts, `SFENCE.VMA` (`0` otherwise) |
| **RV32M** | [`riscv_rv32m.hpp`](../riscv_rv32m.hpp) | Standard fields | `0` | Standard fields |
| **RV32A** | [`riscv_rv32a.hpp`](../riscv_rv32a.hpp) | Standard fields (`rs2=0` for `LR.W`) | `0` | `funct3`, `funct7 = (funct5 << 2) \| (aq << 1) \| rl` |
| **RV32C** | [`riscv_rv32c.hpp`](../riscv_rv32c.hpp) | Decoded registers (`0` if unused; `rd=1` for `C.JAL`/`C.JALR`, `rs1=2` for SP-relative) | Decoded immediate (`shamt` for `C.SLLI`/`C.SRLI`/`C.SRAI`) | `0` / `0` |
| **RV32F** | [`riscv_rv32f.hpp`](../riscv_rv32f.hpp) | Format-valid registers only (`rs2=0` on `FLW` and unary ops; `rd=0` on `FSW`) | Sign-extended offset for `FLW`/`FSW`; `0` otherwise | `funct3` (`== rm` when applicable); `funct7` for OP-FP/FMA (`0` for `FLW`/`FSW`) |
| **RV32FC (Zcf)** | [`riscv_rv32fc.hpp`](../riscv_rv32fc.hpp) | Decoded registers (`rs1=2` for `C.FLWSP`/`C.FSWSP`, `0` if unused) | Mirrors `uimm` | `0` / `0` |
| **Zicsr** | [`riscv_zicsr.hpp`](../riscv_zicsr.hpp) | `rd`, `rs1` (`uimm` for immediate forms), `rs2 = 0` | 12-bit CSR address (mirrors `csr`) | `funct3`, `funct7 = 0` |
| **Zifencei** | [`riscv_zifencei.hpp`](../riscv_zifencei.hpp) | `0` / `0` / `0` (ignored fields zeroed) | `0` (ignored field zeroed) | `funct3 = 0b001`, `funct7 = 0` |
| **Zba** | [`riscv_zba.hpp`](../riscv_zba.hpp) | Standard fields | `0` | Standard fields |
| **Zbb** | [`riscv_zbb.hpp`](../riscv_zbb.hpp) | Format-valid registers (`rs2 = 0` for `RORI`, `ZEXT.H`, and unary I-type ops) | 5-bit `bits[24:20]` for `OP-IMM` ops (`shamt` for `RORI`, sub-opcode selector for `CLZ`/`CTZ`/`CPOP`/`SEXT.B`/`SEXT.H`/`ORC.B`/`REV8`); `0` for R-type | Standard fields |
| **Zbs** | [`riscv_zbs.hpp`](../riscv_zbs.hpp) | Format-valid registers (`rs2 = 0` for `BSETI`/`BCLRI`/`BINVI`/`BEXTI`) | `shamt` for `BSETI`/`BCLRI`/`BINVI`/`BEXTI`; `0` otherwise | Standard fields |
| **Zicond** | [`riscv_zicond.hpp`](../riscv_zicond.hpp) | Standard fields | `0` | Standard fields |
| **Zcb** | [`riscv_zcb.hpp`](../riscv_zcb.hpp) | Decoded registers (`0` if unused) | Mirrors `uimm` for loads/stores; `0` otherwise | `0` / `0` |
| **Zcmp** | [`riscv_zcmp.hpp`](../riscv_zcmp.hpp) | Push/pop: `rd=2`, `rs1=2`, `rs2=0`; `CM.MVSA01`: `rd=r1s'`, `rs1=10`, `rs2=11`; `CM.MVA01S`: `rd=10`, `rs1=r1s'`, `rs2=r2s'` | `-stack_adj` (`CM.PUSH`) / `+stack_adj` (`CM.POP*`); `0` for moves | `0` / `0` |
| **Zcmt** | [`riscv_zcmt.hpp`](../riscv_zcmt.hpp) | `rd = 1` (`CM.JALT`) / `0` (`CM.JT`), `rs1 = 0`, `rs2 = 0` | Table `index` (`0..255`) | `0` / `0` |

## Execution-Stage Requirements Beyond the Common Fields

Assuming the execution stage also receives the decoded instruction
**`type`** (operation/control), **`instr_size`** (`2` vs `4` for link
addresses and sequential next PC), and **`raw`** (faulting instruction
bits for `mtval`/`stval` on illegal-instruction traps), the 15
extensions fall into three categories.

### 1. Extensions That Genuinely Need Extra Fields

#### Zcmp ([`riscv_zcmp.hpp`](../riscv_zcmp.hpp))

Zcmp cannot be executed from `{type, rd, rs1, rs2, imm, funct3, funct7}`
alone:

- **`CM.PUSH` / `CM.POP` / `CM.POPRET` / `CM.POPRETZ`** require
  **`rlist`** (`4..15`) to identify which subset of `{ra, s0..s11}`
  (1–13 registers) is saved or restored. `rlist` cannot be uniquely
  recovered from `imm` (`±stack_adj`), because distinct `(rlist, spimm)`
  pairs yield the same frame size (for example, `rlist=4, spimm=0` and
  `rlist=7, spimm=0` both give `stack_adj = 16`, saving 1 vs 4
  registers).
- **`CM.MVSA01`** (`r1s' = a0; r2s' = a1`) writes **two arbitrary
  destination registers**. The common `DecodedInstr` holds only one
  destination (`rd = sreg_to_xreg(r1s)`), so a second destination field
  **`rd2 = sreg_to_xreg(r2s)`** is required by execution.
  *(By contrast, `CM.MVA01S` also writes two destinations, `a0` and
  `a1`, but both are fixed by the instruction type, while its two
  sources fit in `rs1` and `rs2`.)*

#### RV32F ([`riscv_rv32f.hpp`](../riscv_rv32f.hpp))

- **`FMADD.S` / `FMSUB.S` / `FNMADD.S` / `FNMSUB.S`** are R4-type
  instructions requiring a third FP source register **`rs3`**
  (`instr[31:27]`, a 3rd FP register-file read port). `rs3` is
  recoverable from **`funct7 >> 2`** (`funct7[6:2]`), and the rounding
  mode **`rm`** is already equal to **`funct3`** (`instr[14:12]`).
- Execution also needs to distinguish whether `rd`, `rs1`, and `rs2`
  address the **integer (`x`)** or **floating-point (`f`)** register
  file (derivable from `type`, e.g., `FLW`/`FSW`/`FCVT.*`/`FMV.*`/
  `FEQ.S`/`FLT.S`/`FLE.S`/`FCLASS.S`).

### 2. Extensions Whose Extra Operands Are Already Packed in the 6 Fields (or Ignored)

- **RV32A ([`riscv_rv32a.hpp`](../riscv_rv32a.hpp))**: ordering bits
  `aq` and `rl` live in `funct7[1:0]` (`aq = (funct7 >> 1) & 1`,
  `rl = funct7 & 1`), and `funct5` is `funct7 >> 2`.
- **Zicsr ([`riscv_zicsr.hpp`](../riscv_zicsr.hpp))**: the 12-bit CSR
  address is in `imm`, and the 5-bit `uimm` for `CSRRWI`/`CSRRSI`/
  `CSRRCI` is in `rs1`.
- **RV32I `FENCE` ([`riscv_rv32i.hpp`](../riscv_rv32i.hpp))**:
  `decode_fence()` leaves `imm = 0` because `FENCE` is a NOP in this
  single-hart model. A multi-hart or cache-coherent hardware core that
  honors `fm`/`pred`/`succ` (`instr[31:20]`) must decode those bits
  separately (or pass them via `imm`).

### 3. Extensions Fully Covered by the Common Fields

**RV32I** (aside from `FENCE` `fm`/`pred`/`succ` if modeled),
**RV32M**, **RV32A**, **RV32C**, **RV32FC (Zcf)**, **Zicsr**,
**Zifencei**, **Zba**, **Zbb**, **Zbs**, **Zicond**, **Zcb**, and
**Zcmt** require nothing beyond `{type, rd, rs1, rs2, imm, funct3,
funct7}` to execute.

## Minimal Hardware Decoder Extension Summary

For hardware implementations that include **F** and **Zcmp**, the
minimal extra decoder outputs beyond `{rd, rs1, rs2, imm, funct3,
funct7}` (and `type`/`instr_size`/`raw`) are:

| Field | Extension | Purpose |
|---|---|---|
| `uint8_t rs3` | RV32F | 3rd FP source register for `FMADD`/`FMSUB`/`FNMADD`/`FNMSUB` (or extract from `funct7 >> 2`) |
| `uint8_t rd2` | Zcmp | 2nd destination register `sreg_to_xreg(r2s)` for `CM.MVSA01` |
| `uint8_t rlist` | Zcmp | Register-list code (`4..15`) for `CM.PUSH`/`CM.POP`/`CM.POPRET`/`CM.POPRETZ` |

## Verification

Compile-time type checks across all 15 extension `DecodedInstr` structs
and `riscv::DecodedInstr`, plus runtime equivalence checks between
`CPU::decode()` and `CPUExecResult::decoded`, are verified in
[`test_riscv_model.cpp`](../test_riscv_model.cpp) (section `O7`).
