/*******************************************************************************
 * RISC-V RV32F Single-Precision Floating Point Extension Model
 * 
 * Decoder and executor for all RV32F floating-point instructions.
 * Uses injected Bus interface for memory access.
 * 
 * Instructions covered:
 *   Load/Store:
 *     - FLW (Floating Load Word)
 *     - FSW (Floating Store Word)
 *   
 *   Computational:
 *     - FADD.S, FSUB.S, FMUL.S, FDIV.S (Arithmetic)
 *     - FSQRT.S (Square Root)
 *     - FMIN.S, FMAX.S (Min/Max)
 *     - FMADD.S, FMSUB.S, FNMADD.S, FNMSUB.S (Fused Multiply-Add)
 *   
 *   Conversion:
 *     - FCVT.W.S, FCVT.WU.S (Float to Integer)
 *     - FCVT.S.W, FCVT.S.WU (Integer to Float)
 *   
 *   Move:
 *     - FMV.X.W (Float bits to Integer register)
 *     - FMV.W.X (Integer to Float bits)
 *   
 *   Compare:
 *     - FEQ.S, FLT.S, FLE.S (Comparison to integer register)
 *   
 *   Sign Injection:
 *     - FSGNJ.S, FSGNJN.S, FSGNJX.S
 *   
 *   Classification:
 *     - FCLASS.S (Classify floating-point value)
 * 
 * Rounding Modes (rm field):
 *   000 = RNE (Round to Nearest, ties to Even)
 *   001 = RTZ (Round towards Zero)
 *   010 = RDN (Round Down, towards -∞)
 *   011 = RUP (Round Up, towards +∞)
 *   100 = RMM (Round to Nearest, ties to Max Magnitude)
 *   111 = DYN (Dynamic, use frm CSR)
 * 
 * Implementation notes (bit-exact IEEE 754-2008 binary32 softfloat):
 *   - All arithmetic, FMA, sqrt, comparisons, min/max, and conversions are
 *     implemented purely in portable integer arithmetic (no host FPU or
 *     <cfenv> dependency), so results and exception flags are identical
 *     across hosts, architectures, and optimization levels.
 *   - All five RISC-V rounding modes (RNE, RTZ, RDN, RUP, RMM) are exact
 *     for every instruction, including FMA and integer-to-float conversions.
 *   - Underflow (UF) uses IEEE 754-2008 after-rounding tininess detection.
 *   - FMA negates before rounding (FNMADD/FNMSUB) and raises NV on
 *     (0 * inf) + qNaN per the RISC-V F specification.
 *   - All arithmetic results that are NaN are canonicalized to 0x7FC00000.
 ******************************************************************************/

#ifndef RISCV_RV32F_HPP
#define RISCV_RV32F_HPP

#include "riscv_common.hpp"
#include <cstring>

namespace riscv {
namespace rv32f {

// ============================================================================
// Floating Point Register File
// ============================================================================

class FRegFile {
    uint32_t regs[32] = {0};  // Store as raw bits
    
public:
    // Read raw bits
    uint32_t read_bits(uint8_t idx) const {
        return regs[idx & 0x1F];
    }
    
    // Write raw bits
    void write_bits(uint8_t idx, uint32_t val) {
        regs[idx & 0x1F] = val;
    }
    
    // Read as float
    float read(uint8_t idx) const {
        uint32_t bits = regs[idx & 0x1F];
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
    
    // Write as float
    void write(uint8_t idx, float val) {
        uint32_t bits;
        std::memcpy(&bits, &val, sizeof(bits));
        regs[idx & 0x1F] = bits;
    }
    
    // NaN boxing helpers (for RV64F compatibility, not strictly needed for RV32F)
    static bool is_nan_boxed(uint64_t val) {
        return (val >> 32) == 0xFFFFFFFF;
    }
};

// ============================================================================
// Floating Point CSRs (FCSR)
// ============================================================================

// Rounding modes
enum class RoundingMode : uint8_t {
    RNE = 0b000,  // Round to Nearest, ties to Even
    RTZ = 0b001,  // Round towards Zero
    RDN = 0b010,  // Round Down (towards -∞)
    RUP = 0b011,  // Round Up (towards +∞)
    RMM = 0b100,  // Round to Nearest, ties to Max Magnitude
    // 101, 110 reserved
    DYN = 0b111   // Dynamic (use frm CSR)
};

// Exception flags (fflags)
struct FFlags {
    bool NX : 1;  // Inexact
    bool UF : 1;  // Underflow
    bool OF : 1;  // Overflow
    bool DZ : 1;  // Divide by Zero
    bool NV : 1;  // Invalid Operation
    
    FFlags() : NX(false), UF(false), OF(false), DZ(false), NV(false) {}
    
    uint8_t to_bits() const {
        return (NV << 4) | (DZ << 3) | (OF << 2) | (UF << 1) | NX;
    }
    
    void from_bits(uint8_t b) {
        NX = b & 1;
        UF = (b >> 1) & 1;
        OF = (b >> 2) & 1;
        DZ = (b >> 3) & 1;
        NV = (b >> 4) & 1;
    }
    
    void clear() { NX = UF = OF = DZ = NV = false; }
    
    void merge(const FFlags& other) {
        NX |= other.NX;
        UF |= other.UF;
        OF |= other.OF;
        DZ |= other.DZ;
        NV |= other.NV;
    }
};

// Combined FCSR
class FCSR {
public:
    FFlags fflags;
    RoundingMode frm = RoundingMode::RNE;
    
    uint32_t read() const {
        return (static_cast<uint32_t>(frm) << 5) | fflags.to_bits();
    }
    
    void write(uint32_t val) {
        fflags.from_bits(val & 0x1F);
        frm = static_cast<RoundingMode>((val >> 5) & 0x7);
    }
    
    // Get effective rounding mode (resolve DYN)
    RoundingMode effective_rm(RoundingMode instr_rm) const {
        return (instr_rm == RoundingMode::DYN) ? frm : instr_rm;
    }
};

// ============================================================================
// Float Classification
// ============================================================================

enum class FClass : uint32_t {
    NEG_INF      = 1 << 0,   // Negative infinity
    NEG_NORMAL   = 1 << 1,   // Negative normal
    NEG_SUBNORM  = 1 << 2,   // Negative subnormal
    NEG_ZERO     = 1 << 3,   // Negative zero
    POS_ZERO     = 1 << 4,   // Positive zero
    POS_SUBNORM  = 1 << 5,   // Positive subnormal
    POS_NORMAL   = 1 << 6,   // Positive normal
    POS_INF      = 1 << 7,   // Positive infinity
    SIGNALING_NAN= 1 << 8,   // Signaling NaN
    QUIET_NAN    = 1 << 9    // Quiet NaN
};

inline uint32_t classify_float(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    
    bool sign = (bits >> 31) & 1;
    uint32_t exp = (bits >> 23) & 0xFF;
    uint32_t frac = bits & 0x7FFFFF;
    
    if (exp == 0xFF) {
        if (frac == 0) {
            return sign ? static_cast<uint32_t>(FClass::NEG_INF) 
                        : static_cast<uint32_t>(FClass::POS_INF);
        } else if (frac & 0x400000) {
            return static_cast<uint32_t>(FClass::QUIET_NAN);
        } else {
            return static_cast<uint32_t>(FClass::SIGNALING_NAN);
        }
    } else if (exp == 0) {
        if (frac == 0) {
            return sign ? static_cast<uint32_t>(FClass::NEG_ZERO)
                        : static_cast<uint32_t>(FClass::POS_ZERO);
        } else {
            return sign ? static_cast<uint32_t>(FClass::NEG_SUBNORM)
                        : static_cast<uint32_t>(FClass::POS_SUBNORM);
        }
    } else {
        return sign ? static_cast<uint32_t>(FClass::NEG_NORMAL)
                    : static_cast<uint32_t>(FClass::POS_NORMAL);
    }
}

// Canonical NaN
inline float canonical_nan() {
    uint32_t bits = 0x7FC00000u;  // Quiet NaN
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ============================================================================
// Portable Bit-Exact IEEE 754-2008 Binary32 SoftFloat Engine
// ============================================================================

namespace softfloat {

constexpr uint32_t CANONICAL_QNAN = 0x7FC00000u;
constexpr uint32_t POS_INF        = 0x7F800000u;
constexpr uint32_t NEG_INF        = 0xFF800000u;
constexpr uint32_t POS_ZERO       = 0x00000000u;
constexpr uint32_t NEG_ZERO       = 0x80000000u;

inline bool is_nan(uint32_t u)  { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
inline bool is_snan(uint32_t u) { return is_nan(u) && ((u & 0x00400000u) == 0); }
inline bool is_inf(uint32_t u)  { return (u & 0x7FFFFFFFu) == 0x7F800000u; }
inline bool is_zero(uint32_t u) { return (u & 0x7FFFFFFFu) == 0u; }
inline bool sign_of(uint32_t u) { return (u >> 31) != 0; }

inline float bits_to_float(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline int clz32(uint32_t x) {
    if (x == 0) return 32;
    int n = 0;
    if ((x & 0xFFFF0000u) == 0) { n += 16; x <<= 16; }
    if ((x & 0xFF000000u) == 0) { n += 8;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0) { n += 4;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0) { n += 2;  x <<= 2;  }
    if ((x & 0x80000000u) == 0) { n += 1; }
    return n;
}

inline int clz64(uint64_t x) {
    if (x == 0) return 64;
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    return (hi != 0) ? clz32(hi) : (32 + clz32(static_cast<uint32_t>(x)));
}

inline uint32_t shift_right_jam32(uint32_t a, int dist) {
    if (dist <= 0) return a;
    if (dist >= 32) return (a != 0) ? 1u : 0u;
    return (a >> dist) | (((a << (32 - dist)) != 0) ? 1u : 0u);
}

inline uint64_t shift_right_jam64(uint64_t a, int dist) {
    if (dist <= 0) return a;
    if (dist >= 64) return (a != 0) ? 1ULL : 0ULL;
    return (a >> dist) | (((a << (64 - dist)) != 0) ? 1ULL : 0ULL);
}

struct UnpackedF32 {
    bool sign;
    int32_t exp;    // biased exponent (normal: 1..254, subnormal: <= 0)
    uint32_t sig;   // 24-bit normalized significand [0x00800000, 0x00FFFFFF]
};

inline UnpackedF32 unpack_finite_nonzero(uint32_t u) {
    UnpackedF32 r;
    r.sign = sign_of(u);
    uint32_t raw_exp = (u >> 23) & 0xFFu;
    uint32_t frac = u & 0x7FFFFFu;
    if (raw_exp == 0) {
        int shift = clz32(frac) - 8;  // places leading 1 at bit 23
        r.sig = frac << shift;
        r.exp = 1 - shift;
    } else {
        r.sig = 0x00800000u | frac;
        r.exp = static_cast<int32_t>(raw_exp);
    }
    return r;
}

// Round and pack a normalized binary32 value:
//   sig in [0x40000000, 0x7FFFFFFF] (bit 30 = implicit 1, [29:7] = 23 frac
//   bits, [6:0] = 7 rounding/sticky bits with bit 6 = 0x40 half-ULP).
//   biased_exp is the IEEE biased exponent (127 for [1.0, 2.0)).
// Implements IEEE 754-2008 after-rounding tininess detection (RISC-V spec).
inline uint32_t round_pack_f32(bool sign, int32_t biased_exp, uint32_t sig,
                               RoundingMode rm, FFlags& flags) {
    uint32_t round_inc;
    switch (rm) {
        case RoundingMode::RNE:
        case RoundingMode::RMM:
            round_inc = 0x40u;
            break;
        case RoundingMode::RTZ:
            round_inc = 0x00u;
            break;
        case RoundingMode::RDN:
            round_inc = sign ? 0x7Fu : 0x00u;
            break;
        case RoundingMode::RUP:
            round_inc = sign ? 0x00u : 0x7Fu;
            break;
        default:
            round_inc = 0x40u;
            break;
    }

    uint32_t sign_bit = sign ? 0x80000000u : 0u;

    // Subnormal / underflow region (|value| < 2^-126)
    if (biased_exp <= 0) {
        // After-rounding tininess: tiny iff the value rounded to 24 bits with
        // unbounded exponent range still has magnitude < 2^-126.
        bool is_tiny = (biased_exp < 0) || ((sig + round_inc) < 0x80000000u);
        sig = shift_right_jam32(sig, 1 - biased_exp);
        uint32_t round_bits = sig & 0x7Fu;
        if (round_bits != 0) {
            flags.NX = true;
            if (is_tiny) flags.UF = true;
        }
        uint32_t rounded = (sig + round_inc) >> 7;
        if (rm == RoundingMode::RNE && round_bits == 0x40u) {
            rounded &= ~1u;
        }
        // rounded == 0 -> signed zero; 1..0x7FFFFF -> subnormal;
        // 0x800000 -> min normal (exp=1, frac=0).
        return sign_bit | rounded;
    }

    // Normal / overflow region
    uint32_t round_bits = sig & 0x7Fu;
    uint32_t rounded = (sig + round_inc) >> 7;
    if (rm == RoundingMode::RNE && round_bits == 0x40u) {
        rounded &= ~1u;
    }
    if (rounded >= 0x01000000u) {
        rounded >>= 1;
        biased_exp++;
    }
    if (biased_exp >= 0xFF) {
        flags.OF = true;
        flags.NX = true;
        return sign_bit | ((round_inc == 0u) ? 0x7F7FFFFFu : POS_INF);
    }
    if (round_bits != 0) {
        flags.NX = true;
    }
    return sign_bit | (static_cast<uint32_t>(biased_exp) << 23) | (rounded & 0x7FFFFFu);
}

inline uint32_t fadd_s(uint32_t a, uint32_t b, RoundingMode rm, FFlags& flags) {
    if (is_nan(a) || is_nan(b)) {
        if (is_snan(a) || is_snan(b)) flags.NV = true;
        return CANONICAL_QNAN;
    }
    bool sa = sign_of(a), sb = sign_of(b);
    if (is_inf(a) && is_inf(b)) {
        if (sa != sb) { flags.NV = true; return CANONICAL_QNAN; }
        return a;
    }
    if (is_inf(a)) return a;
    if (is_inf(b)) return b;
    if (is_zero(a) && is_zero(b)) {
        if (sa == sb) return a;
        return (rm == RoundingMode::RDN) ? NEG_ZERO : POS_ZERO;
    }
    if (is_zero(a)) return b;
    if (is_zero(b)) return a;

    UnpackedF32 ua = unpack_finite_nonzero(a);
    UnpackedF32 ub = unpack_finite_nonzero(b);

    // Order so |ua| >= |ub|
    if (ua.exp < ub.exp || (ua.exp == ub.exp && ua.sig < ub.sig)) {
        UnpackedF32 tmp = ua; ua = ub; ub = tmp;
    }
    int32_t diff = ua.exp - ub.exp;

    if (ua.sign == ub.sign) {
        uint64_t ma = static_cast<uint64_t>(ua.sig) << 7;
        uint64_t mb = shift_right_jam64(static_cast<uint64_t>(ub.sig) << 7, diff);
        uint64_t sum = ma + mb;
        int32_t exp = ua.exp;
        if (sum >= 0x80000000ULL) {
            sum = shift_right_jam64(sum, 1);
            exp++;
        }
        return round_pack_f32(ua.sign, exp, static_cast<uint32_t>(sum), rm, flags);
    } else {
        if (diff == 0 && ua.sig == ub.sig) {
            return (rm == RoundingMode::RDN) ? NEG_ZERO : POS_ZERO;
        }
        // Align at bit 53 (30 extra bits below bit 23): for diff <= 29 the
        // subtraction is exact; for diff >= 30, ub < 2^-29 * ua so ub is a
        // single sticky bit at bit 0 while ua has bit 0 == 0.
        uint64_t ma = static_cast<uint64_t>(ua.sig) << 30;
        uint64_t mb = (diff <= 29)
                      ? (static_cast<uint64_t>(ub.sig) << (30 - diff))
                      : 1ULL;
        uint64_t res = ma - mb;
        int lz = clz64(res);
        // Initial MSB of ma was bit 53 (lz = 10). Delta = (63 - lz) - 53 = 10 - lz.
        int32_t exp = ua.exp + (10 - lz);
        int rshift = 33 - lz;  // move MSB (63 - lz) to bit 30
        uint32_t sig32;
        if (rshift >= 0) {
            sig32 = static_cast<uint32_t>(shift_right_jam64(res, rshift));
        } else {
            sig32 = static_cast<uint32_t>(res << (-rshift));
        }
        return round_pack_f32(ua.sign, exp, sig32, rm, flags);
    }
}

inline uint32_t fsub_s(uint32_t a, uint32_t b, RoundingMode rm, FFlags& flags) {
    return fadd_s(a, b ^ 0x80000000u, rm, flags);
}

inline uint32_t fmul_s(uint32_t a, uint32_t b, RoundingMode rm, FFlags& flags) {
    if (is_nan(a) || is_nan(b)) {
        if (is_snan(a) || is_snan(b)) flags.NV = true;
        return CANONICAL_QNAN;
    }
    bool sign = sign_of(a) ^ sign_of(b);
    uint32_t sign_bit = sign ? 0x80000000u : 0u;
    if (is_inf(a)) {
        if (is_zero(b)) { flags.NV = true; return CANONICAL_QNAN; }
        return sign_bit | POS_INF;
    }
    if (is_inf(b)) {
        if (is_zero(a)) { flags.NV = true; return CANONICAL_QNAN; }
        return sign_bit | POS_INF;
    }
    if (is_zero(a) || is_zero(b)) return sign_bit;

    UnpackedF32 ua = unpack_finite_nonzero(a);
    UnpackedF32 ub = unpack_finite_nonzero(b);
    int32_t exp = ua.exp + ub.exp - 127;
    uint64_t prod = static_cast<uint64_t>(ua.sig) * static_cast<uint64_t>(ub.sig);
    uint32_t sig;
    if (prod & (1ULL << 47)) {
        sig = static_cast<uint32_t>(shift_right_jam64(prod, 17));
        exp++;
    } else {
        sig = static_cast<uint32_t>(shift_right_jam64(prod, 16));
    }
    return round_pack_f32(sign, exp, sig, rm, flags);
}

inline uint32_t fdiv_s(uint32_t a, uint32_t b, RoundingMode rm, FFlags& flags) {
    if (is_nan(a) || is_nan(b)) {
        if (is_snan(a) || is_snan(b)) flags.NV = true;
        return CANONICAL_QNAN;
    }
    bool sign = sign_of(a) ^ sign_of(b);
    uint32_t sign_bit = sign ? 0x80000000u : 0u;
    if (is_inf(a)) {
        if (is_inf(b)) { flags.NV = true; return CANONICAL_QNAN; }
        return sign_bit | POS_INF;
    }
    if (is_inf(b)) return sign_bit;
    if (is_zero(b)) {
        if (is_zero(a)) { flags.NV = true; return CANONICAL_QNAN; }
        flags.DZ = true;
        return sign_bit | POS_INF;
    }
    if (is_zero(a)) return sign_bit;

    UnpackedF32 ua = unpack_finite_nonzero(a);
    UnpackedF32 ub = unpack_finite_nonzero(b);
    int32_t exp = ua.exp - ub.exp + 127;
    uint64_t sig_a = ua.sig;
    uint64_t sig_b = ub.sig;
    if (sig_a < sig_b) {
        sig_a <<= 1;
        exp--;
    }
    uint64_t num = sig_a << 30;
    uint64_t q = num / sig_b;
    uint64_t rem = num % sig_b;
    if (rem != 0) q |= 1ULL;
    return round_pack_f32(sign, exp, static_cast<uint32_t>(q), rm, flags);
}

inline uint32_t isqrt64(uint64_t n) {
    uint64_t res = 0;
    uint64_t bit = 1ULL << 62;
    while (bit > n) bit >>= 2;
    while (bit != 0) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<uint32_t>(res);
}

inline uint32_t fsqrt_s(uint32_t a, RoundingMode rm, FFlags& flags) {
    if (is_nan(a)) {
        if (is_snan(a)) flags.NV = true;
        return CANONICAL_QNAN;
    }
    if (is_zero(a)) return a;
    if (sign_of(a)) {
        flags.NV = true;
        return CANONICAL_QNAN;
    }
    if (is_inf(a)) return POS_INF;

    UnpackedF32 ua = unpack_finite_nonzero(a);
    int32_t e = ua.exp - 127;
    int32_t half_e = (e >= 0) ? (e / 2) : ((e - 1) / 2);
    int32_t res_exp = half_e + 127;
    int odd = e - half_e * 2;  // 0 or 1
    uint64_t radicand = static_cast<uint64_t>(ua.sig) << (37 + odd);
    uint32_t q = isqrt64(radicand);
    if (static_cast<uint64_t>(q) * static_cast<uint64_t>(q) < radicand) {
        q |= 1u;
    }
    return round_pack_f32(false, res_exp, q, rm, flags);
}

// Single-rounding fused multiply-add: (a * b) + c.
// For FMSUB/FNMSUB/FNMADD, negate the operand sign bits before calling.
inline uint32_t fma_s(uint32_t a, uint32_t b, uint32_t c,
                      RoundingMode rm, FFlags& flags) {
    bool ab_zero_inf = (is_zero(a) && is_inf(b)) || (is_inf(a) && is_zero(b));
    if (is_nan(a) || is_nan(b) || is_nan(c)) {
        // Per RISC-V F spec, (0 * inf) + qNaN must raise NV.
        if (is_snan(a) || is_snan(b) || is_snan(c) || ab_zero_inf) {
            flags.NV = true;
        }
        return CANONICAL_QNAN;
    }
    if (ab_zero_inf) {
        flags.NV = true;
        return CANONICAL_QNAN;
    }
    bool sign_p = sign_of(a) ^ sign_of(b);
    bool sign_c = sign_of(c);
    if (is_inf(a) || is_inf(b)) {
        if (is_inf(c) && sign_c != sign_p) {
            flags.NV = true;
            return CANONICAL_QNAN;
        }
        return (sign_p ? 0x80000000u : 0u) | POS_INF;
    }
    if (is_inf(c)) return c;
    if (is_zero(a) || is_zero(b)) {
        if (is_zero(c)) {
            if (sign_p == sign_c) return sign_p ? NEG_ZERO : POS_ZERO;
            return (rm == RoundingMode::RDN) ? NEG_ZERO : POS_ZERO;
        }
        return c;
    }
    if (is_zero(c)) {
        return fmul_s(a, b, rm, flags);
    }

    UnpackedF32 ua = unpack_finite_nonzero(a);
    UnpackedF32 ub = unpack_finite_nonzero(b);
    UnpackedF32 uc = unpack_finite_nonzero(c);

    // Exact 48-bit normalized product (bit 47 == 1)
    uint64_t prod = static_cast<uint64_t>(ua.sig) * static_cast<uint64_t>(ub.sig);
    int32_t exp_p = ua.exp + ub.exp - 127;
    if (prod & (1ULL << 47)) {
        exp_p++;
    } else {
        prod <<= 1;
    }
    // Exact 48-bit normalized addend (bit 47 == 1)
    uint64_t sc = static_cast<uint64_t>(uc.sig) << 24;
    int32_t exp_c = uc.exp;

    if (exp_p == exp_c && prod == sc && sign_p != sign_c) {
        return (rm == RoundingMode::RDN) ? NEG_ZERO : POS_ZERO;
    }

    // Order so A >= B in magnitude
    bool sign_A = sign_p, sign_B = sign_c;
    int32_t exp_A = exp_p, exp_B = exp_c;
    uint64_t sig_A = prod, sig_B = sc;
    if (exp_A < exp_B || (exp_A == exp_B && sig_A < sig_B)) {
        bool ts = sign_A; sign_A = sign_B; sign_B = ts;
        int32_t te = exp_A; exp_A = exp_B; exp_B = te;
        uint64_t tg = sig_A; sig_A = sig_B; sig_B = tg;
    }

    int32_t diff = exp_A - exp_B;
    uint64_t a_hi = sig_A << 14;  // MSB at bit 61; 126 bits of total precision
    uint64_t b_init = sig_B << 14;
    uint64_t b_hi = 0, b_lo = 0;

    if (diff == 0) {
        b_hi = b_init;
    } else if (diff < 64) {
        b_hi = b_init >> diff;
        b_lo = b_init << (64 - diff);
    } else if (diff < 128) {
        int s = diff - 64;
        b_lo = (s == 0) ? b_init : shift_right_jam64(b_init, s);
    } else {
        b_lo = 1ULL;
    }

    uint64_t res_hi, res_lo;
    if (sign_A == sign_B) {
        res_hi = a_hi + b_hi;
        res_lo = b_lo;  // a_lo == 0 so no carry from lo
    } else {
        uint64_t borrow = (b_lo != 0) ? 1ULL : 0ULL;
        res_lo = 0ULL - b_lo;
        res_hi = a_hi - b_hi - borrow;
    }

    // res_hi is mathematically guaranteed >= (1 << 13).
    int lz = clz64(res_hi);
    exp_A += (2 - lz);  // initial MSB was bit 61; current MSB is 63 - lz
    int rshift = 33 - lz;
    uint32_t sig32;
    if (rshift > 0) {
        sig32 = static_cast<uint32_t>(
            shift_right_jam64(res_hi, rshift) | ((res_lo != 0) ? 1ULL : 0ULL));
    } else if (rshift == 0) {
        sig32 = static_cast<uint32_t>(res_hi) | ((res_lo != 0) ? 1u : 0u);
    } else {
        int lshift = -rshift;
        uint64_t top = (res_hi << lshift) | (res_lo >> (64 - lshift));
        uint64_t rem = res_lo << lshift;
        sig32 = static_cast<uint32_t>(top) | ((rem != 0) ? 1u : 0u);
    }
    return round_pack_f32(sign_A, exp_A, sig32, rm, flags);
}

inline uint32_t fcvt_int_s(uint32_t a, bool is_signed,
                           RoundingMode rm, FFlags& flags) {
    if (is_nan(a)) {
        flags.NV = true;
        return is_signed ? 0x7FFFFFFFu : 0xFFFFFFFFu;
    }
    bool sign = sign_of(a);
    uint32_t raw_exp = (a >> 23) & 0xFFu;
    uint32_t frac = a & 0x7FFFFFu;
    if (raw_exp == 0xFFu) {
        flags.NV = true;
        if (is_signed) return sign ? 0x80000000u : 0x7FFFFFFFu;
        return sign ? 0u : 0xFFFFFFFFu;
    }
    if (raw_exp == 0 && frac == 0) return 0u;

    uint64_t int_part = 0;
    bool nonzero_frac = false;
    bool eq_half = false;
    bool gt_half = false;

    if (raw_exp == 0) {
        nonzero_frac = true;
    } else {
        int32_t e = static_cast<int32_t>(raw_exp) - 127;
        uint64_t sig = 0x00800000ULL | frac;
        if (e >= 32) {
            flags.NV = true;
            if (is_signed) return sign ? 0x80000000u : 0x7FFFFFFFu;
            return sign ? 0u : 0xFFFFFFFFu;
        }
        if (e < -1) {
            nonzero_frac = true;
        } else if (e == -1) {
            nonzero_frac = true;
            eq_half = (frac == 0);
            gt_half = (frac != 0);
        } else if (e >= 23) {
            int_part = sig << (e - 23);
        } else {
            int frac_bits = 23 - e;
            int_part = sig >> frac_bits;
            uint64_t rem = sig & ((1ULL << frac_bits) - 1);
            uint64_t half = 1ULL << (frac_bits - 1);
            nonzero_frac = (rem != 0);
            eq_half = (rem == half);
            gt_half = (rem > half);
        }
    }

    bool inc = false;
    switch (rm) {
        case RoundingMode::RNE: inc = gt_half || (eq_half && ((int_part & 1ULL) != 0)); break;
        case RoundingMode::RMM: inc = gt_half || eq_half; break;
        case RoundingMode::RTZ: inc = false; break;
        case RoundingMode::RDN: inc = sign && nonzero_frac; break;
        case RoundingMode::RUP: inc = !sign && nonzero_frac; break;
        default: break;
    }

    uint64_t mag = int_part + (inc ? 1ULL : 0ULL);
    if (is_signed) {
        if (sign) {
            if (mag > 0x80000000ULL) { flags.NV = true; return 0x80000000u; }
            if (nonzero_frac) flags.NX = true;
            return static_cast<uint32_t>(0ULL - mag);
        } else {
            if (mag > 0x7FFFFFFFULL) { flags.NV = true; return 0x7FFFFFFFu; }
            if (nonzero_frac) flags.NX = true;
            return static_cast<uint32_t>(mag);
        }
    } else {
        if (sign) {
            if (mag != 0) { flags.NV = true; return 0u; }
            if (nonzero_frac) flags.NX = true;
            return 0u;
        } else {
            if (mag > 0xFFFFFFFFULL) { flags.NV = true; return 0xFFFFFFFFu; }
            if (nonzero_frac) flags.NX = true;
            return static_cast<uint32_t>(mag);
        }
    }
}

inline uint32_t fcvt_s_wu(uint32_t a, RoundingMode rm, FFlags& flags) {
    if (a == 0) return POS_ZERO;
    int lz = clz32(a);
    int32_t exp = 127 + (31 - lz);
    uint32_t sig = (lz == 0) ? shift_right_jam32(a, 1) : (a << (lz - 1));
    return round_pack_f32(false, exp, sig, rm, flags);
}

inline uint32_t fcvt_s_w(int32_t a, RoundingMode rm, FFlags& flags) {
    if (a == 0) return POS_ZERO;
    bool sign = (a < 0);
    uint32_t mag = sign ? (0u - static_cast<uint32_t>(a)) : static_cast<uint32_t>(a);
    int lz = clz32(mag);
    int32_t exp = 127 + (31 - lz);
    uint32_t sig = (lz == 0) ? shift_right_jam32(mag, 1) : (mag << (lz - 1));
    return round_pack_f32(sign, exp, sig, rm, flags);
}

inline int ordered_cmp(uint32_t a, uint32_t b) {
    if (is_zero(a) && is_zero(b)) return 0;
    bool sa = sign_of(a), sb = sign_of(b);
    if (sa != sb) return sa ? -1 : 1;
    if (a == b) return 0;
    return (sa ? (a > b) : (a < b)) ? -1 : 1;
}

inline uint32_t fmin_s(uint32_t a, uint32_t b, FFlags& flags) {
    if (is_snan(a) || is_snan(b)) flags.NV = true;
    if (is_nan(a) && is_nan(b)) return CANONICAL_QNAN;
    if (is_nan(a)) return b;
    if (is_nan(b)) return a;
    if (is_zero(a) && is_zero(b)) {
        return (sign_of(a) || sign_of(b)) ? NEG_ZERO : POS_ZERO;
    }
    return (ordered_cmp(a, b) <= 0) ? a : b;
}

inline uint32_t fmax_s(uint32_t a, uint32_t b, FFlags& flags) {
    if (is_snan(a) || is_snan(b)) flags.NV = true;
    if (is_nan(a) && is_nan(b)) return CANONICAL_QNAN;
    if (is_nan(a)) return b;
    if (is_nan(b)) return a;
    if (is_zero(a) && is_zero(b)) {
        return (!sign_of(a) || !sign_of(b)) ? POS_ZERO : NEG_ZERO;
    }
    return (ordered_cmp(a, b) >= 0) ? a : b;
}

inline uint32_t feq_s(uint32_t a, uint32_t b, FFlags& flags) {
    if (is_nan(a) || is_nan(b)) {
        if (is_snan(a) || is_snan(b)) flags.NV = true;
        return 0u;
    }
    return (ordered_cmp(a, b) == 0) ? 1u : 0u;
}

inline uint32_t flt_s(uint32_t a, uint32_t b, FFlags& flags) {
    if (is_nan(a) || is_nan(b)) {
        flags.NV = true;
        return 0u;
    }
    return (ordered_cmp(a, b) < 0) ? 1u : 0u;
}

inline uint32_t fle_s(uint32_t a, uint32_t b, FFlags& flags) {
    if (is_nan(a) || is_nan(b)) {
        flags.NV = true;
        return 0u;
    }
    return (ordered_cmp(a, b) <= 0) ? 1u : 0u;
}

} // namespace softfloat

// ============================================================================
// Instruction Types
// ============================================================================

enum class InstrType {
    // Load/Store
    FLW,
    FSW,
    
    // Computational
    FADD_S,
    FSUB_S,
    FMUL_S,
    FDIV_S,
    FSQRT_S,
    FMIN_S,
    FMAX_S,
    
    // Fused Multiply-Add
    FMADD_S,
    FMSUB_S,
    FNMADD_S,
    FNMSUB_S,
    
    // Conversion
    FCVT_W_S,   // Float to signed int
    FCVT_WU_S,  // Float to unsigned int
    FCVT_S_W,   // Signed int to float
    FCVT_S_WU,  // Unsigned int to float
    
    // Move
    FMV_X_W,    // Float bits to integer reg
    FMV_W_X,    // Integer to float bits
    
    // Compare
    FEQ_S,
    FLT_S,
    FLE_S,
    
    // Sign Injection
    FSGNJ_S,
    FSGNJN_S,
    FSGNJX_S,
    
    // Classification
    FCLASS_S,
    
    ILLEGAL
};

// ============================================================================
// Decoded Instruction
// ============================================================================

struct DecodedInstr {
    InstrType type;
    uint8_t rd;         // Destination register (int or float depending on instr)
    uint8_t rs1;        // Source register 1
    uint8_t rs2;        // Source register 2
    uint8_t rs3;        // Source register 3 (for fused multiply-add)
    uint8_t rm;         // Rounding mode
    int32_t imm;        // Immediate (for load/store)
    uint8_t funct7;
    uint8_t funct3;
    uint32_t raw;
    
    std::string mnemonic() const;
    
    RoundingMode rounding_mode() const {
        return static_cast<RoundingMode>(rm);
    }
};

// ============================================================================
// Execution Result
// ============================================================================

struct ExecResult {
    bool valid;
    FFlags flags;           // Exception flags raised
    uint32_t int_result;    // Integer result (for FMV.X.W, FCVT, compare)
    float float_result;     // Float result
    bool wrote_int_reg;     // Result goes to integer register
    bool wrote_float_reg;   // Result goes to float register
    bool memory_read;
    bool memory_written;
    uint32_t trap_cause;    // Exception cause when !valid
    uint32_t trap_value;    // Value for mtval (faulting address / instruction)
    std::string error;
};

// ============================================================================
// Opcodes and Function Codes
// ============================================================================

namespace opcode {
    constexpr uint8_t LOAD_FP  = 0b0000111;  // FLW
    constexpr uint8_t STORE_FP = 0b0100111;  // FSW
    constexpr uint8_t MADD     = 0b1000011;  // FMADD.S
    constexpr uint8_t MSUB     = 0b1000111;  // FMSUB.S
    constexpr uint8_t NMSUB    = 0b1001011;  // FNMSUB.S
    constexpr uint8_t NMADD    = 0b1001111;  // FNMADD.S
    constexpr uint8_t OP_FP    = 0b1010011;  // All other F instructions
}

namespace funct7 {
    constexpr uint8_t FADD_S    = 0b0000000;
    constexpr uint8_t FSUB_S    = 0b0000100;
    constexpr uint8_t FMUL_S    = 0b0001000;
    constexpr uint8_t FDIV_S    = 0b0001100;
    constexpr uint8_t FSQRT_S   = 0b0101100;
    constexpr uint8_t FSGNJ_S   = 0b0010000;
    constexpr uint8_t FMINMAX_S = 0b0010100;
    constexpr uint8_t FCVT_W_S  = 0b1100000;
    constexpr uint8_t FMV_FCLASS= 0b1110000;
    constexpr uint8_t FCMP_S    = 0b1010000;
    constexpr uint8_t FCVT_S_W  = 0b1101000;
    constexpr uint8_t FMV_W_X   = 0b1111000;
}

namespace funct3 {
    constexpr uint8_t W = 0b010;  // Word width for load/store
}

// ============================================================================
// Decoder
// ============================================================================

class Decoder {
public:
    DecodedInstr decode(uint32_t instr) const {
        DecodedInstr d;
        d.raw = instr;
        d.type = InstrType::ILLEGAL;
        d.rd = 0;
        d.rs1 = 0;
        d.rs2 = 0;
        d.rs3 = 0;
        d.rm = 0;
        d.imm = 0;
        d.funct3 = 0;
        d.funct7 = 0;
        
        uint8_t op = bits(instr, 6, 0);
        uint8_t rd = bits(instr, 11, 7);
        uint8_t rs1 = bits(instr, 19, 15);
        uint8_t rs2 = bits(instr, 24, 20);
        uint8_t rs3 = bits(instr, 31, 27);
        uint8_t funct3 = bits(instr, 14, 12);
        uint8_t funct7 = bits(instr, 31, 25);
        
        switch (op) {
            case opcode::LOAD_FP:
                if (funct3 == funct3::W) {
                    d.type = InstrType::FLW;
                    d.rd = rd;
                    d.rs1 = rs1;
                    d.funct3 = funct3;
                    // 12-bit immediate: sign bit is at position 11
                    d.imm = sign_extend(bits(instr, 31, 20), 11);
                }
                break;
                
            case opcode::STORE_FP:
                if (funct3 == funct3::W) {
                    d.type = InstrType::FSW;
                    d.rs1 = rs1;
                    d.rs2 = rs2;
                    d.funct3 = funct3;
                    // 12-bit immediate: sign bit is at position 11
                    d.imm = sign_extend(
                        (bits(instr, 31, 25) << 5) | bits(instr, 11, 7), 11);
                }
                break;
                
            case opcode::MADD: {
                uint8_t fmt = bits(instr, 26, 25);
                if (fmt == 0b00) {
                    d.type = InstrType::FMADD_S;
                    d.rd = rd; d.rs1 = rs1; d.rs2 = rs2; d.rs3 = rs3;
                    d.rm = funct3; d.funct3 = funct3; d.funct7 = funct7;
                }
                break;
            }
                
            case opcode::MSUB: {
                uint8_t fmt = bits(instr, 26, 25);
                if (fmt == 0b00) {
                    d.type = InstrType::FMSUB_S;
                    d.rd = rd; d.rs1 = rs1; d.rs2 = rs2; d.rs3 = rs3;
                    d.rm = funct3; d.funct3 = funct3; d.funct7 = funct7;
                }
                break;
            }
                
            case opcode::NMSUB: {
                uint8_t fmt = bits(instr, 26, 25);
                if (fmt == 0b00) {
                    d.type = InstrType::FNMSUB_S;
                    d.rd = rd; d.rs1 = rs1; d.rs2 = rs2; d.rs3 = rs3;
                    d.rm = funct3; d.funct3 = funct3; d.funct7 = funct7;
                }
                break;
            }
                
            case opcode::NMADD: {
                uint8_t fmt = bits(instr, 26, 25);
                if (fmt == 0b00) {
                    d.type = InstrType::FNMADD_S;
                    d.rd = rd; d.rs1 = rs1; d.rs2 = rs2; d.rs3 = rs3;
                    d.rm = funct3; d.funct3 = funct3; d.funct7 = funct7;
                }
                break;
            }
                
            case opcode::OP_FP:
                d.rd = rd;
                d.rs1 = rs1;
                d.rs2 = rs2;
                d.rm = funct3;
                d.funct3 = funct3;
                d.funct7 = funct7;
                decode_op_fp(d);
                // Clear rs2 on unary OP-FP ops where bits[24:20] are a
                // sub-opcode selector rather than a source register.
                if (d.type == InstrType::FSQRT_S ||
                    d.type == InstrType::FCVT_W_S ||
                    d.type == InstrType::FCVT_WU_S ||
                    d.type == InstrType::FCVT_S_W ||
                    d.type == InstrType::FCVT_S_WU ||
                    d.type == InstrType::FMV_X_W ||
                    d.type == InstrType::FMV_W_X ||
                    d.type == InstrType::FCLASS_S) {
                    d.rs2 = 0;
                }
                break;
        }
        
        // The statically-reserved rounding modes 101 and 110 make any
        // rm-using instruction illegal (DYN = 111 is validated against
        // frm at execution time).
        if (uses_rm(d.type) && (d.rm == 0b101 || d.rm == 0b110)) {
            d.type = InstrType::ILLEGAL;
        }
        
        if (d.type == InstrType::ILLEGAL) {
            d.rd = 0; d.rs1 = 0; d.rs2 = 0; d.rs3 = 0;
            d.rm = 0; d.imm = 0; d.funct3 = 0; d.funct7 = 0;
        }
        
        return d;
    }
    
public:
    bool is_f_instruction(uint32_t instr) const {
        uint8_t op = bits(instr, 6, 0);
        switch (op) {
            case opcode::LOAD_FP:
            case opcode::STORE_FP:
            case opcode::MADD:
            case opcode::MSUB:
            case opcode::NMSUB:
            case opcode::NMADD:
            case opcode::OP_FP:
                return true;
            default:
                return false;
        }
    }
    
public:
    // Does this instruction type use the rm field as a rounding mode?
    static bool uses_rm(InstrType t) {
        switch (t) {
            case InstrType::FADD_S: case InstrType::FSUB_S:
            case InstrType::FMUL_S: case InstrType::FDIV_S:
            case InstrType::FSQRT_S:
            case InstrType::FMADD_S: case InstrType::FMSUB_S:
            case InstrType::FNMADD_S: case InstrType::FNMSUB_S:
            case InstrType::FCVT_W_S: case InstrType::FCVT_WU_S:
            case InstrType::FCVT_S_W: case InstrType::FCVT_S_WU:
                return true;
            default:
                return false;
        }
    }
    
private:
    void decode_op_fp(DecodedInstr& d) const {
        switch (d.funct7) {
            case funct7::FADD_S:
                d.type = InstrType::FADD_S;
                break;
            case funct7::FSUB_S:
                d.type = InstrType::FSUB_S;
                break;
            case funct7::FMUL_S:
                d.type = InstrType::FMUL_S;
                break;
            case funct7::FDIV_S:
                d.type = InstrType::FDIV_S;
                break;
            case funct7::FSQRT_S:
                if (d.rs2 == 0) d.type = InstrType::FSQRT_S;
                break;
            case funct7::FSGNJ_S:
                switch (d.funct3) {
                    case 0b000: d.type = InstrType::FSGNJ_S; break;
                    case 0b001: d.type = InstrType::FSGNJN_S; break;
                    case 0b010: d.type = InstrType::FSGNJX_S; break;
                }
                break;
            case funct7::FMINMAX_S:
                switch (d.funct3) {
                    case 0b000: d.type = InstrType::FMIN_S; break;
                    case 0b001: d.type = InstrType::FMAX_S; break;
                }
                break;
            case funct7::FCVT_W_S:
                switch (d.rs2) {
                    case 0: d.type = InstrType::FCVT_W_S; break;
                    case 1: d.type = InstrType::FCVT_WU_S; break;
                }
                break;
            case funct7::FMV_FCLASS:
                switch (d.funct3) {
                    case 0b000: 
                        if (d.rs2 == 0) d.type = InstrType::FMV_X_W;
                        break;
                    case 0b001:
                        if (d.rs2 == 0) d.type = InstrType::FCLASS_S;
                        break;
                }
                break;
            case funct7::FCMP_S:
                switch (d.funct3) {
                    case 0b010: d.type = InstrType::FEQ_S; break;
                    case 0b001: d.type = InstrType::FLT_S; break;
                    case 0b000: d.type = InstrType::FLE_S; break;
                }
                break;
            case funct7::FCVT_S_W:
                switch (d.rs2) {
                    case 0: d.type = InstrType::FCVT_S_W; break;
                    case 1: d.type = InstrType::FCVT_S_WU; break;
                }
                break;
            case funct7::FMV_W_X:
                if (d.funct3 == 0 && d.rs2 == 0) d.type = InstrType::FMV_W_X;
                break;
        }
    }
};

// ============================================================================
// Executor
// ============================================================================

class Executor {
public:
    // When false, misaligned FLW/FSW raise address-misaligned exceptions.
    bool allow_misaligned = false;
    
    ExecResult execute(const DecodedInstr& instr, RegFile& iregs, FRegFile& fregs,
                       Bus& bus, FCSR& fcsr) const {
        ExecResult result = {};
        result.valid = true;
        result.wrote_int_reg = false;
        result.wrote_float_reg = false;
        result.memory_read = false;
        result.memory_written = false;
        
        if (instr.type == InstrType::ILLEGAL) {
            result.valid = false;
            result.trap_cause = exception::ILLEGAL_INSTRUCTION;
            result.trap_value = instr.raw;
            result.error = "Illegal F instruction";
            return result;
        }
        
        // Resolve the rounding mode. An instruction with rm = DYN is illegal
        // if frm itself holds an invalid rounding mode (101, 110, 111).
        RoundingMode rm = fcsr.effective_rm(instr.rounding_mode());
        if (Decoder::uses_rm(instr.type) &&
            static_cast<uint8_t>(rm) > static_cast<uint8_t>(RoundingMode::RMM)) {
            result.valid = false;
            result.trap_cause = exception::ILLEGAL_INSTRUCTION;
            result.trap_value = instr.raw;
            result.error = "Invalid dynamic rounding mode";
            return result;
        }
        
        auto write_fp_result = [&](uint32_t bits) {
            fregs.write_bits(instr.rd, bits);
            result.float_result = softfloat::bits_to_float(bits);
            result.wrote_float_reg = true;
        };
        
        switch (instr.type) {
            case InstrType::FLW: {
                uint32_t addr = iregs.read(instr.rs1) + instr.imm;
                uint32_t val;
                if (do_load32(bus, addr, val, result)) {
                    write_fp_result(val);
                    result.memory_read = true;
                }
                break;
            }
            
            case InstrType::FSW: {
                uint32_t addr = iregs.read(instr.rs1) + instr.imm;
                uint32_t val = fregs.read_bits(instr.rs2);
                if (do_store32(bus, addr, val, result)) {
                    result.memory_written = true;
                }
                break;
            }
            
            case InstrType::FADD_S: {
                uint32_t r = softfloat::fadd_s(fregs.read_bits(instr.rs1),
                                               fregs.read_bits(instr.rs2),
                                               rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FSUB_S: {
                uint32_t r = softfloat::fsub_s(fregs.read_bits(instr.rs1),
                                               fregs.read_bits(instr.rs2),
                                               rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FMUL_S: {
                uint32_t r = softfloat::fmul_s(fregs.read_bits(instr.rs1),
                                               fregs.read_bits(instr.rs2),
                                               rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FDIV_S: {
                uint32_t r = softfloat::fdiv_s(fregs.read_bits(instr.rs1),
                                               fregs.read_bits(instr.rs2),
                                               rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FSQRT_S: {
                uint32_t r = softfloat::fsqrt_s(fregs.read_bits(instr.rs1),
                                                rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FMIN_S: {
                uint32_t r = softfloat::fmin_s(fregs.read_bits(instr.rs1),
                                               fregs.read_bits(instr.rs2),
                                               result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FMAX_S: {
                uint32_t r = softfloat::fmax_s(fregs.read_bits(instr.rs1),
                                               fregs.read_bits(instr.rs2),
                                               result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FMADD_S: {
                uint32_t r = softfloat::fma_s(fregs.read_bits(instr.rs1),
                                              fregs.read_bits(instr.rs2),
                                              fregs.read_bits(instr.rs3),
                                              rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FMSUB_S: {
                uint32_t r = softfloat::fma_s(fregs.read_bits(instr.rs1),
                                              fregs.read_bits(instr.rs2),
                                              fregs.read_bits(instr.rs3) ^ 0x80000000u,
                                              rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FNMADD_S: {
                uint32_t r = softfloat::fma_s(fregs.read_bits(instr.rs1) ^ 0x80000000u,
                                              fregs.read_bits(instr.rs2),
                                              fregs.read_bits(instr.rs3) ^ 0x80000000u,
                                              rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FNMSUB_S: {
                uint32_t r = softfloat::fma_s(fregs.read_bits(instr.rs1) ^ 0x80000000u,
                                              fregs.read_bits(instr.rs2),
                                              fregs.read_bits(instr.rs3),
                                              rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FCVT_W_S: {
                result.int_result = softfloat::fcvt_int_s(
                    fregs.read_bits(instr.rs1), true, rm, result.flags);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            case InstrType::FCVT_WU_S: {
                result.int_result = softfloat::fcvt_int_s(
                    fregs.read_bits(instr.rs1), false, rm, result.flags);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            case InstrType::FCVT_S_W: {
                int32_t a = static_cast<int32_t>(iregs.read(instr.rs1));
                uint32_t r = softfloat::fcvt_s_w(a, rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FCVT_S_WU: {
                uint32_t a = iregs.read(instr.rs1);
                uint32_t r = softfloat::fcvt_s_wu(a, rm, result.flags);
                write_fp_result(r);
                break;
            }
            
            case InstrType::FMV_X_W: {
                result.int_result = fregs.read_bits(instr.rs1);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            case InstrType::FMV_W_X: {
                write_fp_result(iregs.read(instr.rs1));
                break;
            }
            
            case InstrType::FEQ_S: {
                result.int_result = softfloat::feq_s(
                    fregs.read_bits(instr.rs1), fregs.read_bits(instr.rs2), result.flags);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            case InstrType::FLT_S: {
                result.int_result = softfloat::flt_s(
                    fregs.read_bits(instr.rs1), fregs.read_bits(instr.rs2), result.flags);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            case InstrType::FLE_S: {
                result.int_result = softfloat::fle_s(
                    fregs.read_bits(instr.rs1), fregs.read_bits(instr.rs2), result.flags);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            case InstrType::FSGNJ_S: {
                uint32_t a = fregs.read_bits(instr.rs1);
                uint32_t b = fregs.read_bits(instr.rs2);
                write_fp_result((a & 0x7FFFFFFFu) | (b & 0x80000000u));
                break;
            }
            
            case InstrType::FSGNJN_S: {
                uint32_t a = fregs.read_bits(instr.rs1);
                uint32_t b = fregs.read_bits(instr.rs2);
                write_fp_result((a & 0x7FFFFFFFu) | (~b & 0x80000000u));
                break;
            }
            
            case InstrType::FSGNJX_S: {
                uint32_t a = fregs.read_bits(instr.rs1);
                uint32_t b = fregs.read_bits(instr.rs2);
                write_fp_result((a & 0x7FFFFFFFu) | ((a ^ b) & 0x80000000u));
                break;
            }
            
            case InstrType::FCLASS_S: {
                float a = fregs.read(instr.rs1);
                result.int_result = classify_float(a);
                iregs.write(instr.rd, result.int_result);
                result.wrote_int_reg = true;
                break;
            }
            
            default:
                result.valid = false;
                result.trap_cause = exception::ILLEGAL_INSTRUCTION;
                result.trap_value = instr.raw;
                result.error = "Unknown F instruction";
                break;
        }
        
        // Merge flags into FCSR
        fcsr.fflags.merge(result.flags);
        
        return result;
    }
    
private:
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

inline std::string rm_suffix(uint8_t rm) {
    switch (rm) {
        case 0b000: return ", rne";
        case 0b001: return ", rtz";
        case 0b010: return ", rdn";
        case 0b011: return ", rup";
        case 0b100: return ", rmm";
        case 0b111: return "";  // dynamic (default)
        default: return ", ???";
    }
}

inline std::string DecodedInstr::mnemonic() const {
    auto rd_s = "f" + std::to_string(rd);
    auto rs1_s = "f" + std::to_string(rs1);
    auto rs2_s = "f" + std::to_string(rs2);
    auto rs3_s = "f" + std::to_string(rs3);
    std::string xrd_s = reg_abi_name(rd);
    std::string xrs1_s = reg_abi_name(rs1);
    
    switch (type) {
        case InstrType::FLW:
            return "flw " + rd_s + ", " + std::to_string(imm) + "(" + xrs1_s + ")";
        case InstrType::FSW:
            return "fsw " + rs2_s + ", " + std::to_string(imm) + "(" + xrs1_s + ")";
        case InstrType::FADD_S:
            return "fadd.s " + rd_s + ", " + rs1_s + ", " + rs2_s + rm_suffix(rm);
        case InstrType::FSUB_S:
            return "fsub.s " + rd_s + ", " + rs1_s + ", " + rs2_s + rm_suffix(rm);
        case InstrType::FMUL_S:
            return "fmul.s " + rd_s + ", " + rs1_s + ", " + rs2_s + rm_suffix(rm);
        case InstrType::FDIV_S:
            return "fdiv.s " + rd_s + ", " + rs1_s + ", " + rs2_s + rm_suffix(rm);
        case InstrType::FSQRT_S:
            return "fsqrt.s " + rd_s + ", " + rs1_s + rm_suffix(rm);
        case InstrType::FMIN_S:
            return "fmin.s " + rd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FMAX_S:
            return "fmax.s " + rd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FMADD_S:
            return "fmadd.s " + rd_s + ", " + rs1_s + ", " + rs2_s + ", " + rs3_s + rm_suffix(rm);
        case InstrType::FMSUB_S:
            return "fmsub.s " + rd_s + ", " + rs1_s + ", " + rs2_s + ", " + rs3_s + rm_suffix(rm);
        case InstrType::FNMADD_S:
            return "fnmadd.s " + rd_s + ", " + rs1_s + ", " + rs2_s + ", " + rs3_s + rm_suffix(rm);
        case InstrType::FNMSUB_S:
            return "fnmsub.s " + rd_s + ", " + rs1_s + ", " + rs2_s + ", " + rs3_s + rm_suffix(rm);
        case InstrType::FCVT_W_S:
            return "fcvt.w.s " + xrd_s + ", " + rs1_s + rm_suffix(rm);
        case InstrType::FCVT_WU_S:
            return "fcvt.wu.s " + xrd_s + ", " + rs1_s + rm_suffix(rm);
        case InstrType::FCVT_S_W:
            return "fcvt.s.w " + rd_s + ", " + xrs1_s + rm_suffix(rm);
        case InstrType::FCVT_S_WU:
            return "fcvt.s.wu " + rd_s + ", " + xrs1_s + rm_suffix(rm);
        case InstrType::FMV_X_W:
            return "fmv.x.w " + xrd_s + ", " + rs1_s;
        case InstrType::FMV_W_X:
            return "fmv.w.x " + rd_s + ", " + xrs1_s;
        case InstrType::FEQ_S:
            return "feq.s " + xrd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FLT_S:
            return "flt.s " + xrd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FLE_S:
            return "fle.s " + xrd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FSGNJ_S:
            if (rs1 == rs2) return "fmv.s " + rd_s + ", " + rs1_s;  // Pseudo
            return "fsgnj.s " + rd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FSGNJN_S:
            if (rs1 == rs2) return "fneg.s " + rd_s + ", " + rs1_s;  // Pseudo
            return "fsgnjn.s " + rd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FSGNJX_S:
            if (rs1 == rs2) return "fabs.s " + rd_s + ", " + rs1_s;  // Pseudo
            return "fsgnjx.s " + rd_s + ", " + rs1_s + ", " + rs2_s;
        case InstrType::FCLASS_S:
            return "fclass.s " + xrd_s + ", " + rs1_s;
        case InstrType::ILLEGAL:
            return "ILLEGAL";
    }
    return "UNKNOWN";
}

// ============================================================================
// Instruction Encoding Helpers
// ============================================================================

namespace encode {
    // I-type for FLW: imm[11:0] | rs1 | 010 | rd | 0000111
    inline uint32_t flw(uint8_t rd, uint8_t rs1, int32_t imm) {
        return ((static_cast<uint32_t>(imm) & 0xFFFu) << 20) |
               ((static_cast<uint32_t>(rs1) & 0x1Fu) << 15) |
               (static_cast<uint32_t>(funct3::W) << 12) |
               ((static_cast<uint32_t>(rd) & 0x1Fu) << 7) |
               opcode::LOAD_FP;
    }
    
    // S-type for FSW: imm[11:5] | rs2 | rs1 | 010 | imm[4:0] | 0100111
    inline uint32_t fsw(uint8_t rs2, uint8_t rs1, int32_t imm) {
        uint32_t uimm = static_cast<uint32_t>(imm);
        return ((uimm & 0xFE0u) << 20) |
               ((static_cast<uint32_t>(rs2) & 0x1Fu) << 20) |
               ((static_cast<uint32_t>(rs1) & 0x1Fu) << 15) |
               (static_cast<uint32_t>(funct3::W) << 12) |
               ((uimm & 0x1Fu) << 7) |
               opcode::STORE_FP;
    }
    
    // R-type for most F ops
    inline uint32_t r_type_f(uint8_t funct7, uint8_t rs2, uint8_t rs1, 
                             uint8_t rm, uint8_t rd, uint8_t op) {
        return ((static_cast<uint32_t>(funct7) & 0x7Fu) << 25) |
               ((static_cast<uint32_t>(rs2) & 0x1Fu) << 20) |
               ((static_cast<uint32_t>(rs1) & 0x1Fu) << 15) |
               ((static_cast<uint32_t>(rm) & 0x7u) << 12) |
               ((static_cast<uint32_t>(rd) & 0x1Fu) << 7) |
               op;
    }
    
    // R4-type for fused multiply-add
    inline uint32_t r4_type(uint8_t rs3, uint8_t rs2, uint8_t rs1,
                            uint8_t rm, uint8_t rd, uint8_t op) {
        return ((static_cast<uint32_t>(rs3) & 0x1Fu) << 27) |
               (0b00u << 25) |  // fmt = S
               ((static_cast<uint32_t>(rs2) & 0x1Fu) << 20) |
               ((static_cast<uint32_t>(rs1) & 0x1Fu) << 15) |
               ((static_cast<uint32_t>(rm) & 0x7u) << 12) |
               ((static_cast<uint32_t>(rd) & 0x1Fu) << 7) |
               op;
    }
    
    inline uint32_t fadd_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rm = 0b111) {
        return r_type_f(funct7::FADD_S, rs2, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fsub_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rm = 0b111) {
        return r_type_f(funct7::FSUB_S, rs2, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fmul_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rm = 0b111) {
        return r_type_f(funct7::FMUL_S, rs2, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fdiv_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rm = 0b111) {
        return r_type_f(funct7::FDIV_S, rs2, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fsqrt_s(uint8_t rd, uint8_t rs1, uint8_t rm = 0b111) {
        return r_type_f(funct7::FSQRT_S, 0, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fmin_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FMINMAX_S, rs2, rs1, 0b000, rd, opcode::OP_FP);
    }
    
    inline uint32_t fmax_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FMINMAX_S, rs2, rs1, 0b001, rd, opcode::OP_FP);
    }
    
    inline uint32_t fmadd_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rs3, uint8_t rm = 0b111) {
        return r4_type(rs3, rs2, rs1, rm, rd, opcode::MADD);
    }
    
    inline uint32_t fmsub_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rs3, uint8_t rm = 0b111) {
        return r4_type(rs3, rs2, rs1, rm, rd, opcode::MSUB);
    }
    
    inline uint32_t fnmadd_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rs3, uint8_t rm = 0b111) {
        return r4_type(rs3, rs2, rs1, rm, rd, opcode::NMADD);
    }
    
    inline uint32_t fnmsub_s(uint8_t rd, uint8_t rs1, uint8_t rs2, uint8_t rs3, uint8_t rm = 0b111) {
        return r4_type(rs3, rs2, rs1, rm, rd, opcode::NMSUB);
    }
    
    inline uint32_t fcvt_w_s(uint8_t rd, uint8_t rs1, uint8_t rm = 0b111) {
        return r_type_f(funct7::FCVT_W_S, 0, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fcvt_wu_s(uint8_t rd, uint8_t rs1, uint8_t rm = 0b111) {
        return r_type_f(funct7::FCVT_W_S, 1, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fcvt_s_w(uint8_t rd, uint8_t rs1, uint8_t rm = 0b111) {
        return r_type_f(funct7::FCVT_S_W, 0, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fcvt_s_wu(uint8_t rd, uint8_t rs1, uint8_t rm = 0b111) {
        return r_type_f(funct7::FCVT_S_W, 1, rs1, rm, rd, opcode::OP_FP);
    }
    
    inline uint32_t fmv_x_w(uint8_t rd, uint8_t rs1) {
        return r_type_f(funct7::FMV_FCLASS, 0, rs1, 0b000, rd, opcode::OP_FP);
    }
    
    inline uint32_t fmv_w_x(uint8_t rd, uint8_t rs1) {
        return r_type_f(funct7::FMV_W_X, 0, rs1, 0b000, rd, opcode::OP_FP);
    }
    
    inline uint32_t feq_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FCMP_S, rs2, rs1, 0b010, rd, opcode::OP_FP);
    }
    
    inline uint32_t flt_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FCMP_S, rs2, rs1, 0b001, rd, opcode::OP_FP);
    }
    
    inline uint32_t fle_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FCMP_S, rs2, rs1, 0b000, rd, opcode::OP_FP);
    }
    
    inline uint32_t fsgnj_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FSGNJ_S, rs2, rs1, 0b000, rd, opcode::OP_FP);
    }
    
    inline uint32_t fsgnjn_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FSGNJ_S, rs2, rs1, 0b001, rd, opcode::OP_FP);
    }
    
    inline uint32_t fsgnjx_s(uint8_t rd, uint8_t rs1, uint8_t rs2) {
        return r_type_f(funct7::FSGNJ_S, rs2, rs1, 0b010, rd, opcode::OP_FP);
    }
    
    inline uint32_t fclass_s(uint8_t rd, uint8_t rs1) {
        return r_type_f(funct7::FMV_FCLASS, 0, rs1, 0b001, rd, opcode::OP_FP);
    }
    
    // Pseudo-instructions
    inline uint32_t fmv_s(uint8_t rd, uint8_t rs) { return fsgnj_s(rd, rs, rs); }
    inline uint32_t fneg_s(uint8_t rd, uint8_t rs) { return fsgnjn_s(rd, rs, rs); }
    inline uint32_t fabs_s(uint8_t rd, uint8_t rs) { return fsgnjx_s(rd, rs, rs); }
}

} // namespace rv32f
} // namespace riscv

#endif // RISCV_RV32F_HPP
