//
//  MantExp.swift
//  Mandelbrot
//
//  Host-side "FloatExp" extended-range numbers.
//
//  This is the Swift translation of the C++ `mantexp` / `mantexpComplex`
//  classes (mantexp.cpp / MantexpComplex.cpp) from the MandelbrotPerturbation
//  reference project. A value is stored as `mantissa * 2^exp`, which gives a
//  *huge* exponent range (far beyond Double's ~1e308) while keeping a normal
//  mantissa. It is used here ONLY on the CPU, to build the series-approximation
//  coefficients, where intermediate products such as  A_n * delta^5  routinely
//  underflow/overflow ordinary Double (e.g. delta^5 ~ 1e-1500 at deep zoom).
//
//  NOTE ON A DELIBERATE DIVERGENCE FROM THE C++ SOURCE:
//  The C++ `Reduce()` / addition routines align two operands to the *smaller*
//  binary exponent (scaling the larger operand UP). That is safe in double but
//  overflows the 32-bit float mantissa used by the Metal GPU port. To keep the
//  CPU and GPU code paths identical in behaviour, both align to the *larger*
//  exponent here (scaling the smaller operand DOWN). The smaller operand can
//  only lose precision or underflow to zero — it can never overflow.
//

import Foundation

// MARK: - Pure-Swift frexp / ldexp helpers (no C-interop ambiguity)

/// Splits `v` into a mantissa in [0.5, 1) and a base-2 exponent: v == m * 2^e.
@inline(__always)
func frexpD(_ v: Double) -> (mantissa: Double, exp: Int) {
    guard v != 0, v.isFinite else { return (v, 0) } // 0, inf, nan pass through
    // Swift's `significand` is in [1, 2); halving it yields frexp's [0.5, 1).
    return (v.significand / 2.0, v.exponent + 1)
}

/// Computes `m * 2^e` (saturates to ±inf on overflow, 0 on underflow).
@inline(__always)
func ldexpD(_ m: Double, _ e: Int) -> Double {
    guard m != 0, m.isFinite else { return m }
    return Double(sign: m.sign, exponent: m.exponent + e, significand: m.significand)
}

// MARK: - MantExp (real scalar, mantissa * 2^exp)

/// Real extended-range scalar. Mirrors C++ `mantexp`.
struct MantExp {
    var mantissa: Double = 0
    var exp: Int = 0

    init() {}
    init(_ mantissa: Double, _ exp: Int) { self.mantissa = mantissa; self.exp = exp }
    init(_ number: Double) { let f = frexpD(number); mantissa = f.mantissa; exp = f.exp }

    /// Renormalise so the mantissa sits in [0.5, 1).
    mutating func reduce() {
        let f = frexpD(mantissa)
        exp += f.exp
        mantissa = f.mantissa
    }

    var doubleValue: Double { ldexpD(mantissa, exp) }

    /// Scale by a plain Double.
    static func * (lhs: MantExp, rhs: Double) -> MantExp {
        let f = frexpD(rhs)
        var out = MantExp(lhs.mantissa * f.mantissa, lhs.exp + f.exp)
        out.reduce()
        return out
    }

    /// Ordered comparison (both operands renormalised first). Mirrors C++ operator<.
    static func < (lhs: MantExp, rhs: MantExp) -> Bool {
        var a = lhs; var b = rhs
        a.reduce(); b.reduce()
        if a.exp != b.exp { return a.exp < b.exp }
        return a.mantissa < b.mantissa
    }
}

// MARK: - MantExpComplex (complex, shared exponent)

/// Complex extended-range value: (mantissaReal + mantissaImag·i) * 2^exp.
/// Mirrors C++ `mantexpComplex`, with the float-safe "align-to-larger" policy.
struct MantExpComplex {
    var exp: Int = 0
    var mantissaReal: Double = 0
    var mantissaImag: Double = 0

    init() {}
    init(exp: Int, real: Double, imag: Double) {
        self.exp = exp; self.mantissaReal = real; self.mantissaImag = imag
    }
    /// Build from two plain Doubles (real, imag), normalising the result.
    init(_ real: Double, _ imag: Double) {
        let fr = frexpD(real)
        let fi = frexpD(imag)
        // Share the LARGER exponent; scale the smaller component down.
        if fr.exp >= fi.exp {
            exp = fr.exp
            mantissaReal = fr.mantissa
            mantissaImag = ldexpD(fi.mantissa, fi.exp - fr.exp)
        } else {
            exp = fi.exp
            mantissaReal = ldexpD(fr.mantissa, fr.exp - fi.exp)
            mantissaImag = fi.mantissa
        }
    }

    /// Renormalise to the larger component's exponent (float-overflow-safe).
    mutating func reduce() {
        let fr = frexpD(mantissaReal)
        let fi = frexpD(mantissaImag)
        let realExp = fr.exp + exp
        let imagExp = fi.exp + exp
        if realExp == imagExp {
            exp = realExp; mantissaReal = fr.mantissa; mantissaImag = fi.mantissa
        } else if realExp > imagExp {                 // real dominates
            exp = realExp
            mantissaReal = fr.mantissa
            mantissaImag = ldexpD(fi.mantissa, imagExp - realExp)   // scale imag DOWN
        } else {                                       // imag dominates
            exp = imagExp
            mantissaReal = ldexpD(fr.mantissa, realExp - imagExp)   // scale real DOWN
            mantissaImag = fi.mantissa
        }
    }

    // (a + bi)(c + di) = (ac - bd) + (ad + bc)i ; exponents add.
    static func * (lhs: MantExpComplex, rhs: MantExpComplex) -> MantExpComplex {
        var out = MantExpComplex(
            exp: lhs.exp + rhs.exp,
            real: lhs.mantissaReal * rhs.mantissaReal - lhs.mantissaImag * rhs.mantissaImag,
            imag: lhs.mantissaReal * rhs.mantissaImag + lhs.mantissaImag * rhs.mantissaReal)
        out.reduce()
        return out
    }

    /// Multiply by a plain Double scalar.
    static func * (lhs: MantExpComplex, rhs: Double) -> MantExpComplex {
        let f = frexpD(rhs)
        var out = MantExpComplex(exp: lhs.exp + f.exp,
                                 real: lhs.mantissaReal * f.mantissa,
                                 imag: lhs.mantissaImag * f.mantissa)
        out.reduce()
        return out
    }

    /// Multiply by an ordinary complex number given as (real, imag) Doubles.
    /// Used to fold a reference-orbit point X_n into the coefficient recurrence.
    func multiplied(byReal r: Double, imag i: Double) -> MantExpComplex {
        let other = MantExpComplex(r, i)
        return self * other
    }

    // Addition, aligning to the LARGER exponent (scale the smaller operand DOWN).
    static func + (lhs: MantExpComplex, rhs: MantExpComplex) -> MantExpComplex {
        if lhs.mantissaReal == 0 && lhs.mantissaImag == 0 { var r = rhs; r.reduce(); return r }
        if rhs.mantissaReal == 0 && rhs.mantissaImag == 0 { var l = lhs; l.reduce(); return l }
        var out = MantExpComplex()
        if lhs.exp > rhs.exp {
            let d = lhs.exp - rhs.exp
            out.exp = lhs.exp
            out.mantissaReal = lhs.mantissaReal + ldexpD(rhs.mantissaReal, -d)
            out.mantissaImag = lhs.mantissaImag + ldexpD(rhs.mantissaImag, -d)
        } else if lhs.exp < rhs.exp {
            let d = rhs.exp - lhs.exp
            out.exp = rhs.exp
            out.mantissaReal = ldexpD(lhs.mantissaReal, -d) + rhs.mantissaReal
            out.mantissaImag = ldexpD(lhs.mantissaImag, -d) + rhs.mantissaImag
        } else {
            out.exp = lhs.exp
            out.mantissaReal = lhs.mantissaReal + rhs.mantissaReal
            out.mantissaImag = lhs.mantissaImag + rhs.mantissaImag
        }
        out.reduce()
        return out
    }

    /// Add a plain real constant (used for the "+1" in the A-coefficient recurrence).
    func addingReal(_ r: Double) -> MantExpComplex {
        return self + MantExpComplex(r, 0)
    }

    /// (a + bi)^2 = (a^2 - b^2) + (2ab)i ; exponent doubles. Mirrors C++ square().
    func squared() -> MantExpComplex {
        var out = MantExpComplex(
            exp: exp * 2,
            real: mantissaReal * mantissaReal - mantissaImag * mantissaImag,
            imag: 2 * mantissaReal * mantissaImag)
        out.reduce()
        return out
    }

    /// Squared magnitude |z|^2 returned as a MantExp scalar (range-safe). Mirrors normMant().
    var normMantExp: MantExp {
        var out = MantExp(mantissaReal * mantissaReal + mantissaImag * mantissaImag, exp * 2)
        out.reduce()
        return out
    }

    var description: String { "\(mantissaReal) + \(mantissaImag)i * 2^\(exp)" }
}
