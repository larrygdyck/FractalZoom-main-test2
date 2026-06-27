//
//  PerturbationModel.swift
//  Mandelbrot
//
//  Host-side (CPU) preparation for the GPU perturbation kernel.
//
//  This is the Swift translation of the CPU portions of the C++
//  FrameCalculator class:
//      • ReferenceZoomPoint()  -> computeReferenceOrbit(...)
//      • calculateSeries()     -> computeSeries(...)
//
//  The expensive, full-precision work (one reference orbit + the series-
//  approximation coefficients) is done ONCE per image on the CPU using the
//  project's existing arbitrary-precision type (BigDecimalFloat). The cheap,
//  massively-parallel per-pixel work is then handed to the GPU(s).
//

import Foundation
import simd

// MARK: - Structures shared bit-for-bit with Perturbation.metal
//
// IMPORTANT: field order and types must match the Metal structs exactly.
// Metal `uint`==`UInt32`, `int`==`Int32`, `float`==`Float`, `float2`==`SIMD2<Float>`.

/// A FloatExp complex value as seen by the GPU: (mr + mi·i) * 2^e.
struct MEComplex {
    var e:  Int32 = 0
    var mr: Float = 0
    var mi: Float = 0
}

/// Constant parameters for the perturbation kernel (all 4-byte fields, no padding).
struct PerturbParams {
    var width:       UInt32 = 0
    var height:      UInt32 = 0
    var maxIter:     UInt32 = 0
    var maxRefIter:  UInt32 = 0
    var refLength:   UInt32 = 0
    var skippedIter: UInt32 = 0
    var numCoeffs:   UInt32 = 0
    var rowOffset:   UInt32 = 0
    var rowCount:    UInt32 = 0
    var useSeries:   UInt32 = 0
    var bailoutSq:   Float  = 1e8
    var psMantissa:  Float  = 0     // pixel spacing = psMantissa * 2^psExp ...
    var psExp:       Int32  = 0     // ... carried as FloatExp for deep-zoom range
    var halfW:       Float  = 0
    var halfH:       Float  = 0
}

/// Everything the multi-GPU renderer needs to draw one perturbation frame.
struct PerturbationData {
    var referenceOrbit: [SIMD2<Float>]   // X[0]=0, X[1]=c, ...  (reference orbit)
    var maxRefIter: Int                  // last valid reference index
    var skip: Int                        // iterations the series lets us skip
    var numCoeffs: Int                   // series-approximation terms actually used
    var coeffRow: [MEComplex]            // SA coefficients evaluated at iteration `skip`
    var psMantissa: Float                // pixel spacing, FloatExp form
    var psExp: Int32
    var halfW: Float
    var halfH: Float
    var width: Int
    var height: Int
    var maxIter: Int
    var useSeries: Bool
    var bailoutSq: Float
}

enum PerturbationPrep {

    /// Squared-magnitude beyond which the *reference* orbit is treated as escaped.
    private static let referenceEscapeSq = BigDecimalFloat(1e10)

    /// Build the per-frame data on the CPU. Returns nil if a reference orbit
    /// could not be formed (e.g. the chosen center escapes immediately).
    static func prepare(centerRealText: String,
                        centerImagText: String,
                        zoom: Double,
                        maxIter: Int,
                        size: Int,
                        numCoeffs: Int,
                        useSeries: Bool,
                        progress: ProgressReporter?) -> PerturbationData? {

        let width = size, height = size

        // High-precision center and pixel spacing -------------------------------
        let centerReal = BigDecimalFloat(centerRealText.isEmpty ? "0" : centerRealText)
        let centerImag = BigDecimalFloat(centerImagText.isEmpty ? "0" : centerImagText)

        // span = 3.5 / zoom ;  pixelSpacing = span / width   (kept in high precision)
        let span = BigDecimalFloat(3.5) / BigDecimalFloat(zoom)
        let pixelSpacingBig = span / BigDecimalFloat(Double(width))
        let (psMant, psExp) = frexpBig(pixelSpacingBig)   // FloatExp form for the GPU

        // 1) Reference orbit (the one slow, precise calculation) ----------------
        let ref = computeReferenceOrbit(centerReal: centerReal,
                                        centerImag: centerImag,
                                        maxIter: maxIter,
                                        progress: progress)
        guard ref.maxRefIter >= 1 else { return nil }

        // 2) Series approximation (optional) ------------------------------------
        var skip = 0
        var usedCoeffs = 0
        var coeffRow: [MEComplex] = []
        if useSeries {
            let series = computeSeries(referenceDouble: ref.referenceDouble,
                                       maxRefIter: ref.maxRefIter,
                                       numCoeffs: numCoeffs,
                                       psMantissa: psMant, psExp: psExp,
                                       width: width, height: height)
            if series.skip > 0 {            // only enable SA when it actually skips iterations
                skip = series.skip
                usedCoeffs = series.terms
                coeffRow = series.coeffRow
            }
        }

        return PerturbationData(
            referenceOrbit: ref.referenceFloat,
            maxRefIter: ref.maxRefIter,
            skip: skip,
            numCoeffs: usedCoeffs,
            coeffRow: coeffRow,
            psMantissa: Float(psMant),
            psExp: Int32(clamping: psExp),
            halfW: Float(width) / 2.0,
            halfH: Float(height) / 2.0,
            width: width, height: height, maxIter: maxIter,
            useSeries: useSeries && skip > 0,
            bailoutSq: 1e8)
    }

    // MARK: - Reference orbit  (mirrors C++ ReferenceZoomPoint)

    private static func computeReferenceOrbit(centerReal: BigDecimalFloat,
                                              centerImag: BigDecimalFloat,
                                              maxIter: Int,
                                              progress: ProgressReporter?)
        -> (referenceFloat: [SIMD2<Float>], referenceDouble: [SIMD2<Double>], maxRefIter: Int) {

        var referenceFloat:  [SIMD2<Float>]  = []
        var referenceDouble: [SIMD2<Double>] = []
        referenceFloat.reserveCapacity(maxIter + 1)
        referenceDouble.reserveCapacity(maxIter + 1)

        // NOTE: this z = z*z + c loop reuses the project's existing BigDecimalFloat
        // type, so the reference orbit's precision follows the same BigDecimal
        // working-precision context as the app's existing "BigDecimal" CPU engine.
        // For zooms deeper than that context's precision, raise BigDecimal's
        // precision (the same single knob) so the reference stays accurate.
        // Standard convention: the reference orbit MUST start with zero.
        var zr = BigDecimalFloat(0.0)
        var zi = BigDecimalFloat(0.0)
        let two = BigDecimalFloat(2.0)
        var maxRefIter = 0

        let reportEvery = max(1, maxIter / 100)
        for k in 0...maxIter {
            // Store the current reference point (reduced to float for the GPU,
            // and to double for the series-approximation recurrence).
            let rd = zr.doubleValue, idv = zi.doubleValue
            referenceFloat.append(SIMD2<Float>(Float(rd), Float(idv)))
            referenceDouble.append(SIMD2<Double>(rd, idv))
            maxRefIter = k

            // Stop if the reference escaped, or we hit the iteration cap.
            let mag2 = zr * zr + zi * zi
            if mag2 > referenceEscapeSq || k == maxIter { break }

            // z = z^2 + c   (full precision)
            let nzr = (zr * zr) - (zi * zi) + centerReal
            let nzi = (two * zr * zi) + centerImag
            zr = nzr; zi = nzi

            if k % reportEvery == 0 { progress?.set(0.5 * Double(k) / Double(maxIter)) }
        }
        return (referenceFloat, referenceDouble, maxRefIter)
    }

    // MARK: - Series approximation  (mirrors C++ calculateSeries)

    private static func computeSeries(referenceDouble: [SIMD2<Double>],
                                      maxRefIter: Int,
                                      numCoeffs: Int,
                                      psMantissa: Double, psExp: Int,
                                      width: Int, height: Int)
        -> (skip: Int, terms: Int, coeffRow: [MEComplex]) {

        // The stopping test needs at least 2 terms; the recurrences below go to 5.
        let terms = max(2, min(5, numCoeffs))
        let length = maxRefIter + 1
        if length < 5 { return (0, terms, []) }

        // Test delta = the image corner (largest offset). pixelSpacing*(W/2, H/2).
        let dtest = MantExpComplex(exp: psExp,
                                   real: psMantissa * Double(width) / 2.0,
                                   imag: psMantissa * Double(height) / 2.0).reduced()
        // Precompute dtest^1 ... dtest^terms.
        var dPow = [MantExpComplex](repeating: MantExpComplex(), count: terms + 1)
        dPow[1] = dtest
        for k in 2...terms { dPow[k] = dPow[k - 1] * dtest }

        // coefficient[t][i], t = 0..terms-1  ->  A, B, C, D, E
        var coeff = [[MantExpComplex]](repeating:
            [MantExpComplex](repeating: MantExpComplex(), count: length), count: terms)
        coeff[0][0] = MantExpComplex(1.0, 0.0)        // A_0 = 1 ; B_0 = C_0 = ... = 0

        let tol = pow(2.0, -64.0)                     // K. I. Martin stopping tolerance

        var skip = maxRefIter - 1                     // default: series valid throughout
        for i in 1..<length {
            let xr = referenceDouble[i - 1].x
            let xi = referenceDouble[i - 1].y
            let a = coeff[0][i - 1]
            // A_i = 2·X·A_{i-1} + 1
            coeff[0][i] = (a.multiplied(byReal: xr, imag: xi) * 2.0).addingReal(1.0)
            if terms >= 2 {
                let b = coeff[1][i - 1]
                // B_i = 2·X·B_{i-1} + A_{i-1}^2
                coeff[1][i] = (b.multiplied(byReal: xr, imag: xi) * 2.0) + a.squared()
            }
            if terms >= 3 {
                let c = coeff[2][i - 1]
                // C_i = 2·X·C_{i-1} + 2·A_{i-1}·B_{i-1}
                coeff[2][i] = (c.multiplied(byReal: xr, imag: xi) * 2.0)
                            + (a * coeff[1][i - 1]) * 2.0
            }
            if terms >= 4 {
                let d = coeff[3][i - 1]
                // D_i = 2·X·D_{i-1} + 2·A_{i-1}·C_{i-1} + B_{i-1}^2
                coeff[3][i] = (d.multiplied(byReal: xr, imag: xi) * 2.0)
                            + (a * coeff[2][i - 1]) * 2.0
                            + coeff[1][i - 1].squared()
            }
            if terms >= 5 {
                let e = coeff[4][i - 1]
                // E_i = 2·X·E_{i-1} + 2·A_{i-1}·D_{i-1} + 2·B_{i-1}·C_{i-1}
                coeff[4][i] = (e.multiplied(byReal: xr, imag: xi) * 2.0)
                            + (a * coeff[3][i - 1]) * 2.0
                            + (coeff[1][i - 1] * coeff[2][i - 1]) * 2.0
            }

            // Stopping criterion: stop once the LAST series term is no longer
            // negligible next to the second-to-last (the series is diverging).
            // Compare squared magnitudes:  |secondLast|^2 · tol  <  |last|^2
            let secondLast = coeff[terms - 2][i] * dPow[terms - 1]
            let last       = coeff[terms - 1][i] * dPow[terms]
            if (secondLast.normMantExp * tol) < last.normMantExp {
                skip = max(0, i - 3)                  // back off 3, as the C++ does
                break
            }
        }
        skip = min(skip, maxRefIter - 1)
        if skip <= 0 { return (0, terms, []) }

        // Hand the GPU the coefficient row evaluated at the skip iteration.
        var row = [MEComplex]()
        for t in 0..<terms { row.append(coeff[t][skip].toMEComplex()) }
        return (skip, terms, row)
    }
}

// MARK: - Small helpers

extension MantExpComplex {
    func reduced() -> MantExpComplex { var c = self; c.reduce(); return c }

    /// Convert the (Double-mantissa) host value to the (Float-mantissa) GPU value.
    func toMEComplex() -> MEComplex {
        var c = self; c.reduce()
        return MEComplex(e: Int32(clamping: c.exp),
                         mr: Float(c.mantissaReal),
                         mi: Float(c.mantissaImag))
    }
}

/// frexp for BigDecimal: returns (mantissa in [0.5,1) as Double, base-2 exponent)
/// so that  value ≈ mantissa * 2^exp. Works for values far outside Double range.
func frexpBig(_ value: BigDecimalFloat) -> (Double, Int) {
    let zero = BigDecimalFloat(0.0)
    // Fast path: if it already fits in a (sub)normal Double, use the cheap route.
    let dv = value.doubleValue
    if dv != 0, dv.isFinite { let f = frexpD(dv); return (f.mantissa, f.exp) }

    // Slow path for values below Double's range: scale by powers of two.
    var negative = false
    var x = value
    if x < zero { negative = true; x = -x }
    let two  = BigDecimalFloat(2.0)
    let half = BigDecimalFloat(0.5)
    let one  = BigDecimalFloat(1.0)
    var e = 0
    var guardCount = 0
    while x >= one  && guardCount < 1_000_000 { x = x * half; e += 1; guardCount += 1 }
    while x < half  && guardCount < 1_000_000 { x = x * two;  e -= 1; guardCount += 1 }
    var m = x.doubleValue
    if negative { m = -m }
    return (m, e)
}
