//
//  CPURenderModel.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//
import ComplexModule
import SwiftUI
import Metal
import Combine

// Render engine selector

enum RenderEngine: String, CaseIterable, Hashable, Identifiable {
    case gpu = "GPU (Multi-Metal)"
    case cpu = "CPU"
    case perturbation = "Perturbation (Deep Zoom)"   // ADDED: GPU perturbation + series approximation
    var id: String { rawValue }
}

// Precision mode selector

enum PrecisionMode: String, CaseIterable, Hashable, Identifiable {
    case standard = "Standard (Double)"
    case extended = "Extended (Decimal)"
    case bigDecimal = "BigDecimal"
    var id: String { rawValue }
}

final class ProgressReporter: ObservableObject {
    @Published var value: Double = 0

    func set(_ v: Double) {
        let clamped = min(1.0, max(0.0, v))
        if Thread.isMainThread {
            self.value = clamped
        } else {
            DispatchQueue.main.async { self.value = clamped }
        }
    }

    func reset() { set(0) }
}

final class AtomicCounter {
    private var _value: Int = 0
    private let lock = NSLock()
    func increment() -> Int {
        lock.lock(); defer { lock.unlock() }
        _value += 1
        return _value
    }
}

enum CPUMandelbrot {

    static func render(center: Complex<Double>,
                       zoom: Double, maxIter: Int, size: Int,
                       progress: ProgressReporter?,
                       precision: PrecisionMode) -> NSImage? {
        switch precision {
        case .standard:
            return renderStandard(center: center, zoom: zoom, maxIter: maxIter,
                                 size: size, progress: progress)
        case .extended:
            return renderExtended(center: center, zoom: zoom, maxIter: maxIter,
                                 size: size, progress: progress)
        case .bigDecimal:
            return renderBigDecimal(center: center, zoom: zoom, maxIter: maxIter,
                                size: size, progress: progress)
        }
    }
    
    // Standard Double precision rendering
    static func renderStandard(center: Complex<Double>,
                       zoom: Double, maxIter: Int, size: Int,
                       progress: ProgressReporter?) -> NSImage? {
        let width = size, height = size
        let span = 3.5 / max(zoom, 1e-6)
        let pixelSpacing = span / Double(width)
        let halfW = Double(width) / 2.0
        let halfH = Double(height) / 2.0

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let counter = AtomicCounter()
        let reportEvery = max(1, height / 100)
        let heightD = Double(height)

        pixels.withUnsafeMutableBufferPointer { buf in
            let ptr = buf.baseAddress!
            DispatchQueue.concurrentPerform(iterations: height) { y in
                for x in 0..<width {
                    let cr = center.real      + (Double(x) - halfW) * pixelSpacing
                    let ci = center.imaginary - (Double(y) - halfH) * pixelSpacing
                    let rgb = pixelStandard(c: Complex<Double>(cr, ci),
                                    maxIter: maxIter, pixelSpacing: pixelSpacing)

                    let idx = (y * width + x) * 4
                    ptr[idx + 0] = UInt8(min(255, max(0, rgb.r * 255)))
                    ptr[idx + 1] = UInt8(min(255, max(0, rgb.g * 255)))
                    ptr[idx + 2] = UInt8(min(255, max(0, rgb.b * 255)))
                    ptr[idx + 3] = 255
                }
                let done = counter.increment()
                if done % reportEvery == 0 || done == height {
                    progress?.set(Double(done) / heightD)
                }
            }
        }
        return makeImage(pixels: pixels, width: width, height: height)
    }
    
    // Extended Decimal precision rendering
    static func renderExtended(center: Complex<Double>,
                       zoom: Double, maxIter: Int, size: Int,
                       progress: ProgressReporter?) -> NSImage? {
        let width = size, height = size
        let span = 3.5 / max(zoom, 1e-6)
        let pixelSpacing = span / Double(width)
        let halfW = Double(width) / 2.0
        let halfH = Double(height) / 2.0
        
        // Convert center to BigFloat
        let centerBF = ComplexBigFloat(center.real, center.imaginary)
        let pixelSpacingBF = BigFloat(pixelSpacing)
        let halfWBF = BigFloat(halfW)
        let halfH_BF = BigFloat(halfH)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let counter = AtomicCounter()
        let reportEvery = max(1, height / 100)
        let heightD = Double(height)

        pixels.withUnsafeMutableBufferPointer { buf in
            let ptr = buf.baseAddress!
            DispatchQueue.concurrentPerform(iterations: height) { y in
                for x in 0..<width {
                    let xBF = BigFloat(Double(x))
                    let yBF = BigFloat(Double(y))
                    
                    let cr = centerBF.real + (xBF - halfWBF) * pixelSpacingBF
                    let ci = centerBF.imaginary - (yBF - halfH_BF) * pixelSpacingBF
                    let c = ComplexBigFloat(cr, ci)
                    
                    let rgb = pixelExtended(c: c, maxIter: maxIter,
                                           pixelSpacing: pixelSpacingBF)

                    let idx = (y * width + x) * 4
                    ptr[idx + 0] = UInt8(min(255, max(0, rgb.r * 255)))
                    ptr[idx + 1] = UInt8(min(255, max(0, rgb.g * 255)))
                    ptr[idx + 2] = UInt8(min(255, max(0, rgb.b * 255)))
                    ptr[idx + 3] = 255
                }
                let done = counter.increment()
                if done % reportEvery == 0 || done == height {
                    progress?.set(Double(done) / heightD)
                }
            }
        }
        return makeImage(pixels: pixels, width: width, height: height)
    }
    
    static func renderBigDecimal(center: Complex<Double>,
                       zoom: Double, maxIter: Int, size: Int,
                       progress: ProgressReporter?) -> NSImage? {
        let width = size, height = size
        let span = 3.5 / max(zoom, 1e-6)
        let pixelSpacing = span / Double(width)
        let halfW = Double(width) / 2.0
        let halfH = Double(height) / 2.0
        
        let centerBD = ComplexBigDecimalFloat(center.real, center.imaginary)
        let pixelSpacingBD = BigDecimalFloat(pixelSpacing)
        let halfWBD = BigDecimalFloat(halfW)
        let halfH_BD = BigDecimalFloat(halfH)

        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let counter = AtomicCounter()
        let reportEvery = max(1, height / 100)
        let heightD = Double(height)

        pixels.withUnsafeMutableBufferPointer { buf in
            let ptr = buf.baseAddress!
            DispatchQueue.concurrentPerform(iterations: height) { y in
                for x in 0..<width {
                    let xBD = BigDecimalFloat(Double(x))
                    let yBD = BigDecimalFloat(Double(y))
                    
                    let cr = centerBD.real + (xBD - halfWBD) * pixelSpacingBD
                    let ci = centerBD.imaginary - (yBD - halfH_BD) * pixelSpacingBD
                    let c = ComplexBigDecimalFloat(cr, ci)
                    
                    let rgb = pixelBigDecimal(c: c, maxIter: maxIter,
                                           pixelSpacing: pixelSpacingBD)

                    let idx = (y * width + x) * 4
                    ptr[idx + 0] = UInt8(min(255, max(0, rgb.r * 255)))
                    ptr[idx + 1] = UInt8(min(255, max(0, rgb.g * 255)))
                    ptr[idx + 2] = UInt8(min(255, max(0, rgb.b * 255)))
                    ptr[idx + 3] = 255
                }
                let done = counter.increment()
                if done % reportEvery == 0 || done == height {
                    progress?.set(Double(done) / heightD)
                }
            }
        }
        return makeImage(pixels: pixels, width: width, height: height)
    }

    private static func pixelStandard(c: Complex<Double>, maxIter: Int,
                              pixelSpacing: Double) -> RGB {
        var z  = Complex<Double>(0, 0)
        var dz = Complex<Double>(0, 0)
        let bailoutSq: Double  = 1e8
        let dzSwitchSq: Double = 1e60

        var iter = 0
        var escaped = false
        var dzInLog = false
        var logDzMag: Double = 0

        while iter < maxIter {
            if !dzInLog {
                dz = Complex(2, 0) * z * dz + Complex(1, 0)
                if dz.lengthSquared > dzSwitchSq {
                    logDzMag = 0.5 * log(dz.lengthSquared)
                    dzInLog  = true
                }
            } else {
                logDzMag += log(2.0) + 0.5 * log(z.lengthSquared + 1e-300)
            }
            z = z * z + c
            iter += 1
            if z.lengthSquared > bailoutSq { escaped = true; break }
        }

        if !escaped { return RGB(r: 0, g: 0, b: 0) }

        let zMag    = z.length
        let logZmag = log(zMag)
        let logDz   = dzInLog ? logDzMag : log(dz.length + 1e-300)
        let logDist = log(2.0) + logZmag + log(logZmag) - logDz
        let d       = exp(logDist) / pixelSpacing
        let shade   = 1.0 - exp(-2.0 * d)

        let smooth = Double(iter) + 1.0 - log2(logZmag)
        let t      = 1.0 - exp(-smooth * 0.045)
        var hue    = (t * 3.0 * 360.0).truncatingRemainder(dividingBy: 360)
        if hue < 0 { hue += 360 }

        let L = 12.0 + 72.0 * shade
        let C = 28.0 + 55.0 * shade
        return lchToRGB(L: L, C: C, H: hue)
    }
    
    private static func pixelExtended(c: ComplexBigFloat, maxIter: Int,
                              pixelSpacing: BigFloat) -> RGB {
        var z = ComplexBigFloat(BigFloat(0), BigFloat(0))
        var dz = ComplexBigFloat(BigFloat(0), BigFloat(0))
        
        let bailoutSq = BigFloat(1e8)
        let dzSwitchSq = BigFloat(1e60)
        let one = BigFloat(1)
        let two = BigFloat(2)

        var iter = 0
        var escaped = false
        var dzInLog = false
        var logDzMag = BigFloat(0)
        
        // Constants for log computation (in Double for speed, converted as needed)
        let log2Val = log(2.0)

        while iter < maxIter {
            if !dzInLog {
                // dz = 2*z*dz + 1
                let dzNew = ComplexBigFloat(
                    two * z.real * dz.real - two * z.imaginary * dz.imaginary + one,
                    two * z.real * dz.imaginary + two * z.imaginary * dz.real
                )
                dz = dzNew
                let dzLenSq = dz.lengthSquared
                if dzLenSq.value > dzSwitchSq.value {
                    logDzMag = BigFloat(0.5 * log(dzLenSq.doubleValue))
                    dzInLog = true
                }
            } else {
                // |dz| huge; |2·z·dz + 1| ≈ 2·|z|·|dz|
                // In log space: log|dz_new| ≈ log(2) + log|z| + log|dz|
                let zLenSq = z.lengthSquared.doubleValue + 1e-300
                logDzMag = logDzMag + BigFloat(log2Val + 0.5 * log(zLenSq))
            }
            
            // z = z*z + c
            let zNew = z * z + c
            z = zNew
            iter += 1
            
            if z.lengthSquared.value > bailoutSq.value {
                escaped = true
                break
            }
        }

        if !escaped { return RGB(r: 0, g: 0, b: 0) }

        let zMag = z.length.doubleValue
        let logZmag = log(zMag)
        let logDz = dzInLog ? logDzMag.doubleValue : log(dz.length.doubleValue + 1e-300)
        let pixelSpacingD = pixelSpacing.doubleValue
        let logDist = log(2.0) + logZmag + log(logZmag) - logDz
        let d = exp(logDist) / pixelSpacingD
        let shade = 1.0 - exp(-2.0 * d)

        let smooth = Double(iter) + 1.0 - log2(logZmag)
        let t = 1.0 - exp(-smooth * 0.045)
        var hue = (t * 3.0 * 360.0).truncatingRemainder(dividingBy: 360)
        if hue < 0 { hue += 360 }

        let L = 12.0 + 72.0 * shade
        let C = 28.0 + 55.0 * shade
        return lchToRGB(L: L, C: C, H: hue)
    }
    
    private static func pixelBigDecimal(c: ComplexBigDecimalFloat, maxIter: Int,
                              pixelSpacing: BigDecimalFloat) -> RGB {
        var z = ComplexBigDecimalFloat(BigDecimalFloat(0), BigDecimalFloat(0))
        var dz = ComplexBigDecimalFloat(BigDecimalFloat(0), BigDecimalFloat(0))
        
        let bailoutSq = BigDecimalFloat(1e8)
        let dzSwitchSq = BigDecimalFloat(1e60)
        let one = BigDecimalFloat(1)
        let two = BigDecimalFloat(2)

        var iter = 0
        var escaped = false
        var dzInLog = false
        var logDzMag = BigDecimalFloat(0)
        
        let log2Val = log(2.0)

        while iter < maxIter {
            if !dzInLog {
                let dzNew = ComplexBigDecimalFloat(
                    two * z.real * dz.real - two * z.imaginary * dz.imaginary + one,
                    two * z.real * dz.imaginary + two * z.imaginary * dz.real
                )
                dz = dzNew
                let dzLenSq = dz.lengthSquared
                if dzLenSq.value > dzSwitchSq.value {
                    logDzMag = BigDecimalFloat(0.5 * log(dzLenSq.doubleValue))
                    dzInLog = true
                }
            } else {
                let zLenSq = z.lengthSquared.doubleValue + 1e-300
                logDzMag = logDzMag + BigDecimalFloat(log2Val + 0.5 * log(zLenSq))
            }
            
            let zNew = z * z + c
            z = zNew
            iter += 1
            
            if z.lengthSquared.value > bailoutSq.value {
                escaped = true
                break
            }
        }

        if !escaped { return RGB(r: 0, g: 0, b: 0) }

        let zMag = z.length.doubleValue
        let logZmag = log(zMag)
        let logDz = dzInLog ? logDzMag.doubleValue : log(dz.length.doubleValue + 1e-300)
        let pixelSpacingD = pixelSpacing.doubleValue
        let logDist = log(2.0) + logZmag + log(logZmag) - logDz
        let d = exp(logDist) / pixelSpacingD
        let shade = 1.0 - exp(-2.0 * d)

        let smooth = Double(iter) + 1.0 - log2(logZmag)
        let t = 1.0 - exp(-smooth * 0.045)
        var hue = (t * 3.0 * 360.0).truncatingRemainder(dividingBy: 360)
        if hue < 0 { hue += 360 }

        let L = 12.0 + 72.0 * shade
        let C = 28.0 + 55.0 * shade
        return lchToRGB(L: L, C: C, H: hue)
    }

    static func makeImage(pixels: [UInt8], width: Int, height: Int) -> NSImage? {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let cg = CGImage(
            width: width, height: height,
            bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: info,
            provider: provider, decode: nil,
            shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }
    
    static func benchmark(center: Complex<Double>,
                         zoom: Double, maxIter: Int, size: Int) -> (decimalTime: Double, bigDecimalTime: Double) {
        let startDecimal = Date()
        _ = renderExtended(center: center, zoom: zoom, maxIter: maxIter,
                          size: size, progress: nil)
        let decimalTime = Date().timeIntervalSince(startDecimal)
        
        let startBigDecimal = Date()
        _ = renderBigDecimal(center: center, zoom: zoom, maxIter: maxIter,
                            size: size, progress: nil)
        let bigDecimalTime = Date().timeIntervalSince(startBigDecimal)
        
        return (decimalTime, bigDecimalTime)
    }
}

