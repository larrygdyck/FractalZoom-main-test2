//
//  PerturbationRenderModel.swift
//  Mandelbrot
//
//  Multi-GPU renderer for the perturbation-theory + series-approximation kernel.
//
//  It deliberately mirrors MandelbrotMetalRenderer (GPURenderModel.swift): the
//  image is split into horizontal strips, one per GPU, each strip is dispatched
//  on its own device/queue, and the results are stitched together on the CPU.
//  The only additions are the read-only reference-orbit and SA-coefficient
//  buffers, which are uploaded once per device.
//
//  No Apple-Silicon-only APIs are used. Discrete Intel/AMD GPUs (non-unified
//  memory) get the managed-storage + blit-synchronize read-back path, exactly
//  like the existing renderer.
//

import Metal
import SwiftUI

final class MandelbrotPerturbationRenderer {

    struct DeviceContext {
        let device:   MTLDevice
        let queue:    MTLCommandQueue
        let pipeline: MTLComputePipelineState
    }

    let contexts: [DeviceContext]
    var deviceNames: [String] { contexts.map { $0.device.name } }

    init() {
        // Same device-selection policy as MandelbrotMetalRenderer: prefer the
        // discrete (non-low-power) GPUs, fall back to everything available.
        let all      = MTLCopyAllDevices()
        let discrete = all.filter { !$0.isLowPower }
        let chosen   = discrete.isEmpty ? all : discrete

        var built: [DeviceContext] = []
        for device in chosen {
            guard let queue   = device.makeCommandQueue(),
                  let library = device.makeDefaultLibrary(),
                  let fn      = library.makeFunction(name: "mandelbrotPerturbation"),
                  let pipe    = try? device.makeComputePipelineState(function: fn)
            else { continue }
            built.append(DeviceContext(device: device, queue: queue, pipeline: pipe))
        }
        self.contexts = built
    }

    /// Render one perturbation frame across all GPUs.
    /// `centerRealText` / `centerImagText` are the high-precision center strings
    /// (parsed to arbitrary precision for the reference orbit).
    func renderImage(centerRealText: String,
                     centerImagText: String,
                     zoom: Double,
                     maxIter: Int,
                     size: Int,
                     numCoeffs: Int,
                     useSeries: Bool,
                     progress: ProgressReporter?) -> NSImage? {

        guard !contexts.isEmpty, size > 0 else { return nil }
        let width = size, height = size

        // 1) The one expensive, full-precision calculation (CPU, reports 0…0.5).
        guard let data = PerturbationPrep.prepare(
                centerRealText: centerRealText, centerImagText: centerImagText,
                zoom: zoom, maxIter: maxIter, size: size,
                numCoeffs: numCoeffs, useSeries: useSeries, progress: progress)
        else { return nil }

        // 2) Cheap, parallel per-pixel work, split into one row-strip per GPU.
        let n         = contexts.count
        let baseRows  = height / n
        let extraRows = height % n

        struct Strip {
            let buffer: MTLBuffer
            let cmd:    MTLCommandBuffer
            let rowOffset: Int
            let rowCount:  Int
        }
        var strips: [Strip] = []
        var cursor = 0

        let completed = AtomicCounter()
        let total     = contexts.count

        for (i, ctx) in contexts.enumerated() {
            let rowCount = baseRows + (i < extraRows ? 1 : 0)
            if rowCount == 0 { continue }

            // --- read-only inputs (shared storage works on every GPU) ---
            let refBytes   = max(1, data.referenceOrbit.count) * MemoryLayout<SIMD2<Float>>.stride
            let coeffArray = data.coeffRow.isEmpty ? [MEComplex()] : data.coeffRow
            let coeffBytes = coeffArray.count * MemoryLayout<MEComplex>.stride

            guard let refBuf = ctx.device.makeBuffer(bytes: data.referenceOrbit,
                                                     length: refBytes,
                                                     options: [.storageModeShared]),
                  let coeffBuf = ctx.device.makeBuffer(bytes: coeffArray,
                                                       length: coeffBytes,
                                                       options: [.storageModeShared])
            else { continue }

            var params = PerturbParams(
                width: UInt32(width), height: UInt32(height),
                maxIter: UInt32(maxIter),
                maxRefIter: UInt32(data.maxRefIter),
                refLength: UInt32(data.referenceOrbit.count),
                skippedIter: UInt32(data.skip),
                numCoeffs: UInt32(data.numCoeffs),
                rowOffset: UInt32(cursor), rowCount: UInt32(rowCount),
                useSeries: data.useSeries ? 1 : 0,
                bailoutSq: data.bailoutSq,
                psMantissa: data.psMantissa, psExp: data.psExp,
                halfW: data.halfW, halfH: data.halfH)

            // --- output strip (managed + blit on non-unified, e.g. discrete Intel) ---
            let outBytes = width * rowCount * 4
            let outStorage: MTLResourceOptions = ctx.device.hasUnifiedMemory
                ? [.storageModeShared] : [.storageModeManaged]

            guard let out       = ctx.device.makeBuffer(length: outBytes, options: outStorage),
                  let paramsBuf = ctx.device.makeBuffer(bytes: &params,
                                                        length: MemoryLayout<PerturbParams>.stride,
                                                        options: [.storageModeShared]),
                  let cmd       = ctx.queue.makeCommandBuffer(),
                  let enc       = cmd.makeComputeCommandEncoder()
            else { continue }

            enc.setComputePipelineState(ctx.pipeline)
            enc.setBuffer(out,       offset: 0, index: 0)
            enc.setBuffer(paramsBuf, offset: 0, index: 1)
            enc.setBuffer(refBuf,    offset: 0, index: 2)
            enc.setBuffer(coeffBuf,  offset: 0, index: 3)

            let grid = MTLSize(width: width, height: rowCount, depth: 1)
            let tg   = MTLSize(width: 16, height: 16, depth: 1)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()

            if !ctx.device.hasUnifiedMemory, let blit = cmd.makeBlitCommandEncoder() {
                blit.synchronize(resource: out)
                blit.endEncoding()
            }

            cmd.addCompletedHandler { _ in
                let done = completed.increment()
                progress?.set(0.5 + 0.5 * Double(done) / Double(total))
            }
            cmd.commit()

            strips.append(Strip(buffer: out, cmd: cmd, rowOffset: cursor, rowCount: rowCount))
            cursor += rowCount
        }

        // 3) Stitch the strips back into one image.
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        pixels.withUnsafeMutableBufferPointer { dst in
            for s in strips {
                s.cmd.waitUntilCompleted()
                let src = s.buffer.contents().assumingMemoryBound(to: UInt8.self)
                memcpy(dst.baseAddress!.advanced(by: s.rowOffset * width * 4),
                       src, s.rowCount * width * 4)
            }
        }
        return Self.makeImage(pixels: pixels, width: width, height: height)
    }

    private static func makeImage(pixels: [UInt8], width: Int, height: Int) -> NSImage? {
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
}
