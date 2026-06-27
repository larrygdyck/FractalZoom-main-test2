//
//  GPURenderModel.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

import Metal
import ComplexModule
import SwiftUI

// Multi-GPU renderer

final class MandelbrotMetalRenderer {

    struct ShaderParams {
        var center:    SIMD2<Float>
        var span:      Float
        var width:     UInt32
        var height:    UInt32
        var maxIter:   UInt32
        var rowOffset: UInt32
        var rowCount:  UInt32
    }

    struct DeviceContext {
        let device: MTLDevice
        let queue:  MTLCommandQueue
        let pipeline: MTLComputePipelineState
    }

    let contexts: [DeviceContext]
    var deviceNames: [String] { contexts.map { $0.device.name } }

    init() {
        let all      = MTLCopyAllDevices()
        let discrete = all.filter { !$0.isLowPower }
        let chosen   = discrete.isEmpty ? all : discrete

        var built: [DeviceContext] = []
        for device in chosen {
            guard let queue   = device.makeCommandQueue(),
                  let library = device.makeDefaultLibrary(),
                  //Self.library = library,
                  //let library = try? device.makeLibrary(source: MandelbrotMSL, options: nil),
                  let fn      = library.makeFunction(name: "mandelbrotDEM"),
                  let pipe    = try? device.makeComputePipelineState(function: fn)
            else { continue }
            built.append(DeviceContext(device: device, queue: queue, pipeline: pipe))
        }
        self.contexts = built
    }

    func renderImage(center: Complex<Double>, zoom: Double,
                     maxIter: Int, size: Int,
                     progress: ProgressReporter?) -> NSImage? {
        guard !contexts.isEmpty, size > 0 else { return nil }
        let width = size, height = size

        let span    = Float(3.5 / max(zoom, 1e-6))
        let centerF = SIMD2<Float>(Float(center.real), Float(center.imaginary))

        let n         = contexts.count
        let baseRows  = height / n
        let extraRows = height % n

        struct Strip {
            let ctx: DeviceContext
            let buffer: MTLBuffer
            let cmd: MTLCommandBuffer
            let rowOffset: Int
            let rowCount: Int
        }
        var strips: [Strip] = []
        var cursor = 0

        let completed = AtomicCounter()
        let total = min(contexts.count, n)

        for (i, ctx) in contexts.enumerated() {
            let rowCount = baseRows + (i < extraRows ? 1 : 0)
            if rowCount == 0 { continue }

            let bytes = width * rowCount * 4
            let storage: MTLResourceOptions = ctx.device.hasUnifiedMemory
                ? [.storageModeShared] : [.storageModeManaged]

            guard let out = ctx.device.makeBuffer(length: bytes, options: storage) else { continue }

            var params = ShaderParams(
                center: centerF, span: span,
                width: UInt32(width), height: UInt32(height),
                maxIter: UInt32(maxIter),
                rowOffset: UInt32(cursor), rowCount: UInt32(rowCount))

            guard let paramsBuf = ctx.device.makeBuffer(
                    bytes: &params,
                    length: MemoryLayout<ShaderParams>.stride,
                    options: [.storageModeShared]),
                  let cmd      = ctx.queue.makeCommandBuffer(),
                  let enc      = cmd.makeComputeCommandEncoder()
            else { continue }

            enc.setComputePipelineState(ctx.pipeline)
            enc.setBuffer(out,       offset: 0, index: 0)
            enc.setBuffer(paramsBuf, offset: 0, index: 1)

            let grid = MTLSize(width: width, height: rowCount, depth: 1)
            let tg   = MTLSize(width: 16, height: 16, depth: 1)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()

            if !ctx.device.hasUnifiedMemory,
               let blit = cmd.makeBlitCommandEncoder() {
                blit.synchronize(resource: out)
                blit.endEncoding()
            }

            cmd.addCompletedHandler { _ in
                let done = completed.increment()
                progress?.set(Double(done) / Double(total))
            }

            cmd.commit()

            strips.append(Strip(ctx: ctx, buffer: out, cmd: cmd,
                                rowOffset: cursor, rowCount: rowCount))
            cursor += rowCount
        }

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

