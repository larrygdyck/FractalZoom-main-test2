//
//  ColorModel.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

import Foundation

// LCH → Lab → XYZ → sRGB

struct RGB { var r, g, b: Double }

func lchToRGB(L: Double, C: Double, H: Double) -> RGB {
    let hRad = H * .pi / 180.0
    return labToRGB(L: L, a: cos(hRad) * C, b: sin(hRad) * C)
}

func labToRGB(L: Double, a: Double, b: Double) -> RGB {
    let fy = (L + 16.0) / 116.0
    let fx = a / 500.0 + fy
    let fz = fy - b / 200.0
    let delta = 6.0 / 29.0
    func finv(_ t: Double) -> Double {
        t > delta ? t * t * t : 3.0 * delta * delta * (t - 4.0 / 29.0)
    }
    let X = 0.95047 * finv(fx)
    let Y = 1.00000 * finv(fy)
    let Z = 1.08883 * finv(fz)

    var r = X *  3.2404542 + Y * -1.5371385 + Z * -0.4985314
    var g = X * -0.9692660 + Y *  1.8760108 + Z *  0.0415560
    var bl = X *  0.0556434 + Y * -0.2040259 + Z *  1.0572252
    r = min(1, max(0, r)); g = min(1, max(0, g)); bl = min(1, max(0, bl))

    func gamma(_ c: Double) -> Double {
        c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1.0/2.4) - 0.055
    }
    return RGB(r: gamma(r), g: gamma(g), b: gamma(bl))
}
