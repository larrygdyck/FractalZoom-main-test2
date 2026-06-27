
//  Targets.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

import Foundation

// Targets

struct Target: Identifiable, Hashable {
    let id = UUID()
    let name: String
    let centerReal: Double
    let centerImag: Double
    let defaultZoom: Double
}

let targets: [Target] = [
    Target(name: "Full Set",             centerReal: -0.5,               centerImag:  0.0,               defaultZoom: 0.5),
    Target(name: "Seahorse Valley",      centerReal: -0.743643887037151, centerImag:  0.131825904205330, defaultZoom: 2000),
    Target(name: "Elephant Valley",      centerReal:  0.275,             centerImag:  0.006,             defaultZoom: 150),
    Target(name: "Triple Spiral Valley", centerReal: -0.088,             centerImag:  0.654,             defaultZoom: 500),
    Target(name: "Mini Mandelbrot",      centerReal: -1.749972,          centerImag:  0.0,               defaultZoom: 3000),
    Target(name: "Scepter Valley",       centerReal: -0.1011,            centerImag:  0.9563,            defaultZoom: 300),
    Target(name: "Spiral Arms",          centerReal: -0.761574,          centerImag: -0.0847596,         defaultZoom: 500),
    Target(name: "Feigenbaum Point",     centerReal: -1.401155,          centerImag:  0.0,               defaultZoom: 2500)
]

