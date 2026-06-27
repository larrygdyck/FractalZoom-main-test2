//  MandelbrotApp.swift
import SwiftUI
import Metal
import ComplexModule
import Combine
import Foundation

@main
struct MandelbrotApp: App {
    var body: some Scene {
        WindowGroup("Mandelbrot Explorer") {
            ContentView()
        }
        .defaultSize(width: 1180, height: 800)
    }
}

