//
//  ContentView.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

import SwiftUI
import ComplexModule
import Combine

struct ContentView: View {
    
    // Parameters shown in controls
    @State private var selectedTarget: Target?   = targets[0]
    @State private var engine: RenderEngine      = .gpu
    @State private var precision: PrecisionMode  = .standard
    @State private var centerRealText: String    = "-0.5"
    @State private var centerImagText: String    =  "0"
    @State private var zoomText:       String    =  "0.5"
    @State private var maxIter: Double           =  512
    
    // Output state
    @State private var image: NSImage?           = nil
    @State private var isRendering               = false
    @State private var renderSeconds: Double     = 0
    @State private var imageViewSize: CGSize     = CGSize(width: 800, height: 800)
    @State private var pendingResize: DispatchWorkItem? = nil
    @State private var renderSeq: Int            = 0
    @State private var benchmarkResult: String   = ""
    
    // What's currently ON SCREEN (used for click→complex conversion)
    @State private var renderedCenter = Complex<Double>(-0.5, 0)
    @State private var renderedZoom:  Double = 0.5
    
    @StateObject private var progress  = ProgressReporter()
    @State private var renderer        = MandelbrotMetalRenderer()
    @State private var perturbRenderer = MandelbrotPerturbationRenderer()   // ADDED
    @State private var saTerms: Double = 5                                   // ADDED: series-approximation terms (2...5)
    @State private var useSeries: Bool = true                                // ADDED
    @State private var aspect          = AspectRatioController()
    
    private let controlsAreaWidth: CGFloat = 380

    var body: some View {
        HStack(spacing: 0) {
            controlsView
                .frame(width: controlsAreaWidth, alignment: .topLeading)
                .overlay(alignment: .trailing) { Divider() }
            
            GeometryReader { geo in
                ZStack {
                    Color.black
                    if let img = image {
                        Image(nsImage: img)
                            .resizable()
                            .interpolation(.none)
                    }
                    if isRendering {
                        progressOverlay
                    }
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onEnded { value in
                            handleImageClick(at: value.location, in: geo.size)
                        }
                )
                .onAppear {
                    imageViewSize = geo.size
                    render()
                }
                .onChange(of: geo.size) { _, new in
                    imageViewSize = new
                    scheduleRenderAfterResize()
                }
            }
        }
        .frame(minWidth: controlsAreaWidth + 300, minHeight: 300)
        .background(
            WindowAccessor { window in
                if !(window.delegate is AspectRatioController) {
                    aspect.controlsWidth = controlsAreaWidth
                    window.delegate = aspect
                    window.contentMinSize = NSSize(width: controlsAreaWidth + 300,
                                                   height: 300)
                }
            }
        )
    }
    
    // Progress overlay
    private var progressOverlay: some View {
        VStack(spacing: 10) {
            ProgressView(value: progress.value)
                .progressViewStyle(.linear)
                .frame(width: 220)
            Text(String(format: "%.0f%%   ·   %@",
                        progress.value * 100, engine.rawValue))
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .padding(16)
        .background(.regularMaterial)
        .cornerRadius(12)
    }
    
    private var controlsView: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Mandelbrot Explorer")
                .font(.title2)
                .bold()
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            
            Picker("Engine", selection: $engine) {
                ForEach(RenderEngine.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .onChange(of: engine) { _, _ in render() }
            
            // Precision toggle (only for CPU)
            if engine == .cpu {
                // FIX: Removed .pickerStyle(.segmented). On macOS this renders
                // as a compact pop-up menu that never overflows the sidebar.
                Picker("Precision", selection: $precision) {
                    ForEach(PrecisionMode.allCases) { Text($0.rawValue).tag($0) }
                }
                .onChange(of: precision) { _, _ in render() }
            }

            // ADDED: Series-approximation controls (Perturbation engine only)
            if engine == .perturbation {
                Toggle("Series Approximation", isOn: $useSeries)
                    .onChange(of: useSeries) { _, _ in render() }
                VStack(alignment: .leading, spacing: 4) {
                    Text("SA Terms: \(Int(saTerms))").bold()
                    Slider(value: $saTerms, in: 2...5, step: 1,
                           onEditingChanged: { editing in if !editing { render() } })
                }
            }

            Divider()
            
            VStack(alignment: .leading, spacing: 4) {
                Text("Preset").bold()
                Picker("", selection: Binding(
                    get: { selectedTarget },
                    set: { newValue in
                        selectedTarget = newValue
                        if let t = newValue {
                            centerRealText = formatCoord(t.centerReal)
                            centerImagText = formatCoord(t.centerImag)
                            zoomText       = formatZoom(t.defaultZoom)
                            render()
                        }
                    })) {
                        Text("— Custom —").tag(Optional<Target>.none)
                        ForEach(targets) { Text($0.name).tag(Optional($0)) }
                    }
                    .labelsHidden()
            }
            
            VStack(alignment: .leading, spacing: 4) {
                Text("Center (Real)").bold()
                TextField("Re", text: $centerRealText)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(.body, design: .monospaced))
                    .onSubmit { selectedTarget = nil; render() }
            }
            
            VStack(alignment: .leading, spacing: 4) {
                Text("Center (Imaginary)").bold()
                TextField("Im", text: $centerImagText)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(.body, design: .monospaced))
                    .onSubmit { selectedTarget = nil; render() }
            }
            
            VStack(alignment: .leading, spacing: 4) {
                Text("Zoom").bold()
                TextField("Zoom", text: $zoomText)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { render() }
            }
            
            VStack(alignment: .leading, spacing: 4) {
                Text("Max Iterations: \(Int(maxIter))").bold()
                Slider(value: $maxIter, in: 200...8000, step: 100,
                       onEditingChanged: { editing in if !editing { render() } })
            }
            
            Button(action: render) {
                HStack {
                    if isRendering { ProgressView().controlSize(.small) }
                    Text(isRendering ? "Rendering…" : "Render")
                }
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(isRendering)
   /*
            if engine == .cpu {
                // FIX: Shortened label + removed fixedSize/lineLimit modifiers so
                // the button stays comfortably inside the sidebar.
                Button(action: runBenchmark) {
                    Text("Run Benchmark")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.regular)
                .disabled(isRendering)
                
                if !benchmarkResult.isEmpty {
                    Text(benchmarkResult)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.top, 4)
                }
            }
       */
            Text("Tip: click anywhere on the image to recenter.")
                .font(.caption).foregroundStyle(.secondary)
            
            Divider()
            
            VStack(alignment: .leading, spacing: 4) {
                switch engine {
                case .gpu:
                    Text("GPUs in use: \(renderer.contexts.count)")
                        .font(.caption).bold()
                    ForEach(Array(renderer.deviceNames.enumerated()), id: \.offset) { _, name in
                        Text("• \(name)").font(.caption)
                            .lineLimit(1).truncationMode(.tail)
                    }
                case .cpu:
                    Text("CPU cores: \(ProcessInfo.processInfo.activeProcessorCount)")
                        .font(.caption).bold()
                    Text("Precision: \(precision.rawValue)")
                        .font(.caption).foregroundStyle(.secondary)
                case .perturbation:                                  // ADDED
                    Text("Perturbation GPUs: \(perturbRenderer.contexts.count)")
                        .font(.caption).bold()
                    ForEach(Array(perturbRenderer.deviceNames.enumerated()), id: \.offset) { _, name in
                        Text("• \(name)").font(.caption).lineLimit(1).truncationMode(.tail)
                    }
                    Text(useSeries ? "Series approximation: ON (\(Int(saTerms)) terms)" : "Series approximation: OFF")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if renderSeconds > 0 {
                    Text(String(format: "Last render: %.2f s", renderSeconds))
                        .font(.caption).foregroundStyle(.secondary)
                        .padding(.top, 4)
                }
            }
            
            Spacer()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
    }
    
    // Interaction
    private func handleImageClick(at point: CGPoint, in viewSize: CGSize) {
        guard viewSize.width > 0, viewSize.height > 0 else { return }
        let span = 3.5 / max(renderedZoom, 1e-6)
        let cx = renderedCenter.real
        + (point.x / viewSize.width  - 0.5) * span
        let cy = renderedCenter.imaginary
        - (point.y / viewSize.height - 0.5) * span
        
        centerRealText = formatCoord(cx)
        centerImagText = formatCoord(cy)
        selectedTarget = nil
        render()
    }
    
    private func scheduleRenderAfterResize() {
        pendingResize?.cancel()
        let work = DispatchWorkItem { render() }
        pendingResize = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15, execute: work)
    }
    
    // Render orchestration
    private func render() {
        let cr   = Double(centerRealText) ?? renderedCenter.real
        let ci   = Double(centerImagText) ?? renderedCenter.imaginary
        let zoom = max(1e-6, Double(zoomText) ?? renderedZoom)
        let center = Complex<Double>(cr, ci)
        let iter   = Int(maxIter)
        
        let scale  = NSScreen.main?.backingScaleFactor ?? 1.0
        let side   = min(imageViewSize.width, imageViewSize.height)
        let size   = max(100, min(3200, Int((side * scale).rounded())))
        
        renderSeq += 1
        let mySeq = renderSeq
        let engineSnapshot = engine
        let precisionSnapshot = precision
        let crText = centerRealText                 // ADDED: high-precision center (strings)
        let ciText = centerImagText                 // ADDED
        let saTermsSnapshot = Int(saTerms)          // ADDED
        let useSeriesSnapshot = useSeries           // ADDED
        let pr = perturbRenderer                    // ADDED
        let start  = Date()
        
        isRendering = true
        progress.reset()
        
        let r = renderer
        DispatchQueue.global(qos: .userInitiated).async {
            let img: NSImage?
            switch engineSnapshot {
            case .gpu:
                img = r.renderImage(center: center, zoom: zoom,
                                    maxIter: iter, size: size,
                                    progress: progress)
            case .cpu:
                img = CPUMandelbrot.render(center: center, zoom: zoom,
                                           maxIter: iter, size: size,
                                           progress: progress,
                                           precision: precisionSnapshot)
            case .perturbation:                                  // ADDED
                img = pr.renderImage(centerRealText: crText, centerImagText: ciText,
                                     zoom: zoom, maxIter: iter, size: size,
                                     numCoeffs: saTermsSnapshot, useSeries: useSeriesSnapshot,
                                     progress: progress)
            }
            DispatchQueue.main.async {
                guard mySeq == renderSeq else { return }
                image          = img
                renderedCenter = center
                renderedZoom   = zoom
                renderSeconds  = Date().timeIntervalSince(start)
                isRendering    = false
                progress.set(1.0)
            }
        }
    }
    
    private func runBenchmark() {
        let cr   = Double(centerRealText) ?? renderedCenter.real
        let ci   = Double(centerImagText) ?? renderedCenter.imaginary
        let zoom = max(1e-6, Double(zoomText) ?? renderedZoom)
        let center = Complex<Double>(cr, ci)
        let iter   = Int(maxIter)
        
        let scale  = NSScreen.main?.backingScaleFactor ?? 1.0
        let side   = min(imageViewSize.width, imageViewSize.height)
        let size   = max(100, min(3200, Int((side * scale).rounded())))
        
        isRendering = true
        benchmarkResult = "Running benchmark..."
        
        DispatchQueue.global(qos: .userInitiated).async {
            let result = CPUMandelbrot.benchmark(center: center, zoom: zoom,
                                                 maxIter: iter, size: size)
            DispatchQueue.main.async {
                isRendering = false
                benchmarkResult = String(format: "Decimal: %.2fs | BigDecimal: %.2fs",
                                       result.decimalTime, result.bigDecimalTime)
            }
        }
    }
}

private func formatCoord(_ value: Double) -> String {
      let formatter = NumberFormatter()
      formatter.numberStyle = .decimal
      formatter.minimumFractionDigits = 0
      formatter.maximumFractionDigits = 12
      formatter.usesGroupingSeparator = false
      return formatter.string(from: NSNumber(value: value)) ?? String(value)
  }

  private func formatZoom(_ value: Double) -> String {
      let formatter = NumberFormatter()
      formatter.numberStyle = .decimal
      formatter.minimumFractionDigits = 0
      formatter.maximumFractionDigits = 6
      formatter.usesGroupingSeparator = false
      return formatter.string(from: NSNumber(value: value)) ?? String(value)
  }
