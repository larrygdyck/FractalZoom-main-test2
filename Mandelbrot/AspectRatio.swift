//
//  AspectRatio.swift
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//

import SwiftUI

// Window aspect ratio enforcement

final class AspectRatioController: NSObject, NSWindowDelegate {
    var controlsWidth: CGFloat = 300
    var minImageSide:  CGFloat = 300

    func windowWillResize(_ sender: NSWindow, to proposed: NSSize) -> NSSize {
        let current = sender.frame.size
        let dw = abs(proposed.width  - current.width)
        let dh = abs(proposed.height - current.height)

        let content  = sender.contentRect(forFrameRect: NSRect(origin: .zero, size: proposed)).size
        var contentW = content.width
        var contentH = content.height

        if dh > dw {
            contentH = max(minImageSide, contentH)
            contentW = controlsWidth + contentH
        } else {
            contentW = max(minImageSide + controlsWidth, contentW)
            contentH = contentW - controlsWidth
        }
        return sender.frameRect(forContentRect:
            NSRect(x: 0, y: 0, width: contentW, height: contentH)).size
    }
}

struct WindowAccessor: NSViewRepresentable {
    let configure: (NSWindow) -> Void
    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        DispatchQueue.main.async { [weak v] in
            if let w = v?.window { configure(w) }
        }
        return v
    }
    func updateNSView(_ v: NSView, context: Context) {
        DispatchQueue.main.async { [weak v] in
            if let w = v?.window { configure(w) }
        }
    }
}
