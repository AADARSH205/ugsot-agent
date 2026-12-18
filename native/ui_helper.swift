import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import ScreenCaptureKit
import Vision

enum HelperError: Error, CustomStringConvertible {
    case usage(String)
    case invalidArguments(String)
    case eventCreationFailed(String)

    var description: String {
        switch self {
        case .usage(let msg), .invalidArguments(let msg), .eventCreationFailed(let msg):
            return msg
        }
    }
}

private func printHelp() {
    let helpText = """
    ui_helper - Native macOS CoreGraphics input & Accessibility helper

    Usage:
      ui_helper ax-check [--prompt]
      ui_helper screen-check
      ui_helper screen-size
      ui_helper window-info <AppName>
      ui_helper annotate-grid <inputPath> <outputPath>
      ui_helper draw-crosshair <inputPath> <outputPath> <x> <y> [label]
      ui_helper ocr <inputPath>
      ui_helper frontmost-app
      ui_helper activate <AppName>
      ui_helper mouse-pos
      ui_helper click <x> <y>
      ui_helper scroll <x> <y> <dy>
      ui_helper paste
      ui_helper key <return|tab|esc|selectall|backspace>
      ui_helper release-modifiers
      ui_helper stdio
      ui_helper --help

    Subcommands:
      ax-check [--prompt]             Verify macOS Accessibility permission (optionally open prompt)
      screen-check                    Verify macOS Screen Recording permission
      screen-size                     Print logical main display size as "width,height"
      window-info <AppName>           Print largest layer-0 window as "wid,x,y,width,height"
      annotate-grid <in> <out>        Save a copy with faint pixel ruler ticks for vision accuracy
      draw-crosshair <in> <out> <x> <y> [label]
                                      Draw crosshair + label at pixel (x, y) for click-replay debugging
      ocr <inputPath>                 Run Apple Vision OCR and print normalized 0..1000 JSON boxes
      frontmost-app                   Print localized name of the frontmost app
      activate <AppName>              Activate a running macOS app without AppleScript overhead
      mouse-pos                       Print current cursor coordinates as "x,y"
      click <x> <y>                   Move cursor and perform a left mouse click
      scroll <x> <y> <dy>             Move cursor and scroll vertically by <dy> lines (+ up, - down)
      paste                           Send Cmd+V paste keystroke
      key <name>                      Send key: return, tab, esc, selectall (Cmd+A), backspace
      release-modifiers               Release any held modifier keys (Cmd/Shift/Option/Ctrl)
      stdio                           Persistent line-oriented command server on stdin/stdout
    """
    print(helpText)
}

private func createSource() throws -> CGEventSource {
    guard let source = CGEventSource(stateID: .privateState) else {
        throw HelperError.eventCreationFailed("Failed to create CGEventSource")
    }
    return source
}

private func currentMousePos() throws -> CGPoint {
    guard let event = CGEvent(source: nil) else {
        throw HelperError.eventCreationFailed("Failed to read current mouse location")
    }
    return event.location
}

private func currentFrontmostAppName() -> String {
    if Thread.isMainThread {
        CFRunLoopRunInMode(.defaultMode, 0.002, false)
        return NSWorkspace.shared.frontmostApplication?.localizedName ?? ""
    }
    return DispatchQueue.main.sync {
        CFRunLoopRunInMode(.defaultMode, 0.002, false)
        return NSWorkspace.shared.frontmostApplication?.localizedName ?? ""
    }
}

private func logicalScreenSize() -> (Int, Int) {
    if let frame = NSScreen.main?.frame {
        return (Int(frame.width), Int(frame.height))
    }
    let bounds = CGDisplayBounds(CGMainDisplayID())
    return (Int(bounds.width), Int(bounds.height))
}

private func findMainWindowInfo(forApp rawName: String) -> (Int, Int, Int, Int, Int)? {
    let target = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
        .replacingOccurrences(of: ".app", with: "")
    guard !target.isEmpty else { return nil }

    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as? [[String: Any]] ?? []

    var best: (wid: Int, x: Int, y: Int, w: Int, h: Int, area: Int)?
    for win in list {
        let layer = win[kCGWindowLayer as String] as? Int ?? -1
        if layer != 0 { continue }
        let alpha = (win[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1.0
        if alpha <= 0.0 { continue }
        let owner = (win[kCGWindowOwnerName as String] as? String ?? "").lowercased()
        if owner != target && !owner.contains(target) { continue }
        guard
            let wid = win[kCGWindowNumber as String] as? Int,
            let bounds = win[kCGWindowBounds as String] as? [String: Any],
            let wNum = bounds["Width"] as? NSNumber,
            let hNum = bounds["Height"] as? NSNumber,
            let xNum = bounds["X"] as? NSNumber,
            let yNum = bounds["Y"] as? NSNumber
        else { continue }

        let w = wNum.intValue
        let h = hNum.intValue
        if w < 100 || h < 100 { continue }
        let area = w * h
        if best == nil || area > best!.area {
            best = (wid, xNum.intValue, yNum.intValue, w, h, area)
        }
    }
    guard let match = best else { return nil }
    return (match.wid, match.x, match.y, match.w, match.h)
}

private func annotateGrid(inputPath: String, outputPath: String) throws {
    guard let image = NSImage(contentsOfFile: inputPath),
          let tiff = image.tiffRepresentation,
          let srcRep = NSBitmapImageRep(data: tiff)
    else {
        throw HelperError.invalidArguments("Failed to load image at \(inputPath)")
    }

    let w = srcRep.pixelsWide
    let h = srcRep.pixelsHigh
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: w,
        pixelsHigh: h,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else {
        throw HelperError.eventCreationFailed("Failed to allocate bitmap context")
    }
    rep.size = NSSize(width: w, height: h)

    NSGraphicsContext.saveGraphicsState()
    guard let ctx = NSGraphicsContext(bitmapImageRep: rep) else {
        NSGraphicsContext.restoreGraphicsState()
        throw HelperError.eventCreationFailed("Failed to create NSGraphicsContext")
    }
    NSGraphicsContext.current = ctx

    let cg = ctx.cgContext
    if let cgImg = srcRep.cgImage {
        cg.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
    }

    // Draw faint horizontal Y-guides and vertical X-guides in top-left pixel coordinates.
    cg.saveGState()
    cg.translateBy(x: 0, y: CGFloat(h))
    cg.scaleBy(x: 1, y: -1)
    cg.setLineWidth(1.0)
    for y in stride(from: 100, to: h, by: 50) {
        let isMajor = (y % 100 == 0)
        cg.setStrokeColor(NSColor(calibratedRed: 1.0, green: 0.85, blue: 0.2, alpha: isMajor ? 0.20 : 0.10).cgColor)
        cg.move(to: CGPoint(x: 72, y: y))
        cg.addLine(to: CGPoint(x: w - 12, y: y))
        cg.strokePath()
    }
    for x in stride(from: 200, to: w, by: 200) {
        cg.setStrokeColor(NSColor(calibratedRed: 0.35, green: 0.85, blue: 1.0, alpha: 0.14).cgColor)
        cg.move(to: CGPoint(x: x, y: 90))
        cg.addLine(to: CGPoint(x: x, y: h))
        cg.strokePath()
    }
    cg.restoreGState()

    // Draw upright labels in standard bottom-up AppKit coordinates.
    let attrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .semibold),
        .foregroundColor: NSColor(calibratedRed: 1.0, green: 0.88, blue: 0.25, alpha: 0.92),
        .backgroundColor: NSColor(calibratedWhite: 0.0, alpha: 0.65),
    ]
    for y in stride(from: 200, to: h, by: 50) {
        let label = NSString(string: "y\(y)")
        let textY = CGFloat(h - y) - 7.0
        label.draw(at: NSPoint(x: 78, y: textY), withAttributes: attrs)
        label.draw(at: NSPoint(x: CGFloat(w - 48), y: textY), withAttributes: attrs)
    }
    for x in stride(from: 200, to: w, by: 200) {
        let label = NSString(string: "x\(x)")
        label.draw(at: NSPoint(x: CGFloat(x + 3), y: 4.0), withAttributes: attrs)
    }

    NSGraphicsContext.restoreGraphicsState()

    guard let jpgData = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.88]) else {
        throw HelperError.eventCreationFailed("Failed to encode annotated JPEG")
    }
    try jpgData.write(to: URL(fileURLWithPath: outputPath))
}

private func drawCrosshair(
    inputPath: String,
    outputPath: String,
    targetX: Int,
    targetY: Int,
    labelText: String
) throws {
    guard let image = NSImage(contentsOfFile: inputPath),
          let tiff = image.tiffRepresentation,
          let srcRep = NSBitmapImageRep(data: tiff)
    else {
        throw HelperError.invalidArguments("Failed to load image at \(inputPath)")
    }

    let w = srcRep.pixelsWide
    let h = srcRep.pixelsHigh
    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: w,
        pixelsHigh: h,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    ) else {
        throw HelperError.eventCreationFailed("Failed to allocate bitmap context")
    }
    rep.size = NSSize(width: w, height: h)

    NSGraphicsContext.saveGraphicsState()
    guard let ctx = NSGraphicsContext(bitmapImageRep: rep) else {
        NSGraphicsContext.restoreGraphicsState()
        throw HelperError.eventCreationFailed("Failed to create NSGraphicsContext")
    }
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext
    if let cgImg = srcRep.cgImage {
        cg.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
    }

    cg.saveGState()
    cg.translateBy(x: 0, y: CGFloat(h))
    cg.scaleBy(x: 1, y: -1)

    let cx = CGFloat(targetX)
    let cy = CGFloat(targetY)
    cg.setStrokeColor(NSColor(calibratedRed: 1.0, green: 0.2, blue: 0.25, alpha: 0.95).cgColor)
    cg.setLineWidth(2.5)
    cg.addEllipse(in: CGRect(x: cx - 14, y: cy - 14, width: 28, height: 28))
    cg.strokePath()

    cg.move(to: CGPoint(x: cx - 24, y: cy))
    cg.addLine(to: CGPoint(x: cx + 24, y: cy))
    cg.move(to: CGPoint(x: cx, y: cy - 24))
    cg.addLine(to: CGPoint(x: cx, y: cy + 24))
    cg.strokePath()

    cg.setFillColor(NSColor(calibratedRed: 0.1, green: 0.95, blue: 0.9, alpha: 0.95).cgColor)
    cg.fillEllipse(in: CGRect(x: cx - 3.5, y: cy - 3.5, width: 7, height: 7))
    cg.restoreGState()

    let caption = labelText.isEmpty
        ? "(\(targetX), \(targetY))"
        : "\(labelText) (\(targetX), \(targetY))"
    let attrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .bold),
        .foregroundColor: NSColor.white,
        .backgroundColor: NSColor(calibratedRed: 0.85, green: 0.1, blue: 0.18, alpha: 0.90),
    ]
    let textX = min(CGFloat(max(8, targetX + 18)), CGFloat(max(8, w - 240)))
    let textY = max(8.0, min(CGFloat(h - 24), CGFloat(h - targetY) + 12.0))
    NSString(string: " \(caption) ").draw(at: NSPoint(x: textX, y: textY), withAttributes: attrs)

    NSGraphicsContext.restoreGraphicsState()

    guard let jpgData = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.88]) else {
        throw HelperError.eventCreationFailed("Failed to encode replay JPEG")
    }
    try jpgData.write(to: URL(fileURLWithPath: outputPath))
}

private func recognizeTextJson(imagePath: String) throws -> String {
    let url = URL(fileURLWithPath: imagePath)
    guard
        let img = NSImage(contentsOf: url),
        let tiff = img.tiffRepresentation,
        let rep = NSBitmapImageRep(data: tiff),
        let cgImg = rep.cgImage
    else {
        throw HelperError.invalidArguments("Could not read image at \(imagePath)")
    }
    var observations: [VNRecognizedTextObservation] = []
    var reqError: Error?
    let request = VNRecognizeTextRequest { req, err in
        if let err = err {
            reqError = err
            return
        }
        observations = (req.results as? [VNRecognizedTextObservation]) ?? []
    }
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    try handler.perform([request])
    if let err = reqError {
        throw err
    }

    var items: [[String: Any]] = []
    for obs in observations {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { continue }
        let box = obs.boundingBox
        let cxNorm = Int((box.origin.x + box.size.width / 2.0) * 1000.0)
        let cyNorm = Int((1.0 - (box.origin.y + box.size.height / 2.0)) * 1000.0)
        let wNorm = max(1, Int(box.size.width * 1000.0))
        let hNorm = max(1, Int(box.size.height * 1000.0))
        items.append([
            "text": text,
            "x_norm": max(0, min(1000, cxNorm)),
            "y_norm": max(0, min(1000, cyNorm)),
            "w_norm": min(1000, wNorm),
            "h_norm": min(1000, hNorm),
        ])
    }
    items.sort { lhs, rhs in
        let ly = lhs["y_norm"] as? Int ?? 0
        let ry = rhs["y_norm"] as? Int ?? 0
        if abs(ly - ry) > 12 { return ly < ry }
        let lx = lhs["x_norm"] as? Int ?? 0
        let rx = rhs["x_norm"] as? Int ?? 0
        return lx < rx
    }
    let jsonData = try JSONSerialization.data(withJSONObject: items, options: [])
    return String(data: jsonData, encoding: .utf8) ?? "[]"
}

@available(macOS 12.3, *)
private final class LiveStreamCapturer: NSObject, SCStreamOutput {
    private let lock = NSLock()
    private var latestImage: CGImage?
    private var stream: SCStream?
    private let queue = DispatchQueue(label: "ugsot.scstream.frames", qos: .userInteractive)
    private var activeWindowID: CGWindowID = 0

    func start(windowID: CGWindowID, maxDim: Int = 1024) throws {
        if stream != nil && activeWindowID == windowID {
            return
        }
        stop()

        let sem = DispatchSemaphore(value: 0)
        var targetWindow: SCWindow?
        var fetchErr: Error?
        SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) { content, err in
            if let err = err {
                fetchErr = err
            } else if let content = content {
                targetWindow = content.windows.first(where: { $0.windowID == windowID })
            }
            sem.signal()
        }
        sem.wait()
        if let err = fetchErr {
            throw err
        }
        guard let win = targetWindow else {
            throw HelperError.invalidArguments("SCWindow not found for wid \(windowID)")
        }

        let filter = SCContentFilter(desktopIndependentWindow: win)
        let config = SCStreamConfiguration()
        let w = max(1, Int(win.frame.width))
        let h = max(1, Int(win.frame.height))
        let scale = min(1.0, Double(maxDim) / Double(max(w, h)))
        config.width = max(1, Int(Double(w) * scale))
        config.height = max(1, Int(Double(h) * scale))
        config.minimumFrameInterval = CMTime(value: 1, timescale: 12)
        config.queueDepth = 2
        config.showsCursor = false

        let newStream = SCStream(filter: filter, configuration: config, delegate: nil)
        try newStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)

        let startSem = DispatchSemaphore(value: 0)
        var startErr: Error?
        newStream.startCapture { err in
            startErr = err
            startSem.signal()
        }
        startSem.wait()
        if let err = startErr {
            throw err
        }
        stream = newStream
        activeWindowID = windowID
    }

    func stop() {
        guard let s = stream else { return }
        stream = nil
        activeWindowID = 0
        let sem = DispatchSemaphore(value: 0)
        s.stopCapture { _ in sem.signal() }
        _ = sem.wait(timeout: .now() + 0.5)
        lock.lock()
        latestImage = nil
        lock.unlock()
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, let imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ciImage = CIImage(cvImageBuffer: imageBuffer)
        let ctx = CIContext(options: nil)
        guard let cg = ctx.createCGImage(ciImage, from: ciImage.extent) else { return }
        lock.lock()
        latestImage = cg
        lock.unlock()
    }

    func writeLatestJpeg(to outputPath: String, quality: Double = 0.75) -> (Int, Int)? {
        lock.lock()
        let cg = latestImage
        lock.unlock()
        guard let cgImg = cg else { return nil }
        let rep = NSBitmapImageRep(cgImage: cgImg)
        guard let data = rep.representation(using: .jpeg, properties: [.compressionFactor: quality]) else {
            return nil
        }
        do {
            try data.write(to: URL(fileURLWithPath: outputPath))
            return (cgImg.width, cgImg.height)
        } catch {
            return nil
        }
    }
}

@available(macOS 12.3, *)
private let sharedLiveCapturer = LiveStreamCapturer()

private func activateRunningApp(named rawName: String) -> Bool {
    let target = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
        .replacingOccurrences(of: ".app", with: "")
    for app in NSWorkspace.shared.runningApplications {
        let local = (app.localizedName ?? "").lowercased()
        let bundleName = (app.bundleURL?.deletingPathExtension().lastPathComponent ?? "").lowercased()
        if local == target || bundleName == target {
            if #available(macOS 14.0, *) {
                return app.activate(options: [])
            } else {
                return app.activate(options: [.activateIgnoringOtherApps])
            }
        }
    }
    return false
}

private func moveCursor(to point: CGPoint, source: CGEventSource) {
    CGAssociateMouseAndMouseCursorPosition(boolean_t(1))
    CGWarpMouseCursorPosition(point)
    if let moveEvent = CGEvent(
        mouseEventSource: source,
        mouseType: .mouseMoved,
        mouseCursorPosition: point,
        mouseButton: .left
    ) {
        moveEvent.flags = []
        moveEvent.post(tap: .cghidEventTap)
    }
    usleep(12_000)
}

private func performClick(x: Double, y: Double) throws {
    let source = try createSource()
    let point = CGPoint(x: x, y: y)
    moveCursor(to: point, source: source)

    guard
        let down = CGEvent(
            mouseEventSource: source,
            mouseType: .leftMouseDown,
            mouseCursorPosition: point,
            mouseButton: .left
        ),
        let up = CGEvent(
            mouseEventSource: source,
            mouseType: .leftMouseUp,
            mouseCursorPosition: point,
            mouseButton: .left
        )
    else {
        throw HelperError.eventCreationFailed("Failed to create mouse click events")
    }

    down.flags = []
    up.flags = []
    down.setIntegerValueField(.mouseEventClickState, value: 1)
    up.setIntegerValueField(.mouseEventClickState, value: 1)
    usleep(23_000)
    down.post(tap: .cghidEventTap)
    usleep(60_000)
    up.post(tap: .cghidEventTap)
    usleep(50_000)
}

private func performScroll(x: Double, y: Double, dy: Int32) throws {
    let source = try createSource()
    let point = CGPoint(x: x, y: y)
    moveCursor(to: point, source: source)

    guard let scrollEvent = CGEvent(
        scrollWheelEvent2Source: source,
        units: .line,
        wheelCount: 1,
        wheel1: dy,
        wheel2: 0,
        wheel3: 0
    ) else {
        throw HelperError.eventCreationFailed("Failed to create scroll wheel event")
    }

    scrollEvent.flags = []
    scrollEvent.post(tap: .cghidEventTap)
}

private func postKey(keyCode: CGKeyCode, flags: CGEventFlags = []) throws {
    let source = try createSource()
    guard
        let keyDown = CGEvent(keyboardEventSource: source, virtualKey: keyCode, keyDown: true),
        let keyUp = CGEvent(keyboardEventSource: source, virtualKey: keyCode, keyDown: false)
    else {
        throw HelperError.eventCreationFailed("Failed to create keyboard event for keyCode \(keyCode)")
    }

    keyDown.flags = flags
    keyUp.flags = flags
    keyDown.post(tap: .cghidEventTap)
    usleep(10_000)
    keyUp.post(tap: .cghidEventTap)
}

private func releaseModifiers() {
    guard let source = CGEventSource(stateID: .hidSystemState) else { return }
    let modifierKeyCodes: [CGKeyCode] = [
        55, // Left Command
        54, // Right Command
        56, // Left Shift
        60, // Right Shift
        58, // Left Option
        61, // Right Option
        59, // Left Control
        62, // Right Control
    ]
    for code in modifierKeyCodes {
        if let up = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: false) {
            up.flags = []
            up.post(tap: .cghidEventTap)
        }
    }
}

private func performNamedKey(_ rawKey: String) throws {
    switch rawKey.lowercased() {
    case "return", "enter":
        try postKey(keyCode: 36)
    case "tab":
        try postKey(keyCode: 48)
    case "esc", "escape":
        try postKey(keyCode: 53)
    case "selectall":
        try postKey(keyCode: 0, flags: .maskCommand)
    case "backspace", "delete":
        try postKey(keyCode: 51)
    default:
        throw HelperError.invalidArguments(
            "Unsupported key '\(rawKey)'. Expected one of: return, tab, esc, selectall, backspace"
        )
    }
}

private func runStdioLoop() {
    let worker = DispatchQueue(label: "ugsot.ui_helper.stdio")
    worker.async {
        while let rawLine = readLine(strippingNewline: true) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }

            let parts = line.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: true)
            let cmd = String(parts[0])
            let rest = parts.count > 1 ? String(parts[1]) : ""

            do {
                switch cmd {
                case "ping":
                    print("PONG")
                case "quit", "exit":
                    releaseModifiers()
                    print("BYE")
                    fflush(stdout)
                    exit(0)
                case "release-modifiers":
                    releaseModifiers()
                    print("OK")
                case "frontmost", "frontmost-app":
                    print("OK\t\(currentFrontmostAppName())")
                case "mouse-pos":
                    let loc = try currentMousePos()
                    print(String(format: "OK\t%.1f,%.1f", loc.x, loc.y))
                case "status":
                    let loc = try currentMousePos()
                    let app = currentFrontmostAppName()
                    print(String(format: "OK\t%@\t%.1f,%.1f", app, loc.x, loc.y))
                case "screen-size":
                    let (w, h) = logicalScreenSize()
                    print("OK\t\(w),\(h)")
                case "window-info":
                    if let info = findMainWindowInfo(forApp: rest) {
                        print("OK\t\(info.0),\(info.1),\(info.2),\(info.3),\(info.4)")
                    } else {
                        print("ERR\tWindow not found: \(rest)")
                    }
                case "activate":
                    let ok = DispatchQueue.main.sync {
                        activateRunningApp(named: rest)
                    }
                    if ok {
                        print("OK")
                    } else {
                        print("ERR\tApp not running: \(rest)")
                    }
                case "click":
                    let coords = rest.split(separator: " ", omittingEmptySubsequences: true)
                    guard coords.count == 2, let x = Double(coords[0]), let y = Double(coords[1]) else {
                        print("ERR\tUsage: click <x> <y>")
                        break
                    }
                    try performClick(x: x, y: y)
                    print("OK")
                case "scroll":
                    let coords = rest.split(separator: " ", omittingEmptySubsequences: true)
                    guard coords.count == 3,
                          let x = Double(coords[0]),
                          let y = Double(coords[1]),
                          let dy = Int32(coords[2])
                    else {
                        print("ERR\tUsage: scroll <x> <y> <dy>")
                        break
                    }
                    try performScroll(x: x, y: y, dy: dy)
                    print("OK")
                case "paste":
                    try postKey(keyCode: 9, flags: .maskCommand)
                    print("OK")
                case "key":
                    try performNamedKey(rest)
                    print("OK")
                case "ocr":
                    if rest.isEmpty {
                        print("ERR\tUsage: ocr <imagePath>")
                    } else {
                        print("OK\t" + (try recognizeTextJson(imagePath: rest)))
                    }
                case "stream-start":
                    if #available(macOS 12.3, *) {
                        let parts = rest.split(separator: " ", omittingEmptySubsequences: true)
                        guard let wid = UInt32(parts.first ?? "") else {
                            print("ERR\tUsage: stream-start <wid> [maxDim]")
                            break
                        }
                        let maxDim = parts.count > 1 ? (Int(parts[1]) ?? 1024) : 1024
                        try sharedLiveCapturer.start(windowID: CGWindowID(wid), maxDim: maxDim)
                        print("OK")
                    } else {
                        print("ERR\tScreenCaptureKit requires macOS 12.3+")
                    }
                case "stream-frame":
                    if #available(macOS 12.3, *) {
                        let parts = rest.split(separator: " ", omittingEmptySubsequences: true)
                        guard let outPath = parts.first else {
                            print("ERR\tUsage: stream-frame <outputPath> [quality]")
                            break
                        }
                        let q = parts.count > 1 ? (Double(parts[1]) ?? 0.75) : 0.75
                        if let dims = sharedLiveCapturer.writeLatestJpeg(to: String(outPath), quality: q) {
                            print("OK\t\(dims.0),\(dims.1)")
                        } else {
                            print("ERR\tNo frame buffered yet")
                        }
                    } else {
                        print("ERR\tScreenCaptureKit requires macOS 12.3+")
                    }
                case "stream-stop":
                    if #available(macOS 12.3, *) {
                        sharedLiveCapturer.stop()
                    }
                    print("OK")
                default:
                    print("ERR\tUnknown command: \(cmd)")
                }
            } catch {
                print("ERR\t\(error)")
            }
            fflush(stdout)
        }
        releaseModifiers()
        exit(0)
    }

    // Keep the main RunLoop alive as a background-only helper so NSWorkspace updates live
    // without stealing focus or appearing in the Dock.
    signal(SIGINT) { _ in
        releaseModifiers()
        exit(0)
    }
    signal(SIGTERM) { _ in
        releaseModifiers()
        exit(0)
    }
    let app = NSApplication.shared
    app.setActivationPolicy(.prohibited)
    RunLoop.main.run()
}

private func run() throws -> Int32 {
    let args = Array(CommandLine.arguments.dropFirst())
    guard let command = args.first else {
        printHelp()
        return 2
    }

    switch command {
    case "--help", "-h", "help":
        printHelp()
        return 0

    case "ax-check":
        let shouldPrompt = args.dropFirst().contains("--prompt")
        let trusted: Bool
        if shouldPrompt {
            let options = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
            trusted = AXIsProcessTrustedWithOptions(options)
        } else {
            trusted = AXIsProcessTrusted()
        }
        if trusted {
            print("AXIsProcessTrusted=true")
            return 0
        } else {
            fputs("AXIsProcessTrusted=false (Grant Accessibility permission to your terminal/IDE app in System Settings > Privacy & Security > Accessibility)\n", stderr)
            return 1
        }

    case "screen-check":
        let allowed = CGPreflightScreenCaptureAccess()
        if allowed {
            print("CGPreflightScreenCaptureAccess=true")
            return 0
        } else {
            fputs("CGPreflightScreenCaptureAccess=false (Grant Screen Recording permission in System Settings > Privacy & Security > Screen Recording)\n", stderr)
            return 1
        }

    case "screen-size":
        let (w, h) = logicalScreenSize()
        print("\(w),\(h)")
        return 0

    case "window-info":
        guard args.count >= 2 else {
            throw HelperError.invalidArguments("Usage: ui_helper window-info <AppName>")
        }
        let appName = args.dropFirst().joined(separator: " ")
        if let info = findMainWindowInfo(forApp: appName) {
            print("\(info.0),\(info.1),\(info.2),\(info.3),\(info.4)")
            return 0
        }
        return 1

    case "annotate-grid":
        guard args.count == 3 else {
            throw HelperError.invalidArguments("Usage: ui_helper annotate-grid <inputPath> <outputPath>")
        }
        try annotateGrid(inputPath: args[1], outputPath: args[2])
        return 0

    case "draw-crosshair":
        guard args.count >= 5, let x = Int(args[3]), let y = Int(args[4]) else {
            throw HelperError.invalidArguments(
                "Usage: ui_helper draw-crosshair <inputPath> <outputPath> <x> <y> [label]"
            )
        }
        let label = args.count > 5 ? args[5...].joined(separator: " ") : ""
        try drawCrosshair(
            inputPath: args[1],
            outputPath: args[2],
            targetX: x,
            targetY: y,
            labelText: label
        )
        return 0

    case "ocr":
        guard args.count == 2 else {
            throw HelperError.invalidArguments("Usage: ui_helper ocr <inputPath>")
        }
        print(try recognizeTextJson(imagePath: args[1]))
        return 0

    case "frontmost-app":
        print(currentFrontmostAppName())
        return 0

    case "activate":
        guard args.count >= 2 else {
            throw HelperError.invalidArguments("Usage: ui_helper activate <AppName>")
        }
        let appName = args.dropFirst().joined(separator: " ")
        return activateRunningApp(named: appName) ? 0 : 1

    case "mouse-pos":
        let loc = try currentMousePos()
        print(String(format: "%.1f,%.1f", loc.x, loc.y))
        return 0

    case "click":
        guard args.count == 3, let x = Double(args[1]), let y = Double(args[2]) else {
            throw HelperError.invalidArguments("Usage: ui_helper click <x> <y>")
        }
        try performClick(x: x, y: y)
        return 0

    case "scroll":
        guard args.count == 4, let x = Double(args[1]), let y = Double(args[2]), let dy = Int32(args[3]) else {
            throw HelperError.invalidArguments("Usage: ui_helper scroll <x> <y> <dy>")
        }
        try performScroll(x: x, y: y, dy: dy)
        return 0

    case "paste":
        guard args.count == 1 else {
            throw HelperError.invalidArguments("Usage: ui_helper paste")
        }
        try postKey(keyCode: 9, flags: .maskCommand)
        return 0

    case "key":
        guard args.count == 2 else {
            throw HelperError.invalidArguments("Usage: ui_helper key <return|tab|esc|selectall|backspace>")
        }
        try performNamedKey(args[1])
        return 0

    case "release-modifiers":
        releaseModifiers()
        return 0

    case "stdio":
        runStdioLoop()
        return 0

    default:
        throw HelperError.invalidArguments("Unknown subcommand '\(command)'. Run 'ui_helper --help' for usage.")
    }
}

do {
    let code = try run()
    exit(code)
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(2)
}
