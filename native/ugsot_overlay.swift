import AppKit
import Foundation

@MainActor
final class OverlayPanelController {
    private let panel: NSPanel
    private let statusDot: NSView
    private let stateLabel: NSTextField
    private let detailLabel: NSTextField
    private let pauseButton: NSButton
    private var isPaused = false

    init() {
        let width: CGFloat = 330
        let height: CGFloat = 68
        let screenFrame = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1280, height: 800)
        let originX = screenFrame.maxX - width - 16
        let originY = screenFrame.minY + 16

        panel = NSPanel(
            contentRect: NSRect(x: originX, y: originY, width: width, height: height),
            styleMask: [.nonactivatingPanel, .borderless],
            backing: .buffered,
            defer: false
        )
        panel.level = .floating
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isMovableByWindowBackground = true
        panel.collectionBehavior = [.canJoinAllSpaces, .transient, .ignoresCycle]

        let visual = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        visual.material = .hudWindow
        visual.blendingMode = .behindWindow
        visual.state = .active
        visual.wantsLayer = true
        visual.layer?.cornerRadius = 14
        visual.layer?.borderWidth = 1
        visual.layer?.borderColor = NSColor(white: 1.0, alpha: 0.14).cgColor

        statusDot = NSView(frame: NSRect(x: 14, y: 40, width: 10, height: 10))
        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 5
        statusDot.layer?.backgroundColor = NSColor.systemGreen.cgColor

        stateLabel = NSTextField(labelWithString: "Idle")
        stateLabel.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        stateLabel.textColor = .labelColor
        stateLabel.frame = NSRect(x: 30, y: 36, width: 185, height: 18)

        detailLabel = NSTextField(labelWithString: "Ready")
        detailLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        detailLabel.textColor = .secondaryLabelColor
        detailLabel.lineBreakMode = .byTruncatingTail
        detailLabel.frame = NSRect(x: 14, y: 12, width: 205, height: 16)

        pauseButton = NSButton(frame: NSRect(x: 222, y: 20, width: 50, height: 28))
        pauseButton.title = "Pause"
        pauseButton.bezelStyle = .rounded
        pauseButton.font = NSFont.systemFont(ofSize: 11, weight: .medium)

        let stopButton = NSButton(frame: NSRect(x: 274, y: 20, width: 46, height: 28))
        stopButton.title = "Stop"
        stopButton.bezelStyle = .rounded
        stopButton.contentTintColor = .systemRed
        stopButton.font = NSFont.systemFont(ofSize: 11, weight: .semibold)

        visual.addSubview(statusDot)
        visual.addSubview(stateLabel)
        visual.addSubview(detailLabel)
        visual.addSubview(pauseButton)
        visual.addSubview(stopButton)
        panel.contentView = visual

        pauseButton.target = self
        pauseButton.action = #selector(handlePause)
        stopButton.target = self
        stopButton.action = #selector(handleStop)
    }

    func show() {
        panel.orderFrontRegardless()
    }

    func update(state: String, detail: String) {
        stateLabel.stringValue = state
        detailLabel.stringValue = detail
        let lower = state.lowercased()
        let color: NSColor
        if lower.contains("stop") {
            color = .systemRed
        } else if lower.contains("wait") || lower.contains("pause") {
            color = .systemOrange
        } else if lower.contains("act") {
            color = .systemBlue
        } else if lower.contains("observ") {
            color = .systemTeal
        } else {
            color = .systemGreen
        }
        statusDot.layer?.backgroundColor = color.cgColor
    }

    @objc private func handlePause() {
        isPaused.toggle()
        pauseButton.title = isPaused ? "Resume" : "Pause"
        print(isPaused ? "CMD\tPAUSE" : "CMD\tRESUME")
        fflush(stdout)
    }

    @objc private func handleStop() {
        print("CMD\tSTOP")
        fflush(stdout)
    }
}

@MainActor
private func startOverlay() {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let controller = OverlayPanelController()
    controller.show()

    let reader = DispatchQueue(label: "ugsot.overlay.stdin")
    reader.async {
        while let rawLine = readLine(strippingNewline: true) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            if line == "quit" || line == "exit" {
                DispatchQueue.main.async {
                    NSApp.terminate(nil)
                }
                return
            }
            let parts = line.split(separator: "\t", maxSplits: 2, omittingEmptySubsequences: false)
            if parts.first == "status" {
                let state = parts.count > 1 ? String(parts[1]) : "Idle"
                let detail = parts.count > 2 ? String(parts[2]) : ""
                DispatchQueue.main.async {
                    controller.update(state: state, detail: detail)
                }
            }
        }
        DispatchQueue.main.async {
            NSApp.terminate(nil)
        }
    }

    app.run()
}

if CommandLine.arguments.contains("--help") || CommandLine.arguments.contains("-h") {
    print("ugsot_overlay - Non-activating floating macOS status HUD (reads stdin lines)")
    exit(0)
}

MainActor.assumeIsolated {
    startOverlay()
}
