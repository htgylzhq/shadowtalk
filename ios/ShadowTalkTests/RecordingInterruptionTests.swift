import AVFoundation
import XCTest
@testable import ShadowTalk

final class RecordingInterruptionTests: XCTestCase {
    func testOnlyTheStartOfAnInterruptionCounts() {
        func notification(_ type: AVAudioSession.InterruptionType) -> Notification {
            Notification(name: AVAudioSession.interruptionNotification,
                         userInfo: [AVAudioSessionInterruptionTypeKey: type.rawValue])
        }
        XCTAssertTrue(notification(.began).startsAudioInterruption)
        XCTAssertFalse(notification(.ended).startsAudioInterruption)
    }

    func testOnlyLosingTheMicrophoneInUseCounts() {
        func removes(_ reason: AVAudioSession.RouteChangeReason, previous: String, connected: [String]) -> Bool {
            Notification(name: AVAudioSession.routeChangeNotification, userInfo: [
                AVAudioSessionRouteChangeReasonKey: reason.rawValue,
                AVAudioSessionRouteChangePreviousRouteKey: Route(previous),
            ]).removesAudioInput(stillConnected: connected)
        }
        XCTAssertTrue(removes(.oldDeviceUnavailable, previous: "headset", connected: ["built-in"]))
        XCTAssertTrue(removes(.oldDeviceUnavailable, previous: "headset", connected: []))
        // Headphones without a microphone were unplugged.
        XCTAssertFalse(removes(.oldDeviceUnavailable, previous: "built-in", connected: ["built-in"]))
        XCTAssertFalse(removes(.newDeviceAvailable, previous: "built-in", connected: ["headset"]))
        XCTAssertFalse(removes(.override, previous: "built-in", connected: ["built-in"]))
    }

    @MainActor
    func testInterruptionStopsRecordingWithoutAScore() async throws {
        guard AVAudioApplication.shared.recordPermission == .granted else {
            throw XCTSkip("Allow the microphone for ShadowTalk to run this test.")
        }
        let recorder = RecorderViewModel()
        await recorder.start()
        XCTAssertTrue(recorder.phase.isRecording)

        post(.ended)
        try await Task.sleep(for: .milliseconds(200))
        XCTAssertTrue(recorder.phase.isRecording)

        post(.began)
        try await Task.sleep(for: .milliseconds(200))
        XCTAssertEqual(recorder.phase, .idle)
        XCTAssertEqual(recorder.error, "Recording was interrupted. Try again.")
        XCTAssertNil(recorder.report)
    }

    private func post(_ type: AVAudioSession.InterruptionType) {
        NotificationCenter.default.post(
            name: AVAudioSession.interruptionNotification, object: nil,
            userInfo: [AVAudioSessionInterruptionTypeKey: type.rawValue]
        )
    }
}

private final class Route: AVAudioSessionRouteDescription {
    private let port: Port
    init(_ uid: String) { port = Port(uid) }
    override var inputs: [AVAudioSessionPortDescription] { [port] }
}

private final class Port: AVAudioSessionPortDescription {
    private let id: String
    init(_ uid: String) { id = uid }
    override var uid: String { id }
}
