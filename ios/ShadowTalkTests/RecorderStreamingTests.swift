import AVFoundation
import Network
import XCTest
@testable import ShadowTalk

final class RecorderStreamingTests: XCTestCase {
    private var server: FakeServer?

    override func tearDown() {
        server?.stop()
        unsetenv("SHADOWTALK_BACKEND_URL")
    }

    func testStoppingSendsTheLastPartialFrame() async throws {
        let format = try XCTUnwrap(AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true
        ))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480))
        buffer.frameLength = 480
        let stream = AsyncStream.makeStream(of: AlignSocket.Frame.self)
        let encoder = try XCTUnwrap(PCMFrameEncoder(inputFormat: format, continuation: stream.continuation))

        encoder.encode(buffer)
        encoder.flush()
        encoder.flush()
        stream.continuation.finish()

        var sizes: [Int] = []
        for await case .audio(let data) in stream.stream { sizes.append(data.count) }
        XCTAssertEqual(sizes, [640, 320])
    }

    @MainActor
    func testServerThatNeverAnswersFallsBackToTheSample() async throws {
        let recorder = try await startRecorder(server: [], connectTimeout: .seconds(1))
        try await wait { recorder.phase == .recordingOffline }
        recorder.stop()
        XCTAssertEqual(recorder.report?.source, .offlineSample)
    }

    @MainActor
    func testScoreThatNeverArrivesTimesOut() async throws {
        let recorder = try await startRecorder(server: [.ready], scoreTimeout: .seconds(1))
        // Let "ready" arrive, so the connection timeout no longer applies.
        try await Task.sleep(for: .seconds(1))
        recorder.stop()
        XCTAssertEqual(recorder.phase, .scoring)
        try await wait { recorder.phase == .idle }
        XCTAssertEqual(recorder.error, "The scoring server took too long to respond. Try again.")
        XCTAssertNil(recorder.report)
    }

    @MainActor
    func testLosingTheConnectionEndsTheRecording() async throws {
        let recorder = try await startRecorder(server: [.ready, .disconnect])
        try await wait { recorder.phase == .idle }
        XCTAssertEqual(recorder.error, "The connection to the scoring server was lost. Record again.")
        XCTAssertNil(recorder.report)
    }

    @MainActor
    private func startRecorder(
        server steps: [FakeServer.Step], connectTimeout: Duration = .seconds(8), scoreTimeout: Duration = .seconds(30)
    ) async throws -> RecorderViewModel {
        guard AVAudioApplication.shared.recordPermission == .granted else {
            throw XCTSkip("Allow the microphone for ShadowTalk to run this test.")
        }
        let server = try FakeServer(steps: steps)
        self.server = server
        setenv("SHADOWTALK_BACKEND_URL", "http://127.0.0.1:\(try await server.start())", 1)
        let recorder = RecorderViewModel(connectTimeout: connectTimeout, scoreTimeout: scoreTimeout)
        await recorder.start()
        XCTAssertEqual(recorder.phase, .recording)
        return recorder
    }

    @MainActor
    private func wait(until condition: () -> Bool) async throws {
        for _ in 0..<50 where !condition() { try await Task.sleep(for: .milliseconds(100)) }
        XCTAssertTrue(condition())
    }
}

/// A WebSocket server that accepts a connection, runs its steps, and then stays silent.
private final class FakeServer: @unchecked Sendable {
    enum Step { case ready, disconnect }

    private let listener: NWListener
    private let steps: [Step]
    private var connection: NWConnection?

    init(steps: [Step]) throws {
        let parameters = NWParameters.tcp
        parameters.defaultProtocolStack.applicationProtocols.insert(NWProtocolWebSocket.Options(), at: 0)
        parameters.requiredInterfaceType = .loopback
        listener = try NWListener(using: parameters)
        self.steps = steps
    }

    func start() async throws -> UInt16 {
        listener.newConnectionHandler = { [self] connection in
            self.connection = connection
            connection.stateUpdateHandler = { [self] state in
                if case .ready = state { run(steps[...], on: connection) }
            }
            connection.start(queue: .main)
        }
        return await withCheckedContinuation { started in
            listener.stateUpdateHandler = { [listener] state in
                if case .ready = state { started.resume(returning: listener.port!.rawValue) }
            }
            listener.start(queue: .main)
        }
    }

    func stop() {
        connection?.forceCancel()
        listener.cancel()
    }

    private func run(_ steps: ArraySlice<Step>, on connection: NWConnection) {
        switch steps.first {
        case .ready:
            let context = NWConnection.ContentContext(
                identifier: "ready", metadata: [NWProtocolWebSocket.Metadata(opcode: .text)]
            )
            connection.send(
                content: Data(#"{"type":"ready"}"#.utf8), contentContext: context,
                completion: .contentProcessed { [self] _ in run(steps.dropFirst(), on: connection) }
            )
        case .disconnect:
            // Leave the app time to handle "ready" first.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { connection.forceCancel() }
        case nil: break
        }
    }
}
