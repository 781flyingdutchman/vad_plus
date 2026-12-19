import Foundation
import AVFoundation
import CoreML

// MARK: - VAD Configuration (matching C struct)

struct VADConfigInternal {
    var positiveSpeechThreshold: Float = 0.5
    var negativeSpeechThreshold: Float = 0.35
    var preSpeechPadFrames: Int32 = 3
    var redemptionFrames: Int32 = 24
    var minSpeechFrames: Int32 = 9
    var sampleRate: Int32 = 16000
    var frameSamples: Int32 = 512
    var endSpeechPadFrames: Int32 = 3
    var isDebug: Bool = false
    
    var contextSize: Int {
        return sampleRate == 16000 ? 64 : 32
    }
}

// MARK: - VAD Event Types

enum VADEventTypeInternal: Int32 {
    case initialized = 0
    case speechStart = 1
    case speechEnd = 2
    case frameProcessed = 3
    case realSpeechStart = 4
    case misfire = 5
    case error = 6
    case stopped = 7
}

// MARK: - VAD Handle Class

class VADHandleInternal {
    var mlModel: MLModel?
    var inputArray: MLMultiArray?
    var stateArray: MLMultiArray?
    
    var config = VADConfigInternal()
    
    // VAD state for v6 model (2 * 1 * 128 = 256 floats)
    var state: [Float] = []
    let hiddenSize = 128
    let numLayers = 2
    
    // Context buffer for v6
    var contextBuffer: [Float] = []
    
    // Speech detection state
    var isSpeaking = false
    var speechFrameCount = 0
    var silenceFrameCount = 0
    var speechBuffer: [Float] = []
    var preSpeechBuffer: [[Float]] = []
    var hasEmittedRealStart = false
    // speechBuffer size at the last non-silence frame — endSpeechPadFrames
    // of padding is kept after this point when a segment is emitted
    var samplesAtLastVoice = 0

    // Audio buffer for accumulating samples
    var audioBuffer: [Float] = []

    // Audio engine for microphone capture
    var audioEngine: AVAudioEngine?
    var audioConverter: AVAudioConverter?
    var outputFormat: AVAudioFormat?
    var isAudioSessionConfigured = false
    
    // Callback - using UnsafeRawPointer for C compatibility (Swift structs aren't directly C-representable)
    // All callback operations are serialized through callbackQueue to prevent race conditions
    // with NativeCallable.listener which can crash if called after being closed.
    private var _callback: (@convention(c) (UnsafeRawPointer?, UnsafeMutableRawPointer?) -> Void)?
    private var _userData: UnsafeMutableRawPointer?
    private var _callbackValid: Bool = false
    
    // Serial queue for all callback operations - ensures callback is never called after invalidation
    private let callbackQueue = DispatchQueue(label: "dev.miracle.vadplus.callback", qos: .userInteractive)
    
    // Thread-safe callback accessors using the serial queue
    var callback: (@convention(c) (UnsafeRawPointer?, UnsafeMutableRawPointer?) -> Void)? {
        get {
            return callbackQueue.sync {
                return _callbackValid ? _callback : nil
            }
        }
        set {
            callbackQueue.sync {
                _callback = newValue
                _callbackValid = newValue != nil
            }
        }
    }
    
    var userData: UnsafeMutableRawPointer? {
        get {
            return callbackQueue.sync {
                return _userData
            }
        }
        set {
            callbackQueue.sync {
                _userData = newValue
            }
        }
    }
    
    /// Invalidates the callback to prevent it from being invoked.
    /// This MUST be called before stopping the audio engine to prevent
    /// race conditions during hot reload.
    /// Uses sync dispatch to ensure all pending callback invocations complete first.
    func invalidateCallback() {
        callbackQueue.sync {
            _callbackValid = false
            _callback = nil
            _userData = nil
        }
    }
    
    // Lock protecting mutable VAD & error state across the audio tap thread and FFI control calls.
    // Note: never hold stateLock across audioEngine.removeTap / stop() to avoid CoreAudio deadlocks.
    private let stateLock = NSRecursiveLock()

    // Last error & owned C string for stable vad_get_last_error pointers
    var lastError: String = "" {
        didSet {
            stateLock.lock()
            if let prev = _lastErrorCStr {
                free(prev)
                _lastErrorCStr = nil
            }
            _lastErrorCStr = strdup(lastError)
            stateLock.unlock()
        }
    }
    private var _lastErrorCStr: UnsafeMutablePointer<CChar>?

    // Stored speech end data (for callback)
    var storedSpeechEndPCM16: [Int16] = []
    
    init() {
        resetStates()
    }
    
    func resetStates() {
        stateLock.lock()
        defer { stateLock.unlock() }
        // v6: single state tensor (2, 1, 128) = 256 floats
        state = [Float](repeating: 0, count: numLayers * hiddenSize)
        contextBuffer = [Float](repeating: 0, count: config.contextSize)
        
        isSpeaking = false
        speechFrameCount = 0
        silenceFrameCount = 0
        speechBuffer = []
        preSpeechBuffer = []
        hasEmittedRealStart = false
        samplesAtLastVoice = 0
        audioBuffer = []
    }
    
    func forceEndSpeech() {
        stateLock.lock()
        if isSpeaking && !speechBuffer.isEmpty && speechFrameCount >= Int(config.minSpeechFrames) {
            emitSpeechEnd()
        }
        isSpeaking = false
        speechFrameCount = 0
        silenceFrameCount = 0
        speechBuffer = []
        hasEmittedRealStart = false
        samplesAtLastVoice = 0
        stateLock.unlock()
    }
    
    var currentIsSpeaking: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return isSpeaking
    }
    
    func getLastErrorCString() -> UnsafePointer<CChar>? {
        stateLock.lock()
        defer { stateLock.unlock() }
        if _lastErrorCStr == nil {
            _lastErrorCStr = strdup(lastError)
        }
        return UnsafePointer(_lastErrorCStr)
    }
    
    deinit {
        // Invalidate callback first to prevent any pending audio callbacks
        invalidateCallback()
        stopListening()
        // Clean up cached audio components
        stateLock.lock()
        if let prev = _lastErrorCStr {
            free(prev)
            _lastErrorCStr = nil
        }
        audioEngine = nil
        audioConverter = nil
        outputFormat = nil
        isAudioSessionConfigured = false
        mlModel = nil
        inputArray = nil
        stateArray = nil
        stateLock.unlock()
    }
    
    // MARK: - Model Loading
    
    func initialize(config: VADConfigInternal, modelPath: String?) throws {
        try {
            stateLock.lock()
            defer { stateLock.unlock() }
            self.config = config
            resetStates()
            
            // Validate supported sample rate and frame+context size
            guard config.sampleRate == 16000 || config.sampleRate == 8000 else {
                throw NSError(domain: "VadPlus", code: -1,
                             userInfo: [NSLocalizedDescriptionKey: "Unsupported sample rate \(config.sampleRate) (expected 16000 or 8000)"])
            }
            let inputSize = Int(config.frameSamples) + config.contextSize
            let expectedInputSize = config.sampleRate == 16000 ? 576 : 288
            guard inputSize == expectedInputSize else {
                throw NSError(domain: "VadPlus", code: -1,
                             userInfo: [NSLocalizedDescriptionKey: "Invalid frameSamples+contextSize \(inputSize) for \(config.sampleRate) Hz (expected \(expectedInputSize))"])
            }

            // Find and load Core ML model
            let compiledURL: URL
            if let path = modelPath, !path.isEmpty {
                let rawURL = URL(fileURLWithPath: path)
                if rawURL.pathExtension == "mlmodelc" {
                    compiledURL = rawURL
                } else {
                    compiledURL = try MLModel.compileModel(at: rawURL)
                }
            } else if let bundledURL = findBundledModel(forSampleRate: Int(config.sampleRate)) {
                compiledURL = bundledURL
            } else {
                throw NSError(domain: "VadPlus", code: -1,
                             userInfo: [NSLocalizedDescriptionKey: "Core ML VAD model not found for \(config.sampleRate) Hz"])
            }

            let mlConfig = MLModelConfiguration()
            mlConfig.computeUnits = .cpuOnly
            mlModel = try MLModel(contentsOf: compiledURL, configuration: mlConfig)

            inputArray = try MLMultiArray(shape: [1, NSNumber(value: inputSize)], dataType: .float32)
            stateArray = try MLMultiArray(
                shape: [NSNumber(value: numLayers), 1, NSNumber(value: hiddenSize)],
                dataType: .float32
            )

            if config.isDebug {
                print("VadPlus: Core ML model loaded from \(compiledURL.path)")
            }
            
            // Pre-configure audio session and engine for faster startup
            try preconfigureAudio()
        }()
        
        sendEvent(type: .initialized)
    }
    
    /// Pre-configures audio session and engine during initialization for faster start
    private func preconfigureAudio() throws {
        #if os(iOS)
        if !isAudioSessionConfigured {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(
                .playAndRecord,
                mode: .default,
                options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP, .mixWithOthers]
            )
            // Use smaller buffer for lower latency
            try audioSession.setPreferredIOBufferDuration(0.005) // 5ms instead of 20ms
            try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
            isAudioSessionConfigured = true
            
            if config.isDebug {
                print("VadPlus: Audio session pre-configured")
            }
        }
        #endif
        
        // Pre-create audio engine and format
        if audioEngine == nil {
            audioEngine = AVAudioEngine()
            
            guard let engine = audioEngine else { return }
            
            outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(config.sampleRate),
                channels: 1,
                interleaved: false
            )
            
            let inputNode = engine.inputNode
            let inputFormat = inputNode.outputFormat(forBus: 0)
            
            if let outFmt = outputFormat,
               inputFormat.sampleRate != outFmt.sampleRate || inputFormat.channelCount != 1 {
                audioConverter = AVAudioConverter(from: inputFormat, to: outFmt)
            }
            
            // Pre-prepare the engine (this is expensive)
            engine.prepare()
            
            if config.isDebug {
                print("VadPlus: Audio engine pre-prepared")
            }
        }
    }
    
    private func findBundledModel(forSampleRate sampleRate: Int) -> URL? {
        let modelNames = sampleRate == 16000
            ? ["silero_vad_v6_16k"]
            : ["silero_vad_v6_8k"]
        let ext = "mlmodelc"

        #if SWIFT_PACKAGE
        // Swift Package Manager resource bundle
        for name in modelNames {
            if let url = Bundle.module.url(forResource: name, withExtension: ext) {
                if config.isDebug {
                    print("VadPlus: Found model in package bundle: \(url.path)")
                }
                return url
            }
        }
        #endif

        // Try main bundle
        for name in modelNames {
            if let url = Bundle.main.url(forResource: name, withExtension: ext) {
                if config.isDebug {
                    print("VadPlus: Found model in main bundle: \(url.path)")
                }
                return url
            }
        }

        // Try vad_plus_assets resource bundle (CocoaPods resource_bundles)
        let classBundle = Bundle(for: type(of: self))
        if let resourceBundleURL = classBundle.url(forResource: "vad_plus_assets", withExtension: "bundle"),
           let resourceBundle = Bundle(url: resourceBundleURL) {
            for name in modelNames {
                if let url = resourceBundle.url(forResource: name, withExtension: ext) {
                    if config.isDebug {
                        print("VadPlus: Found model in vad_plus_assets bundle: \(url.path)")
                    }
                    return url
                }
            }
        }

        // Try to find resource bundle in main bundle
        if let resourceBundleURL = Bundle.main.url(forResource: "vad_plus_assets", withExtension: "bundle"),
           let resourceBundle = Bundle(url: resourceBundleURL) {
            for name in modelNames {
                if let url = resourceBundle.url(forResource: name, withExtension: ext) {
                    if config.isDebug {
                        print("VadPlus: Found model in main's vad_plus_assets bundle: \(url.path)")
                    }
                    return url
                }
            }
        }

        // Try plugin bundle (for CocoaPods / dynamic frameworks)
        let pluginBundles = Bundle.allBundles.filter { $0.bundlePath.contains("vad_plus") }
        for bundle in pluginBundles {
            for name in modelNames {
                if let url = bundle.url(forResource: name, withExtension: ext) {
                    if config.isDebug {
                        print("VadPlus: Found model in plugin bundle: \(url.path)")
                    }
                    return url
                }
            }
            if let resourceBundleURL = bundle.url(forResource: "vad_plus_assets", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceBundleURL) {
                for name in modelNames {
                    if let url = resourceBundle.url(forResource: name, withExtension: ext) {
                        if config.isDebug {
                            print("VadPlus: Found model in plugin's resource bundle: \(url.path)")
                        }
                        return url
                    }
                }
            }
        }

        // Try class bundle
        for name in modelNames {
            if let url = classBundle.url(forResource: name, withExtension: ext) {
                if config.isDebug {
                    print("VadPlus: Found model in class bundle: \(url.path)")
                }
                return url
            }
        }

        // Try Frameworks directory (iOS app structure)
        let frameworkPaths = [
            "Frameworks/vad_plus.framework",
            "Frameworks/vad_plus_vad_plus.bundle"
        ]

        for frameworkPath in frameworkPaths {
            for name in modelNames {
                let path = Bundle.main.bundlePath + "/" + frameworkPath + "/" + name + "." + ext
                if FileManager.default.fileExists(atPath: path) {
                    if config.isDebug {
                        print("VadPlus: Found model at framework path: \(path)")
                    }
                    return URL(fileURLWithPath: path)
                }
            }
        }

        if config.isDebug {
            print("VadPlus: Model not found. Main bundle path: \(Bundle.main.bundlePath)")
            print("VadPlus: Class bundle path: \(classBundle.bundlePath)")
            print("VadPlus: All bundles: \(Bundle.allBundles.map { $0.bundlePath })")
        }

        return nil
    }
    
    // MARK: - Audio Capture
    
    func startListening() throws {
        guard mlModel != nil else {
            throw NSError(domain: "VadPlus", code: -2,
                         userInfo: [NSLocalizedDescriptionKey: "VAD not initialized"])
        }
        
        // Ensure audio is pre-configured (if not already done in init)
        #if os(iOS)
        if !isAudioSessionConfigured {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(
                .playAndRecord,
                mode: .default,
                options: [.defaultToSpeaker, .allowBluetooth, .allowBluetoothA2DP, .mixWithOthers]
            )
            try audioSession.setPreferredIOBufferDuration(0.005)
            try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
            isAudioSessionConfigured = true
        }
        #endif
        
        // Create engine if not pre-created
        if audioEngine == nil {
            audioEngine = AVAudioEngine()
        }
        
        guard let engine = audioEngine else {
            throw NSError(domain: "VadPlus", code: -3,
                         userInfo: [NSLocalizedDescriptionKey: "Failed to create audio engine"])
        }
        
        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        
        // Create output format if not pre-created
        if outputFormat == nil {
            outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(config.sampleRate),
                channels: 1,
                interleaved: false
            )
        }
        
        guard let outFmt = outputFormat else {
            throw NSError(domain: "VadPlus", code: -4,
                         userInfo: [NSLocalizedDescriptionKey: "Failed to create audio format"])
        }
        
        // Create converter if not pre-created and needed
        if audioConverter == nil && (inputFormat.sampleRate != outFmt.sampleRate || inputFormat.channelCount != 1) {
            audioConverter = AVAudioConverter(from: inputFormat, to: outFmt)
        }
        
        let converter = audioConverter
        let bufferSize = AVAudioFrameCount(config.frameSamples)
        
        inputNode.installTap(onBus: 0, bufferSize: bufferSize, format: inputFormat) { [weak self] buffer, _ in
            guard let self = self else { return }
            
            // CRITICAL: Check if callback is still valid before processing
            // This prevents crashes during hot reload when the Dart callback has been deleted
            guard self.callback != nil else { return }
            
            var floatData: [Float]
            
            if let converter = converter {
                guard let convertedBuffer = AVAudioPCMBuffer(
                    pcmFormat: outFmt,
                    frameCapacity: AVAudioFrameCount(Double(buffer.frameLength) * outFmt.sampleRate / inputFormat.sampleRate)
                ) else { return }
                
                var error: NSError?
                var provided = false
                let status = converter.convert(to: convertedBuffer, error: &error) { _, outStatus in
                    if provided {
                        outStatus.pointee = .noDataNow
                        return nil
                    }
                    provided = true
                    outStatus.pointee = .haveData
                    return buffer
                }
                
                if status == .error || error != nil { return }
                floatData = self.bufferToFloatArray(convertedBuffer)
            } else {
                floatData = self.bufferToFloatArray(buffer)
            }
            
            self.processAudioData(floatData)
        }
        
        // Only prepare if not already prepared
        if !engine.isRunning {
            engine.prepare()
        }
        try engine.start()
        
        if config.isDebug {
            print("VadPlus: Audio capture started")
        }
    }
    
    func stopListening() {
        // Stop audio engine and remove tap
        // NOTE: Do NOT invalidate callback here - the callback should remain valid
        // until the VAD is destroyed. Invalidating on stop prevents restarting.
        // Hot reload cleanup is handled on the Dart side via _previousInstance.
        
        audioEngine?.inputNode.removeTap(onBus: 0)
        audioEngine?.stop()
        // Keep audioEngine, audioConverter, outputFormat for faster restart
        // They will be recreated if needed in startListening
        
        resetStates()
        
        // NOTE: We intentionally do NOT call setActive(false) here because it would
        // interrupt other audio that's playing (like music). The audio session will
        // be reconfigured when startListening() is called again, and iOS will
        // manage the session lifecycle appropriately.
        // Also keep isAudioSessionConfigured = true for faster restart
        
        // Send stopped event
        sendEvent(type: .stopped)
    }
    
    private func bufferToFloatArray(_ buffer: AVAudioPCMBuffer) -> [Float] {
        guard let channelData = buffer.floatChannelData else { return [] }
        let frameLength = Int(buffer.frameLength)
        return Array(UnsafeBufferPointer(start: channelData[0], count: frameLength))
    }
    
    // MARK: - Audio Processing
    
    func processAudioData(_ data: [Float]) {
        stateLock.lock()
        defer { stateLock.unlock() }
        audioBuffer.append(contentsOf: data)
        
        while audioBuffer.count >= Int(config.frameSamples) {
            let frame = Array(audioBuffer.prefix(Int(config.frameSamples)))
            audioBuffer.removeFirst(Int(config.frameSamples))
            processFrame(frame)
        }
    }
    
    private func processFrame(_ frame: [Float]) {
        do {
            let probability = try runInference(frame: frame)
            
            // Send frame processed event
            sendFrameEvent(probability: probability, isSpeech: probability >= config.positiveSpeechThreshold, frame: frame)
            
            processVADLogic(frame: frame, probability: probability)
            
        } catch {
            lastError = error.localizedDescription
            sendErrorEvent(message: error.localizedDescription, code: -10)
        }
    }
    
    // MARK: - Core ML Inference (v6)

    private func runInference(frame: [Float]) throws -> Float {
        guard let model = mlModel,
              let inArr = inputArray,
              let stArr = stateArray else {
            throw NSError(domain: "VadPlus", code: -5,
                         userInfo: [NSLocalizedDescriptionKey: "Core ML model not initialized"])
        }

        // Fill input_audio [1, contextSize + frameSamples] with stride awareness
        let inputWithContext = contextBuffer + frame
        let inStride = inArr.strides[1].intValue
        let inPtr = inArr.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<inputWithContext.count {
            inPtr[i * inStride] = inputWithContext[i]
        }

        // Fill state_in [2, 1, 128] with stride awareness
        let stS0 = stArr.strides[0].intValue
        let stS2 = stArr.strides[2].intValue
        let stPtr = stArr.dataPointer.assumingMemoryBound(to: Float.self)
        for layer in 0..<numLayers {
            let base = layer * hiddenSize
            for h in 0..<hiddenSize {
                stPtr[layer * stS0 + h * stS2] = state[base + h]
            }
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "audio_input": MLFeatureValue(multiArray: inArr),
            "state_in": MLFeatureValue(multiArray: stArr)
        ])
        let outputs = try model.prediction(from: provider)

        guard let outArr = outputs.featureValue(for: "output")?.multiArrayValue else {
            throw NSError(domain: "VadPlus", code: -6,
                         userInfo: [NSLocalizedDescriptionKey: "Failed to get Core ML output tensor"])
        }
        let probability = outArr[0].floatValue

        guard let stateOut = outputs.featureValue(for: "state_out")?.multiArrayValue else {
            throw NSError(domain: "VadPlus", code: -6,
                         userInfo: [NSLocalizedDescriptionKey: "Failed to get Core ML state_out tensor"])
        }
        if stateOut.dataType == .float32 {
            let outS0 = stateOut.strides[0].intValue
            let outS2 = stateOut.strides[2].intValue
            let outPtr = stateOut.dataPointer.assumingMemoryBound(to: Float.self)
            for layer in 0..<numLayers {
                let base = layer * hiddenSize
                for h in 0..<hiddenSize {
                    state[base + h] = outPtr[layer * outS0 + h * outS2]
                }
            }
        } else {
            for layer in 0..<numLayers {
                let base = layer * hiddenSize
                for h in 0..<hiddenSize {
                    state[base + h] = stateOut[[layer, 0, h] as [NSNumber]].floatValue
                }
            }
        }

        // Update context buffer
        let startIndex = inputWithContext.count - config.contextSize
        contextBuffer = Array(inputWithContext[startIndex...])

        return probability
    }
    
    // MARK: - VAD Logic
    
    private func processVADLogic(frame: [Float], probability: Float) {
        if !isSpeaking {
            if probability >= config.positiveSpeechThreshold {
                isSpeaking = true
                speechFrameCount = 1
                silenceFrameCount = 0
                hasEmittedRealStart = false

                // Prepend the pre-speech ring (the frames before this one),
                // then the triggering frame itself — no duplication.
                for preFrame in preSpeechBuffer {
                    speechBuffer.append(contentsOf: preFrame)
                }
                speechBuffer.append(contentsOf: frame)
                samplesAtLastVoice = speechBuffer.count

                sendEvent(type: .speechStart)
            }
        } else {
            speechBuffer.append(contentsOf: frame)
            if probability >= config.negativeSpeechThreshold {
                // Not silence — the end pad counts from here
                samplesAtLastVoice = speechBuffer.count
            }

            if probability >= config.positiveSpeechThreshold {
                speechFrameCount += 1
                silenceFrameCount = 0
                
                if !hasEmittedRealStart && speechFrameCount >= Int(config.minSpeechFrames) {
                    hasEmittedRealStart = true
                    sendEvent(type: .realSpeechStart)
                }
            } else if probability < config.negativeSpeechThreshold {
                silenceFrameCount += 1
                
                if silenceFrameCount >= Int(config.redemptionFrames) {
                    if speechFrameCount >= Int(config.minSpeechFrames) {
                        emitSpeechEnd()
                    } else {
                        sendEvent(type: .misfire)
                    }
                    
                    isSpeaking = false
                    speechFrameCount = 0
                    silenceFrameCount = 0
                    speechBuffer = []
                    hasEmittedRealStart = false
                    samplesAtLastVoice = 0
                }
            }
        }

        // Ring of the frames preceding the current one — updated after the
        // state machine so a new segment gets preSpeechPadFrames of true
        // lead-in without duplicating the triggering frame.
        preSpeechBuffer.append(frame)
        if preSpeechBuffer.count > Int(config.preSpeechPadFrames) {
            preSpeechBuffer.removeFirst()
        }
    }
    
    // fileprivate to allow access from vad_force_end_speech FFI function
    fileprivate func emitSpeechEnd() {
        // Keep audio up to the last voiced frame plus endSpeechPadFrames of
        // padding; the rest of the redemption-window silence is trimmed.
        let endPadSamples = max(0, Int(config.endSpeechPadFrames)) * Int(config.frameSamples)
        let keepSamples = min(speechBuffer.count, samplesAtLastVoice + endPadSamples)
        let finalBuffer = Array(speechBuffer.prefix(keepSamples))
        
        // Convert to PCM16
        storedSpeechEndPCM16 = finalBuffer.map { sample in
            let clamped = max(-1.0, min(1.0, sample))
            return Int16(clamped * 32767)
        }
        
        let durationMs = Int32(Double(finalBuffer.count) / Double(config.sampleRate) * 1000)
        
        sendSpeechEndEvent(audioLength: Int32(storedSpeechEndPCM16.count), durationMs: durationMs)
    }
    
    // MARK: - Event Sending
    
    private func sendEvent(type: VADEventTypeInternal) {
        // Allocate event on the heap since NativeCallable.listener processes
        // the callback asynchronously on the Dart event loop
        let eventPtr = UnsafeMutablePointer<VADEventCStruct>.allocate(capacity: 1)
        eventPtr.initialize(to: VADEventCStruct())
        eventPtr.pointee.type = type.rawValue
        
        // Safely invoke callback within serial queue to prevent race conditions
        // CRITICAL: The callback invocation MUST happen within the sync block
        // so that invalidateCallback() will wait for it to complete
        var didInvoke = false
        callbackQueue.sync {
            guard _callbackValid, let cb = _callback else { return }
            let ud = _userData
            cb(UnsafeRawPointer(eventPtr), ud)
            didInvoke = true
        }
        
        if !didInvoke {
            // Callback was invalidated, clean up immediately (otherwise Dart frees via vad_free_event)
            eventPtr.deinitialize(count: 1)
            eventPtr.deallocate()
        }
    }
    
    private func sendFrameEvent(probability: Float, isSpeech: Bool, frame: [Float]) {
        // Allocate frame data copy that persists until Dart processes the callback
        let frameCopy = UnsafeMutablePointer<Float>.allocate(capacity: frame.count)
        for (i, sample) in frame.enumerated() {
            frameCopy[i] = sample
        }
        
        // Allocate event on the heap
        let eventPtr = UnsafeMutablePointer<VADEventCStruct>.allocate(capacity: 1)
        eventPtr.initialize(to: VADEventCStruct())
        eventPtr.pointee.type = VADEventTypeInternal.frameProcessed.rawValue
        eventPtr.pointee.frame_probability = probability
        eventPtr.pointee.frame_is_speech = isSpeech ? 1 : 0
        eventPtr.pointee.frame_data = UnsafePointer(frameCopy)
        eventPtr.pointee.frame_length = Int32(frame.count)
        
        var didInvoke = false
        callbackQueue.sync {
            guard _callbackValid, let cb = _callback else { return }
            let ud = _userData
            cb(UnsafeRawPointer(eventPtr), ud)
            didInvoke = true
        }
        
        if !didInvoke {
            frameCopy.deallocate()
            eventPtr.deinitialize(count: 1)
            eventPtr.deallocate()
        }
    }
    
    private func sendSpeechEndEvent(audioLength: Int32, durationMs: Int32) {
        // Allocate audio data copy that persists until Dart processes the callback
        let audioCopy = UnsafeMutablePointer<Int16>.allocate(capacity: storedSpeechEndPCM16.count)
        for (i, sample) in storedSpeechEndPCM16.enumerated() {
            audioCopy[i] = sample
        }
        
        // Allocate event on the heap
        let eventPtr = UnsafeMutablePointer<VADEventCStruct>.allocate(capacity: 1)
        eventPtr.initialize(to: VADEventCStruct())
        eventPtr.pointee.type = VADEventTypeInternal.speechEnd.rawValue
        eventPtr.pointee.speech_end_audio_length = audioLength
        eventPtr.pointee.speech_end_duration_ms = durationMs
        eventPtr.pointee.speech_end_audio_data = UnsafePointer(audioCopy)
        
        var didInvoke = false
        callbackQueue.sync {
            guard _callbackValid, let cb = _callback else { return }
            let ud = _userData
            cb(UnsafeRawPointer(eventPtr), ud)
            didInvoke = true
        }
        
        if !didInvoke {
            // Callback was invalidated, clean up immediately (otherwise Dart frees via vad_free_event)
            audioCopy.deallocate()
            eventPtr.deinitialize(count: 1)
            eventPtr.deallocate()
        }
    }
    
    private func sendErrorEvent(message: String, code: Int32) {
        // Allocate error message copy
        let messageCopy = strdup(message)
        
        // Allocate event on the heap
        let eventPtr = UnsafeMutablePointer<VADEventCStruct>.allocate(capacity: 1)
        eventPtr.initialize(to: VADEventCStruct())
        eventPtr.pointee.type = VADEventTypeInternal.error.rawValue
        eventPtr.pointee.error_code = code
        eventPtr.pointee.error_message = UnsafePointer(messageCopy)
        
        var didInvoke = false
        callbackQueue.sync {
            guard _callbackValid, let cb = _callback else { return }
            let ud = _userData
            cb(UnsafeRawPointer(eventPtr), ud)
            didInvoke = true
        }
        
        if !didInvoke {
            free(messageCopy)
            eventPtr.deinitialize(count: 1)
            eventPtr.deallocate()
        }
    }
}

// MARK: - C-Compatible Event Structure

/// Flat C-compatible event structure (easier for FFI than nested unions)
/// Note: Using Int32 instead of Bool for C compatibility with @convention(c)
public struct VADEventCStruct {
    public var type: Int32 = 0
    
    // Frame data
    public var frame_probability: Float = 0
    public var frame_is_speech: Int32 = 0  // 0 = false, 1 = true (Bool not C-compatible)
    public var frame_data: UnsafePointer<Float>? = nil
    public var frame_length: Int32 = 0
    
    // Speech end data
    public var speech_end_audio_data: UnsafePointer<Int16>? = nil
    public var speech_end_audio_length: Int32 = 0
    public var speech_end_duration_ms: Int32 = 0
    
    // Error data
    public var error_message: UnsafePointer<CChar>? = nil
    public var error_code: Int32 = 0
    
    public init() {}
}

// MARK: - Global Handle Storage

private var vadHandles: [UnsafeMutableRawPointer: VADHandleInternal] = [:]
private let handleLock = NSLock()

private func storeHandle(_ handle: VADHandleInternal) -> UnsafeMutableRawPointer {
    handleLock.lock()
    defer { handleLock.unlock() }
    
    let ptr = UnsafeMutableRawPointer.allocate(byteCount: 1, alignment: 1)
    vadHandles[ptr] = handle
    return ptr
}

private func getHandle(_ ptr: UnsafeMutableRawPointer?) -> VADHandleInternal? {
    guard let ptr = ptr else { return nil }
    handleLock.lock()
    defer { handleLock.unlock() }
    return vadHandles[ptr]
}

private func removeHandle(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr = ptr else { return }
    handleLock.lock()
    defer { handleLock.unlock() }
    vadHandles.removeValue(forKey: ptr)
    ptr.deallocate()
}

// MARK: - FFI Exports (C-compatible functions)

@_cdecl("vad_config_default")
public func vad_config_default(_ configOut: UnsafeMutableRawPointer?) {
    guard let configOut = configOut else { return }
    let configPtr = configOut.assumingMemoryBound(to: VADConfigC.self)
    configPtr.pointee = VADConfigC(
        positive_speech_threshold: 0.5,
        negative_speech_threshold: 0.35,
        pre_speech_pad_frames: 3,
        redemption_frames: 24,
        min_speech_frames: 9,
        sample_rate: 16000,
        frame_samples: 512,
        end_speech_pad_frames: 3,
        is_debug: 0
    )
}

@_cdecl("vad_create")
public func vad_create() -> UnsafeMutableRawPointer? {
    let handle = VADHandleInternal()
    return storeHandle(handle)
}

@_cdecl("vad_destroy")
public func vad_destroy(_ handle: UnsafeMutableRawPointer?) {
    if let h = getHandle(handle) {
        h.stopListening()
    }
    removeHandle(handle)
}

@_cdecl("vad_init")
public func vad_init(_ handle: UnsafeMutableRawPointer?, _ configPtr: UnsafeRawPointer?, _ modelPath: UnsafePointer<CChar>?) -> Int32 {
    guard let h = getHandle(handle), let configPtr = configPtr else { return -1 }
    
    let config = configPtr.assumingMemoryBound(to: VADConfigC.self).pointee
    
    let internalConfig = VADConfigInternal(
        positiveSpeechThreshold: config.positive_speech_threshold,
        negativeSpeechThreshold: config.negative_speech_threshold,
        preSpeechPadFrames: config.pre_speech_pad_frames,
        redemptionFrames: config.redemption_frames,
        minSpeechFrames: config.min_speech_frames,
        sampleRate: config.sample_rate,
        frameSamples: config.frame_samples,
        endSpeechPadFrames: config.end_speech_pad_frames,
        isDebug: config.is_debug != 0
    )
    
    let pathStr: String? = modelPath != nil ? String(cString: modelPath!) : nil
    
    do {
        try h.initialize(config: internalConfig, modelPath: pathStr)
        return 0
    } catch {
        h.lastError = error.localizedDescription
        return -2
    }
}

@_cdecl("vad_set_callback")
public func vad_set_callback(
    _ handle: UnsafeMutableRawPointer?,
    _ callback: (@convention(c) (UnsafeRawPointer?, UnsafeMutableRawPointer?) -> Void)?,
    _ userData: UnsafeMutableRawPointer?
) {
    guard let h = getHandle(handle) else { return }
    h.callback = callback
    h.userData = userData
}

@_cdecl("vad_invalidate_callback")
public func vad_invalidate_callback(_ handle: UnsafeMutableRawPointer?) {
    guard let h = getHandle(handle) else { return }
    h.invalidateCallback()
}

@_cdecl("vad_start")
public func vad_start(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard let h = getHandle(handle) else { return -1 }
    
    do {
        try h.startListening()
        return 0
    } catch {
        h.lastError = error.localizedDescription
        return -2
    }
}

@_cdecl("vad_stop")
public func vad_stop(_ handle: UnsafeMutableRawPointer?) {
    guard let h = getHandle(handle) else { return }
    h.stopListening()
}

@_cdecl("vad_process_audio")
public func vad_process_audio(_ handle: UnsafeMutableRawPointer?, _ samples: UnsafePointer<Float>?, _ sampleCount: Int32) -> Int32 {
    guard let h = getHandle(handle), let samples = samples, sampleCount > 0 else { return -1 }
    
    let audioData = Array(UnsafeBufferPointer(start: samples, count: Int(sampleCount)))
    h.processAudioData(audioData)
    return 0
}

@_cdecl("vad_reset")
public func vad_reset(_ handle: UnsafeMutableRawPointer?) {
    guard let h = getHandle(handle) else { return }
    h.resetStates()
}

@_cdecl("vad_force_end_speech")
public func vad_force_end_speech(_ handle: UnsafeMutableRawPointer?) {
    guard let h = getHandle(handle) else { return }
    h.forceEndSpeech()
}

@_cdecl("vad_is_speaking")
public func vad_is_speaking(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard let h = getHandle(handle) else { return 0 }
    return h.currentIsSpeaking ? 1 : 0
}

@_cdecl("vad_get_last_error")
public func vad_get_last_error(_ handle: UnsafeMutableRawPointer?) -> UnsafePointer<CChar>? {
    guard let h = getHandle(handle) else { return nil }
    return h.getLastErrorCString()
}

@_cdecl("vad_free_event")
public func vad_free_event(_ eventPtr: UnsafeRawPointer?) {
    guard let eventPtr = eventPtr else { return }
    let typedPtr = UnsafeMutablePointer<VADEventCStruct>(
        mutating: eventPtr.assumingMemoryBound(to: VADEventCStruct.self)
    )
    let event = typedPtr.pointee
    if let frameData = event.frame_data {
        UnsafeMutablePointer<Float>(mutating: frameData).deallocate()
    }
    if let speechAudio = event.speech_end_audio_data {
        UnsafeMutablePointer<Int16>(mutating: speechAudio).deallocate()
    }
    if let errorMsg = event.error_message {
        free(UnsafeMutableRawPointer(mutating: errorMsg))
    }
    typedPtr.deinitialize(count: 1)
    typedPtr.deallocate()
}

@_cdecl("vad_float_to_pcm16")
public func vad_float_to_pcm16(_ floatSamples: UnsafePointer<Float>?, _ pcm16Samples: UnsafeMutablePointer<Int16>?, _ sampleCount: Int32) {
    guard let floatSamples = floatSamples, let pcm16Samples = pcm16Samples, sampleCount > 0 else { return }
    
    for i in 0..<Int(sampleCount) {
        let clamped = max(-1.0, min(1.0, floatSamples[i]))
        pcm16Samples[i] = Int16(clamped * 32767)
    }
}

@_cdecl("vad_pcm16_to_float")
public func vad_pcm16_to_float(_ pcm16Samples: UnsafePointer<Int16>?, _ floatSamples: UnsafeMutablePointer<Float>?, _ sampleCount: Int32) {
    guard let pcm16Samples = pcm16Samples, let floatSamples = floatSamples, sampleCount > 0 else { return }
    
    for i in 0..<Int(sampleCount) {
        floatSamples[i] = Float(pcm16Samples[i]) / 32768.0
    }
}

// MARK: - C-Compatible Config Structure
/// Note: Using Int32 instead of Bool for C compatibility with @_cdecl

public struct VADConfigC {
    public var positive_speech_threshold: Float
    public var negative_speech_threshold: Float
    public var pre_speech_pad_frames: Int32
    public var redemption_frames: Int32
    public var min_speech_frames: Int32
    public var sample_rate: Int32
    public var frame_samples: Int32
    public var end_speech_pad_frames: Int32
    public var is_debug: Int32  // 0 = false, 1 = true (Bool not C-compatible)
    
    public init(
        positive_speech_threshold: Float = 0.5,
        negative_speech_threshold: Float = 0.35,
        pre_speech_pad_frames: Int32 = 3,
        redemption_frames: Int32 = 24,
        min_speech_frames: Int32 = 9,
        sample_rate: Int32 = 16000,
        frame_samples: Int32 = 512,
        end_speech_pad_frames: Int32 = 3,
        is_debug: Int32 = 0
    ) {
        self.positive_speech_threshold = positive_speech_threshold
        self.negative_speech_threshold = negative_speech_threshold
        self.pre_speech_pad_frames = pre_speech_pad_frames
        self.redemption_frames = redemption_frames
        self.min_speech_frames = min_speech_frames
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.end_speech_pad_frames = end_speech_pad_frames
        self.is_debug = is_debug
    }
}

