package dev.miracle.vad_plus

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * VAD Configuration matching the C struct
 */
data class VADConfigInternal(
    var positiveSpeechThreshold: Float = 0.5f,
    var negativeSpeechThreshold: Float = 0.35f,
    var preSpeechPadFrames: Int = 3,
    var redemptionFrames: Int = 24,
    var minSpeechFrames: Int = 9,
    var sampleRate: Int = 16000,
    var frameSamples: Int = 512,
    var endSpeechPadFrames: Int = 3,
    var isDebug: Boolean = false
) {
    val contextSize: Int
        get() = if (sampleRate == 16000) 64 else 32
}

/**
 * VAD Event Types matching the C enum
 */
object VADEventType {
    const val INITIALIZED = 0
    const val SPEECH_START = 1
    const val SPEECH_END = 2
    const val FRAME_PROCESSED = 3
    const val REAL_SPEECH_START = 4
    const val MISFIRE = 5
    const val ERROR = 6
    const val STOPPED = 7
}

/**
 * A growable list of primitive floats. Unlike MutableList<Float> it does not
 * box every sample, so buffering audio does not churn the Java heap.
 */
internal class FloatBuilder(initialCapacity: Int = 16000) {
    private var data = FloatArray(initialCapacity)

    var size = 0
        private set

    operator fun get(index: Int): Float {
        if (index >= size) throw IndexOutOfBoundsException("Index $index, size $size")
        return data[index]
    }

    fun isNotEmpty(): Boolean = size > 0

    fun add(source: FloatArray, length: Int) {
        if (size + length > data.size) {
            data = data.copyOf(maxOf(size + length, data.size * 2))
        }
        System.arraycopy(source, 0, data, size, length)
        size += length
    }

    /** Empties the list, keeping its capacity for the next segment. */
    fun clear() {
        size = 0
    }
}

/**
 * VAD Handle Internal Implementation
 */
class VADHandleInternal {
    // Native C++ Silero VAD v6 model pointer (0 when uninitialized)
    private var nativeModelPtr: Long = 0L

    var config = VADConfigInternal()
        private set

    private val hiddenSize = 128
    private val numLayers = 2

    // Preallocated inference buffers, reused for every frame (zero allocations).
    private var inputWithContext: FloatArray = FloatArray(0) // [contextSize + frameSamples]
    private var state: FloatArray = FloatArray(numLayers * hiddenSize) // [2, 1, 128]

    // Context buffer for v6
    private var contextBuffer: FloatArray = FloatArray(0)
    
    // Speech detection state
    @Volatile private var _isSpeaking = false
    
    // JNI-compatible getter
    fun isSpeaking(): Boolean = _isSpeaking
    private var speechFrameCount = 0
    private var silenceFrameCount = 0
    private val speechBuffer = FloatBuilder()
    // Ring of the last preSpeechPadFrames frames, oldest at preSpeechStart
    private var preSpeechFrames: Array<FloatArray> = emptyArray()
    private var preSpeechStart = 0
    private var preSpeechCount = 0
    private var hasEmittedRealStart = false
    // speechBuffer size at the last non-silence frame — endSpeechPadFrames
    // of padding is kept after this point when a segment is emitted
    private var samplesAtLastVoice = 0
    
    // Samples received but not yet processed (less than one frame)
    private var pendingFrame: FloatArray = FloatArray(0)
    private var pendingCount = 0

    // Reused by the JNI bridge to pass pushed audio in (see inputArray)
    private var jniInput: FloatArray = FloatArray(0)
    
    // Audio recording
    private var audioRecord: AudioRecord? = null
    private var recordingThread: Thread? = null
    private val isRecording = AtomicBoolean(false)
    
    // Callback - using native pointer for FFI
    private val callbackLock = ReentrantLock()
    private var callbackPtr: Long = 0
    private var userDataPtr: Long = 0
    private var callbackValid = AtomicBoolean(false)
    
    // Last error
    private var _lastError: String = ""
    
    // JNI-compatible getter
    fun getLastError(): String = _lastError
    
    // Stored speech end data
    private var storedSpeechEndPCM16: ShortArray = ShortArray(0)
    
    init {
        resetStates()
    }
    
    fun resetStates() {
        // v6: single state tensor (2, 1, 128) = 256 floats
        state.fill(0f)

        // Buffers are only reallocated when the config changes their size
        val inputSize = config.contextSize + config.frameSamples
        if (inputWithContext.size != inputSize) {
            inputWithContext = FloatArray(inputSize)
        } else {
            inputWithContext.fill(0f)
        }
        if (contextBuffer.size != config.contextSize) {
            contextBuffer = FloatArray(config.contextSize)
        } else {
            contextBuffer.fill(0f)
        }
        if (pendingFrame.size != config.frameSamples) {
            pendingFrame = FloatArray(config.frameSamples)
        }
        val preSpeechSize = maxOf(0, config.preSpeechPadFrames)
        if (preSpeechFrames.size != preSpeechSize ||
            preSpeechFrames.any { it.size != config.frameSamples }) {
            preSpeechFrames = Array(preSpeechSize) { FloatArray(config.frameSamples) }
        }
        
        _isSpeaking = false
        speechFrameCount = 0
        silenceFrameCount = 0
        speechBuffer.clear()
        preSpeechStart = 0
        preSpeechCount = 0
        hasEmittedRealStart = false
        samplesAtLastVoice = 0
        pendingCount = 0
    }
    
    fun destroy() {
        invalidateCallback()
        stopListening()
        if (nativeModelPtr != 0L) {
            nativeModelDestroy(nativeModelPtr)
            nativeModelPtr = 0L
        }
    }

    // MARK: - Model Loading

    fun initialize(config: VADConfigInternal, modelPath: String?, context: Context): Int {
        this.config = config
        resetStates()

        if (config.sampleRate != 16000 && config.sampleRate != 8000) {
            _lastError = "Unsupported sample rate ${config.sampleRate} (expected 16000 or 8000)"
            Log.e(TAG, _lastError)
            return -2
        }
        val expectedInputSize = if (config.sampleRate == 16000) 576 else 288
        val inputSize = config.frameSamples + config.contextSize
        if (inputSize != expectedInputSize) {
            _lastError = "Invalid frameSamples+contextSize $inputSize for ${config.sampleRate} Hz (expected $expectedInputSize)"
            Log.e(TAG, _lastError)
            return -2
        }

        try {
            // Find model path
            val finalModelPath = if (!modelPath.isNullOrEmpty()) {
                if (!File(modelPath).exists()) {
                    _lastError = "Model file not found at provided path: $modelPath"
                    Log.e(TAG, _lastError)
                    return -2
                }
                Log.d(TAG, "Using provided model path: $modelPath")
                modelPath
            } else {
                Log.d(TAG, "Extracting model from assets...")
                extractModelFromAssets(context)
            }

            if (finalModelPath == null) {
                _lastError = "Silero VAD weights file not found in assets or provided path"
                Log.e(TAG, _lastError)
                return -2
            }

            // Verify model file exists and has content
            val modelFile = File(finalModelPath)
            if (!modelFile.exists() || modelFile.length() == 0L) {
                _lastError = "Model file does not exist or is empty: $finalModelPath"
                Log.e(TAG, _lastError)
                return -2
            }
            Log.d(TAG, "Model file verified: ${modelFile.length()} bytes at $finalModelPath")

            if (nativeModelPtr != 0L) {
                nativeModelDestroy(nativeModelPtr)
                nativeModelPtr = 0L
            }

            nativeModelPtr = nativeModelCreate(finalModelPath, config.sampleRate)
            if (nativeModelPtr == 0L) {
                _lastError = "Failed to load native Silero VAD v6 model from $finalModelPath"
                Log.e(TAG, _lastError)
                return -2
            }
            Log.d(TAG, "Native Silero VAD v6 model ready (sr=${config.sampleRate})")

            sendEvent(VADEventType.INITIALIZED)
            return 0

        } catch (e: Exception) {
            _lastError = "Initialization failed: ${e.javaClass.simpleName}: ${e.message}"
            Log.e(TAG, "Initialization error: $_lastError", e)
            e.printStackTrace()
            return -2
        }
    }

    private fun extractModelFromAssets(context: Context): String? {
        val modelNames = listOf("silero_vad_v6.bin")
        
        for (modelName in modelNames) {
            try {
                // Always overwrite the cached copy so a model bundled by a
                // plugin update is never shadowed by a stale extraction.
                val outputFile = File(context.cacheDir, modelName)
                context.assets.open(modelName).use { inputStream ->
                    FileOutputStream(outputFile).use { outputStream ->
                        inputStream.copyTo(outputStream)
                    }
                }

                if (config.isDebug) {
                    Log.d(TAG, "Extracted model to: ${outputFile.absolutePath}")
                }
                return outputFile.absolutePath

            } catch (e: Exception) {
                if (config.isDebug) {
                    Log.d(TAG, "Model $modelName not found in assets: ${e.message}")
                }
                continue
            }
        }
        
        return null
    }
    
    // MARK: - Audio Capture
    
    fun startListening(): Int {
        if (nativeModelPtr == 0L) {
            _lastError = "VAD not initialized"
            return -2
        }
        
        if (isRecording.get()) {
            return 0 // Already recording
        }
        
        try {
            val channelConfig = AudioFormat.CHANNEL_IN_MONO
            val audioFormat = AudioFormat.ENCODING_PCM_16BIT
            val bufferSize = maxOf(
                AudioRecord.getMinBufferSize(config.sampleRate, channelConfig, audioFormat),
                config.frameSamples * 2 * 4 // At least 4 frames worth
            )
            
            audioRecord = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                config.sampleRate,
                channelConfig,
                audioFormat,
                bufferSize
            )
            
            if (audioRecord?.state != AudioRecord.STATE_INITIALIZED) {
                _lastError = "Failed to initialize AudioRecord"
                return -3
            }
            
            audioRecord?.startRecording()
            isRecording.set(true)
            
            recordingThread = Thread {
                val buffer = ShortArray(config.frameSamples)
                val floatData = FloatArray(config.frameSamples)
                
                while (isRecording.get()) {
                    val readResult = audioRecord?.read(buffer, 0, buffer.size) ?: -1
                    
                    if (readResult > 0) {
                        // Check if callback is still valid before processing
                        if (!callbackValid.get()) {
                            continue
                        }
                        
                        // Convert PCM16 to float
                        for (i in 0 until readResult) {
                            floatData[i] = buffer[i].toFloat() / 32768.0f
                        }
                        
                        processAudioData(floatData, readResult)
                    }
                }
            }.apply {
                name = "VadPlusAudioThread"
                start()
            }
            
            if (config.isDebug) {
                Log.d(TAG, "Audio capture started")
            }
            
            return 0
            
        } catch (e: SecurityException) {
            _lastError = "Microphone permission not granted"
            return -4
        } catch (e: Exception) {
            _lastError = e.message ?: "Failed to start audio capture"
            return -5
        }
    }
    
    fun stopListening() {
        isRecording.set(false)
        
        try {
            recordingThread?.join(1000)
        } catch (e: InterruptedException) {
            // Ignore
        }
        recordingThread = null
        
        try {
            audioRecord?.stop()
            audioRecord?.release()
        } catch (e: Exception) {
            // Ignore cleanup errors
        }
        audioRecord = null
        
        resetStates()
        sendEvent(VADEventType.STOPPED)
    }
    
    // MARK: - Callback Management
    
    fun setCallback(callback: Long, userData: Long) {
        callbackLock.withLock {
            callbackPtr = callback
            userDataPtr = userData
            callbackValid.set(callback != 0L)
        }
    }
    
    fun invalidateCallback() {
        callbackLock.withLock {
            callbackValid.set(false)
            callbackPtr = 0
            userDataPtr = 0
        }
    }
    
    // MARK: - Audio Processing
    
    /**
     * Returns an array of at least [size] floats for the JNI bridge to copy
     * pushed audio into before calling [processAudioData], so pushing audio
     * does not allocate a new Java array for every chunk.
     */
    fun inputArray(size: Int): FloatArray {
        if (jniInput.size < size) {
            jniInput = FloatArray(size)
        }
        return jniInput
    }

    fun processAudioData(data: FloatArray) = processAudioData(data, data.size)
        
    fun processAudioData(data: FloatArray, length: Int) {
        val frameSamples = config.frameSamples
        var offset = 0
        while (offset < length) {
            val count = minOf(length - offset, frameSamples - pendingCount)
            System.arraycopy(data, offset, pendingFrame, pendingCount, count)
            pendingCount += count
            offset += count
            if (pendingCount == frameSamples) {
                pendingCount = 0
                // The frame is only read while it is processed; everything
                // that keeps samples (context, speech buffer, pre-speech
                // ring, frame events) copies them.
                processFrame(pendingFrame)
            }
        }
    }
    
    private fun processFrame(frame: FloatArray) {
        try {
            val probability = runInference(frame)
            
            // Send frame processed event
            sendFrameEvent(probability, probability >= config.positiveSpeechThreshold, frame)
            
            processVADLogic(frame, probability)
            
        } catch (e: Exception) {
            _lastError = e.message ?: "Inference error"
            sendErrorEvent(_lastError, -10)
        }
    }
    
    // MARK: - Native Silero VAD v6 Inference

    private fun runInference(frame: FloatArray): Float {
        if (nativeModelPtr == 0L) {
            throw IllegalStateException("VAD model not initialized")
        }

        // Input is the previous frame's context followed by this frame
        System.arraycopy(contextBuffer, 0, inputWithContext, 0, config.contextSize)
        System.arraycopy(frame, 0, inputWithContext, config.contextSize, config.frameSamples)

        val probability = nativeModelInfer(nativeModelPtr, inputWithContext, state)

        // Update context buffer with the tail of the input
        System.arraycopy(
            inputWithContext,
            inputWithContext.size - config.contextSize,
            contextBuffer,
            0,
            config.contextSize
        )

        return probability
    }
    
    // MARK: - VAD Logic
    
    private fun processVADLogic(frame: FloatArray, probability: Float) {
        if (!_isSpeaking) {
            if (probability >= config.positiveSpeechThreshold) {
                _isSpeaking = true
                speechFrameCount = 1
                silenceFrameCount = 0
                hasEmittedRealStart = false

                // Prepend the pre-speech ring (the frames before this one),
                // then the triggering frame itself — no duplication.
                for (i in 0 until preSpeechCount) {
                    val preFrame = preSpeechFrames[(preSpeechStart + i) % preSpeechFrames.size]
                    speechBuffer.add(preFrame, preFrame.size)
                }
                speechBuffer.add(frame, config.frameSamples)
                samplesAtLastVoice = speechBuffer.size

                sendEvent(VADEventType.SPEECH_START)
            }
        } else {
            speechBuffer.add(frame, config.frameSamples)
            if (probability >= config.negativeSpeechThreshold) {
                // Not silence — the end pad counts from here
                samplesAtLastVoice = speechBuffer.size
            }

            if (probability >= config.positiveSpeechThreshold) {
                speechFrameCount++
                silenceFrameCount = 0
                
                if (!hasEmittedRealStart && speechFrameCount >= config.minSpeechFrames) {
                    hasEmittedRealStart = true
                    sendEvent(VADEventType.REAL_SPEECH_START)
                }
            } else if (probability < config.negativeSpeechThreshold) {
                silenceFrameCount++
                
                if (silenceFrameCount >= config.redemptionFrames) {
                    if (speechFrameCount >= config.minSpeechFrames) {
                        emitSpeechEnd()
                    } else {
                        sendEvent(VADEventType.MISFIRE)
                    }
                    
                    _isSpeaking = false
                    speechFrameCount = 0
                    silenceFrameCount = 0
                    speechBuffer.clear()
                    hasEmittedRealStart = false
                    samplesAtLastVoice = 0
                }
            }
        }

        // Ring of the frames preceding the current one — updated after the
        // state machine so a new segment gets preSpeechPadFrames of true
        // lead-in without duplicating the triggering frame.
        val ringSize = preSpeechFrames.size
        if (ringSize > 0) {
            if (preSpeechCount < ringSize) {
                System.arraycopy(
                    frame, 0,
                    preSpeechFrames[(preSpeechStart + preSpeechCount) % ringSize], 0,
                    config.frameSamples
                )
                preSpeechCount++
            } else {
                // Full: overwrite the oldest frame, which becomes the newest
                System.arraycopy(frame, 0, preSpeechFrames[preSpeechStart], 0, config.frameSamples)
                preSpeechStart = (preSpeechStart + 1) % ringSize
            }
        }
    }
    
    internal fun emitSpeechEnd() {
        // Keep audio up to the last voiced frame plus endSpeechPadFrames of
        // padding; the rest of the redemption-window silence is trimmed.
        val endPadSamples = maxOf(0, config.endSpeechPadFrames) * config.frameSamples
        val keepSamples = minOf(speechBuffer.size, samplesAtLastVoice + endPadSamples)
        
        // Convert to PCM16
        storedSpeechEndPCM16 = ShortArray(keepSamples) { i ->
            val clamped = speechBuffer[i].coerceIn(-1.0f, 1.0f)
            (clamped * 32767).toInt().toShort()
        }
        
        val durationMs = (keepSamples.toDouble() / config.sampleRate * 1000).toInt()
        
        sendSpeechEndEvent(storedSpeechEndPCM16.size, durationMs)
    }
    
    fun forceEndSpeech() {
        if (_isSpeaking && speechBuffer.isNotEmpty() && speechFrameCount >= config.minSpeechFrames) {
            emitSpeechEnd()
        }
        
        _isSpeaking = false
        speechFrameCount = 0
        silenceFrameCount = 0
        speechBuffer.clear()
        hasEmittedRealStart = false
        samplesAtLastVoice = 0
    }
    
    // MARK: - Event Sending (Native Callbacks)
    
    private fun sendEvent(type: Int) {
        if (!callbackValid.get()) return
        
        callbackLock.withLock {
            if (callbackValid.get() && callbackPtr != 0L) {
                nativeSendEvent(callbackPtr, userDataPtr, type)
            }
        }
    }
    
    private fun sendFrameEvent(probability: Float, isSpeech: Boolean, frame: FloatArray) {
        if (!callbackValid.get()) return
        
        callbackLock.withLock {
            if (callbackValid.get() && callbackPtr != 0L) {
                nativeSendFrameEvent(callbackPtr, userDataPtr, probability, isSpeech, frame, frame.size)
            }
        }
    }
    
    private fun sendSpeechEndEvent(audioLength: Int, durationMs: Int) {
        if (!callbackValid.get()) return
        
        callbackLock.withLock {
            if (callbackValid.get() && callbackPtr != 0L) {
                nativeSendSpeechEndEvent(callbackPtr, userDataPtr, storedSpeechEndPCM16, audioLength, durationMs)
            }
        }
    }
    
    private fun sendErrorEvent(message: String, code: Int) {
        if (!callbackValid.get()) return
        
        callbackLock.withLock {
            if (callbackValid.get() && callbackPtr != 0L) {
                nativeSendErrorEvent(callbackPtr, userDataPtr, message, code)
            }
        }
    }
    
    companion object {
        private const val TAG = "VadPlusFFI"
        
        init {
            System.loadLibrary("vad_plus")
        }
        
        // Native methods for sending events to Dart
        @JvmStatic
        private external fun nativeSendEvent(callbackPtr: Long, userDataPtr: Long, type: Int)
        
        @JvmStatic
        private external fun nativeSendFrameEvent(
            callbackPtr: Long, 
            userDataPtr: Long, 
            probability: Float, 
            isSpeech: Boolean,
            frameData: FloatArray,
            frameLength: Int
        )
        
        @JvmStatic
        private external fun nativeSendSpeechEndEvent(
            callbackPtr: Long, 
            userDataPtr: Long, 
            audioData: ShortArray, 
            audioLength: Int, 
            durationMs: Int
        )
        
        @JvmStatic
        private external fun nativeSendErrorEvent(
            callbackPtr: Long, 
            userDataPtr: Long, 
            message: String, 
            code: Int
        )

        // Native methods for Silero VAD v6 inference
        @JvmStatic
        private external fun nativeModelCreate(modelPath: String, sampleRate: Int): Long

        @JvmStatic
        private external fun nativeModelInfer(
            modelPtr: Long,
            inputWithContext: FloatArray,
            state: FloatArray
        ): Float

        @JvmStatic
        private external fun nativeModelDestroy(modelPtr: Long)
    }
}

/**
 * Global handle storage for FFI
 */
object VadPlusHandleManager {
    private val handles = ConcurrentHashMap<Long, VADHandleInternal>()
    private var nextHandleId = 1L
    private val lock = ReentrantLock()
    
    // Application context for asset access
    // Note: Using explicit getter/setter for JNI compatibility
    @Volatile
    @JvmField
    var applicationContext: Context? = null
    
    // Explicit method for JNI access - JNI code looks for this method name
    @JvmStatic
    fun getApplicationContext(): Context? = applicationContext
    
    @JvmStatic
    fun createHandle(): Long {
        lock.withLock {
            val handle = VADHandleInternal()
            val id = nextHandleId++
            handles[id] = handle
            return id
        }
    }
    
    @JvmStatic
    fun getHandle(id: Long): VADHandleInternal? = handles[id]
    
    @JvmStatic
    fun removeHandle(id: Long) {
        lock.withLock {
            handles.remove(id)?.destroy()
        }
    }
}
