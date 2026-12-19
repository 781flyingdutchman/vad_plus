#ifndef SILERO_VAD_H
#define SILERO_VAD_H

#include <string>
#include <vector>

class SileroVadModel {
public:
    SileroVadModel() = default;

    // Load weights for the requested sample rate (16000 or 8000) from silero_vad_v6.bin.
    // Returns true on success; populates errorOut on failure.
    bool loadFromFile(const char* path, int sampleRate, std::string& errorOut);

    // Run one VAD step with zero heap allocations.
    // inputWithContext: [contextSize + frameSamples] floats (576 for 16k, 288 for 8k).
    // state256: [2, 1, 128] floats (h at [0..127], c at [128..255]), updated in place.
    // Returns speech probability in [0, 1].
    float infer(const float* inputWithContext, int inputLen, float* state256);

    int sampleRate() const { return sampleRate_; }
    int expectedInputLen() const { return inputLen_; }

private:
    int sampleRate_ = 0;
    int inputLen_ = 0;
    int padRight_ = 0;
    int stftBins_ = 0;    // 258 (16k) or 130 (8k)
    int stftKernel_ = 0;  // 256 (16k) or 128 (8k)
    int stftStride_ = 0;  // 128 (16k) or 64 (8k)
    int freqBins_ = 0;    // stftBins_ / 2: 129 (16k) or 65 (8k)
    int stftFrames_ = 4;  // (inputLen + padRight - stftKernel) / stftStride + 1

    // Weights widened to float32 once at load time
    std::vector<float> stftBasis_;   // [stftBins, 1, stftKernel]
    std::vector<float> enc0W_;       // [128, freqBins, 3]
    std::vector<float> enc0B_;       // [128]
    std::vector<float> enc1W_;       // [64, 128, 3]
    std::vector<float> enc1B_;       // [64]
    std::vector<float> enc2W_;       // [64, 64, 3]
    std::vector<float> enc2B_;       // [64]
    std::vector<float> enc3W_;       // [128, 64, 3]
    std::vector<float> enc3B_;       // [128]
    std::vector<float> rnnWih_;      // [512, 128]
    std::vector<float> rnnWhh_;      // [512, 128]
    std::vector<float> rnnB_;        // [512] (fused bias_ih + bias_hh)
    std::vector<float> decW_;        // [128]
    float decB_ = 0.0f;

    // Preallocated scratch buffers (zero allocations during infer)
    std::vector<float> xPad_;        // [inputLen + padRight]
    std::vector<float> stftOut_;     // [stftBins * stftFrames]
    std::vector<float> mag_;         // [freqBins * stftFrames]
    std::vector<float> enc0Out_;     // [128 * 4]
    std::vector<float> enc1Out_;     // [64 * 2]
    std::vector<float> enc2Out_;     // [64 * 1]
    std::vector<float> enc3Out_;     // [128 * 1]
    std::vector<float> gates_;       // [512]
};

#endif // SILERO_VAD_H
