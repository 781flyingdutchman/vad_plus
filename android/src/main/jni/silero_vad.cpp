#include "silero_vad.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kMagic = 0x56414436u; // "VAD6"
constexpr uint32_t kVersion = 1u;
constexpr uint32_t kFlagFp16 = 1u;
constexpr int kHiddenSize = 128;
constexpr int kNumTensors = 15;

inline float fp16ToFp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

bool readExact(FILE* fp, void* dst, size_t bytes) {
    return std::fread(dst, 1, bytes, fp) == bytes;
}

bool readTensor(FILE* fp, uint32_t flags, std::vector<float>& out, std::string& err, const char* name) {
    uint32_t count = 0;
    if (!readExact(fp, &count, sizeof(count)) || count == 0 || count > 1000000u) {
        err = std::string("Invalid tensor count for ") + name;
        return false;
    }
    out.resize(count);
    if ((flags & kFlagFp16) != 0) {
        std::vector<uint16_t> raw(count);
        if (!readExact(fp, raw.data(), count * sizeof(uint16_t))) {
            err = std::string("Truncated FP16 tensor data for ") + name;
            return false;
        }
        for (uint32_t i = 0; i < count; ++i) {
            out[i] = fp16ToFp32(raw[i]);
        }
    } else {
        if (!readExact(fp, out.data(), count * sizeof(float))) {
            err = std::string("Truncated FP32 tensor data for ") + name;
            return false;
        }
    }
    return true;
}

bool skipTensor(FILE* fp, uint32_t flags) {
    uint32_t count = 0;
    if (!readExact(fp, &count, sizeof(count)) || count > 1000000u) {
        return false;
    }
    const size_t elemSize = ((flags & kFlagFp16) != 0) ? sizeof(uint16_t) : sizeof(float);
    return std::fseek(fp, static_cast<long>(count * elemSize), SEEK_CUR) == 0;
}

// 1D convolution over channel-first layout:
//   x: [cIn, lIn], w: [cOut, cIn, k], b: [cOut] or nullptr, out: [cOut, lOut]
void conv1d(
    const float* x, int cIn, int lIn,
    const float* w, int cOut, int k,
    const float* b,
    int stride, int pad,
    bool applyRelu,
    float* out, int lOut
) {
    for (int oc = 0; oc < cOut; ++oc) {
        const float bias = b ? b[oc] : 0.0f;
        const float* wOut = w + oc * cIn * k;
        float* oRow = out + oc * lOut;
        for (int t = 0; t < lOut; ++t) {
            const int base = t * stride - pad;
            float acc = bias;
            for (int ic = 0; ic < cIn; ++ic) {
                const float* xRow = x + ic * lIn;
                const float* wRow = wOut + ic * k;
                for (int ki = 0; ki < k; ++ki) {
                    const int xi = base + ki;
                    if (xi >= 0 && xi < lIn) {
                        acc += xRow[xi] * wRow[ki];
                    }
                }
            }
            oRow[t] = (applyRelu && acc < 0.0f) ? 0.0f : acc;
        }
    }
}

} // namespace

bool SileroVadModel::loadFromFile(const char* path, int sampleRate, std::string& errorOut) {
    if (sampleRate != 16000 && sampleRate != 8000) {
        errorOut = "Unsupported sample rate (expected 16000 or 8000)";
        return false;
    }

    FILE* fp = std::fopen(path, "rb");
    if (!fp) {
        errorOut = std::string("Failed to open VAD weights file: ") + (path ? path : "(null)");
        return false;
    }

    uint32_t header[4] = {};
    if (!readExact(fp, header, sizeof(header))) {
        std::fclose(fp);
        errorOut = "Failed to read VAD weights header";
        return false;
    }
    const uint32_t magic = header[0];
    const uint32_t version = header[1];
    const uint32_t flags = header[2];
    const uint32_t numBranches = header[3];

    if (magic != kMagic || version != kVersion || numBranches == 0 || numBranches > 8) {
        std::fclose(fp);
        errorOut = "Invalid VAD weights file header";
        return false;
    }

    bool found = false;
    std::vector<float> rnnBih;
    std::vector<float> rnnBhh;
    std::vector<float> decBVec;

    for (uint32_t bi = 0; bi < numBranches; ++bi) {
        uint32_t branchSr = 0;
        if (!readExact(fp, &branchSr, sizeof(branchSr))) {
            std::fclose(fp);
            errorOut = "Truncated branch header in VAD weights file";
            return false;
        }
        if (static_cast<int>(branchSr) != sampleRate) {
            for (int ti = 0; ti < kNumTensors; ++ti) {
                if (!skipTensor(fp, flags)) {
                    std::fclose(fp);
                    errorOut = "Failed to skip unused branch in VAD weights file";
                    return false;
                }
            }
            continue;
        }

        const bool ok =
            readTensor(fp, flags, stftBasis_, errorOut, "stft.forward_basis_buffer") &&
            readTensor(fp, flags, enc0W_, errorOut, "encoder.0.reparam_conv.weight") &&
            readTensor(fp, flags, enc0B_, errorOut, "encoder.0.reparam_conv.bias") &&
            readTensor(fp, flags, enc1W_, errorOut, "encoder.1.reparam_conv.weight") &&
            readTensor(fp, flags, enc1B_, errorOut, "encoder.1.reparam_conv.bias") &&
            readTensor(fp, flags, enc2W_, errorOut, "encoder.2.reparam_conv.weight") &&
            readTensor(fp, flags, enc2B_, errorOut, "encoder.2.reparam_conv.bias") &&
            readTensor(fp, flags, enc3W_, errorOut, "encoder.3.reparam_conv.weight") &&
            readTensor(fp, flags, enc3B_, errorOut, "encoder.3.reparam_conv.bias") &&
            readTensor(fp, flags, rnnWih_, errorOut, "decoder.rnn.weight_ih") &&
            readTensor(fp, flags, rnnWhh_, errorOut, "decoder.rnn.weight_hh") &&
            readTensor(fp, flags, rnnBih, errorOut, "decoder.rnn.bias_ih") &&
            readTensor(fp, flags, rnnBhh, errorOut, "decoder.rnn.bias_hh") &&
            readTensor(fp, flags, decW_, errorOut, "decoder.decoder.2.weight") &&
            readTensor(fp, flags, decBVec, errorOut, "decoder.decoder.2.bias");
        if (!ok) {
            std::fclose(fp);
            return false;
        }
        found = true;
        break;
    }

    std::fclose(fp);

    if (!found) {
        errorOut = "Requested sample rate branch not found in VAD weights file";
        return false;
    }

    sampleRate_ = sampleRate;
    if (sampleRate == 16000) {
        inputLen_ = 576;
        padRight_ = 64;
        stftBins_ = 258;
        stftKernel_ = 256;
        stftStride_ = 128;
    } else {
        inputLen_ = 288;
        padRight_ = 32;
        stftBins_ = 130;
        stftKernel_ = 128;
        stftStride_ = 64;
    }
    freqBins_ = stftBins_ / 2;
    stftFrames_ = (inputLen_ + padRight_ - stftKernel_) / stftStride_ + 1;

    // Validate expected tensor shapes before allocating scratch buffers.
    const bool shapesValid =
        static_cast<int>(stftBasis_.size()) == stftBins_ * stftKernel_ &&
        static_cast<int>(enc0W_.size()) == 128 * freqBins_ * 3 &&
        static_cast<int>(enc0B_.size()) == 128 &&
        static_cast<int>(enc1W_.size()) == 64 * 128 * 3 &&
        static_cast<int>(enc1B_.size()) == 64 &&
        static_cast<int>(enc2W_.size()) == 64 * 64 * 3 &&
        static_cast<int>(enc2B_.size()) == 64 &&
        static_cast<int>(enc3W_.size()) == 128 * 64 * 3 &&
        static_cast<int>(enc3B_.size()) == 128 &&
        static_cast<int>(rnnWih_.size()) == 512 * kHiddenSize &&
        static_cast<int>(rnnWhh_.size()) == 512 * kHiddenSize &&
        static_cast<int>(rnnBih.size()) == 512 &&
        static_cast<int>(rnnBhh.size()) == 512 &&
        static_cast<int>(decW_.size()) == kHiddenSize &&
        decBVec.size() == 1;

    if (!shapesValid) {
        errorOut = "VAD tensor shapes do not match expected Silero VAD v6 architecture";
        return false;
    }

    rnnB_.resize(512);
    for (int i = 0; i < 512; ++i) {
        rnnB_[i] = rnnBih[i] + rnnBhh[i];
    }
    decB_ = decBVec[0];

    xPad_.resize(inputLen_ + padRight_);
    stftOut_.resize(stftBins_ * stftFrames_);
    mag_.resize(freqBins_ * stftFrames_);
    enc0Out_.resize(128 * 4);
    enc1Out_.resize(64 * 2);
    enc2Out_.resize(64 * 1);
    enc3Out_.resize(128 * 1);
    gates_.resize(512);

    return true;
}

float SileroVadModel::infer(const float* inputWithContext, int inputLen, float* state256) {
    if (inputLen != inputLen_ || !inputWithContext || !state256) {
        return 0.0f;
    }

    // 1. Right reflection pad: copy input, then mirror [inputLen-2, ..., inputLen-padRight-1]
    std::memcpy(xPad_.data(), inputWithContext, static_cast<size_t>(inputLen_) * sizeof(float));
    for (int i = 0; i < padRight_; ++i) {
        xPad_[inputLen_ + i] = inputWithContext[inputLen_ - 2 - i];
    }

    // 2. STFT Conv1d (valid) -> magnitude spectrum
    conv1d(
        xPad_.data(), 1, inputLen_ + padRight_,
        stftBasis_.data(), stftBins_, stftKernel_,
        nullptr,
        stftStride_, 0,
        false,
        stftOut_.data(), stftFrames_
    );
    for (int f = 0; f < freqBins_; ++f) {
        const float* realRow = stftOut_.data() + f * stftFrames_;
        const float* imagRow = stftOut_.data() + (freqBins_ + f) * stftFrames_;
        float* magRow = mag_.data() + f * stftFrames_;
        for (int t = 0; t < stftFrames_; ++t) {
            magRow[t] = std::sqrt(realRow[t] * realRow[t] + imagRow[t] * imagRow[t]);
        }
    }

    // 3. Encoder: 4x Conv1d + ReLU (strides 1, 2, 2, 1; pad 1) -> [128, 1]
    conv1d(mag_.data(), freqBins_, 4, enc0W_.data(), 128, 3, enc0B_.data(), 1, 1, true, enc0Out_.data(), 4);
    conv1d(enc0Out_.data(), 128, 4, enc1W_.data(), 64, 3, enc1B_.data(), 2, 1, true, enc1Out_.data(), 2);
    conv1d(enc1Out_.data(), 64, 2, enc2W_.data(), 64, 3, enc2B_.data(), 2, 1, true, enc2Out_.data(), 1);
    conv1d(enc2Out_.data(), 64, 1, enc3W_.data(), 128, 3, enc3B_.data(), 1, 1, true, enc3Out_.data(), 1);

    // 4. Single-step LSTM (gates order: i, f, g, o)
    const float* xRnn = enc3Out_.data();
    float* hState = state256;
    float* cState = state256 + kHiddenSize;

    for (int r = 0; r < 512; ++r) {
        const float* wihRow = rnnWih_.data() + r * kHiddenSize;
        const float* whhRow = rnnWhh_.data() + r * kHiddenSize;
        float acc = rnnB_[r];
        for (int j = 0; j < kHiddenSize; ++j) {
            acc += wihRow[j] * xRnn[j] + whhRow[j] * hState[j];
        }
        gates_[r] = acc;
    }

    for (int j = 0; j < kHiddenSize; ++j) {
        const float iGate = sigmoid(gates_[j]);
        const float fGate = sigmoid(gates_[kHiddenSize + j]);
        const float gGate = std::tanh(gates_[2 * kHiddenSize + j]);
        const float oGate = sigmoid(gates_[3 * kHiddenSize + j]);
        const float cNew = fGate * cState[j] + iGate * gGate;
        const float hNew = oGate * std::tanh(cNew);
        cState[j] = cNew;
        hState[j] = hNew;
    }

    // 5. Decoder head: sigmoid(dot(relu(hNew), decW) + decB)
    float logit = decB_;
    for (int j = 0; j < kHiddenSize; ++j) {
        if (hState[j] > 0.0f) {
            logit += hState[j] * decW_[j];
        }
    }
    return sigmoid(logit);
}
