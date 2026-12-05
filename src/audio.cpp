#define DR_WAV_IMPLEMENTATION
#include "dr_libs/dr_wav.h"
#include "bs_roformer/audio.h"
#include <algorithm>
#include <cmath>
#include <iostream>

AudioBuffer AudioFile::Load(const std::string& path) {
    AudioBuffer buffer;
    drwav_uint64 totalPCMFrames;
    
    float* pData = drwav_open_file_and_read_pcm_frames_f32(
        path.c_str(), &buffer.channels, &buffer.sampleRate, &totalPCMFrames, NULL);
        
    if (!pData) {
        throw std::runtime_error("Failed to open audio file: " + path);
    }
    
    buffer.samples = totalPCMFrames * buffer.channels;
    buffer.data.assign(pData, pData + buffer.samples);
    drwav_free(pData, NULL);
    
    // Validation
    if (buffer.sampleRate != 44100) {
        std::cerr << "Warning: Input sample rate is " << buffer.sampleRate 
                  << " Hz. Model expects 44100 Hz." << std::endl;
        // In a full implementation, we would resample here.
        // For now, we warn.
    }
    
    return buffer;
}

void AudioFile::Save(const std::string& path, const AudioBuffer& buffer, SampleFormat sample_format) {
    const bool s16 = sample_format == SampleFormat::S16;
    drwav_data_format format;
    format.container = drwav_container_riff;
    format.format = s16 ? DR_WAVE_FORMAT_PCM : DR_WAVE_FORMAT_IEEE_FLOAT;
    format.channels = buffer.channels;
    format.sampleRate = buffer.sampleRate;
    format.bitsPerSample = s16 ? 16 : 32;

    std::vector<drwav_int16> pcm;
    const void* frames = buffer.data.data();
    if (s16) {
        pcm.resize(buffer.samples);
        for (size_t i = 0; i < buffer.samples; ++i)
            pcm[i] = static_cast<drwav_int16>(std::clamp(std::nearbyint(buffer.data[i] * 32768.0f), -32768.0f, 32767.0f));
        frames = pcm.data();
    }

    drwav wav;
    if (!drwav_init_file_write(&wav, path.c_str(), &format, NULL)) {
        throw std::runtime_error("Failed to open file for writing: " + path);
    }

    drwav_uint64 framesWritten = drwav_write_pcm_frames(&wav, buffer.samples / buffer.channels, frames);
    drwav_uninit(&wav);
    
    if (framesWritten != buffer.samples / buffer.channels) {
         throw std::runtime_error("Failed to write all samples to " + path);
    }
}
