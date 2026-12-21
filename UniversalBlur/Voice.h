#pragma once

#include <TargetConditionals.h>
#include <CoreMedia/CoreMedia.h>

#ifdef __cplusplus
extern "C" {
#endif

// Installs the audio capture hook on iOS. No-op on macOS.
void UBVoiceInstall(void);
void UBVoiceSetActive(int active);

// The frame and audio must belong to the same render synchronizer.
// Returns NAN when the matching media time has no confident estimate.
double UBVoiceForFrame(CMTimebaseRef videoTimebase, double pts);

// Returns sigmoid(logit) from the bundled Bi-LSTM (female > 0.5).
// Samples are 16 kHz mono floats; the window is padded/truncated to 3 s.
float UBVoiceClassifySamples(const float *samples, int count, float *logitOut);

#ifdef __cplusplus
}
#endif
