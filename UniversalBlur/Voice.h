#pragma once

#include <TargetConditionals.h>

#ifdef __cplusplus
extern "C" {
#endif

// Installs the audio capture hook on iOS. No-op on macOS.
void UBVoiceInstall(void);
void UBVoiceReset(void);
void UBVoiceRestart(void);
void UBVoiceSetActive(int active);

// Returns 1 when a fresh voice-gender estimate is available.
// probFemale is in [0, 1], updatedAt uses CACurrentMediaTime().
int UBVoiceGetState(double now, double maxAge, double *probFemale, double *updatedAt);

// Test-only injection used by the macOS regression harness.
void UBVoiceSetTestState(double probFemale, double updatedAt);
void UBVoiceClearTestState(void);

// Returns sigmoid(logit) from the bundled Bi-LSTM (female > 0.5).
// Samples are 16 kHz mono floats; the window is padded/truncated to 3 s.
float UBVoiceClassifySamples(const float *samples, int count, float *logitOut);

#ifdef __cplusplus
}
#endif
