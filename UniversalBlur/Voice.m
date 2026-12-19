#import <TargetConditionals.h>
#import "Voice.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#if !TARGET_OS_OSX
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>
#import <os/lock.h>
#import <stdatomic.h>
#define UBV_HAVE_MODEL 1
#endif

#ifdef UBV_HAVE_MODEL
#import "VoiceModel.h"

#define UBV_SR 16000
#define UBV_WINDOW 48000
#define UBV_NFFT 512
#define UBV_HOP 160
#define UBV_NMELS 80
#define UBV_NMFCC 40
#define UBV_HIDDEN 64
#define UBV_FRAMES (1 + UBV_WINDOW / UBV_HOP)

static double ubvWindow[UBV_NFFT];
static double ubvMel[UBV_NMELS][UBV_NFFT / 2 + 1];
static double ubvDct[UBV_NMFCC][UBV_NMELS];
static double ubvCos[UBV_NFFT / 2], ubvSin[UBV_NFFT / 2];
static int ubvTablesReady;

static double ubvHzToMel(double f) {
    const double f_sp = 200.0 / 3.0;
    if (f >= 1000.0) return 15.0 + log(f / 1000.0) / (log(6.4) / 27.0);
    return f / f_sp;
}

static double ubvMelToHz(double m) {
    const double f_sp = 200.0 / 3.0;
    if (m >= 15.0) return 1000.0 * exp((m - 15.0) * (log(6.4) / 27.0));
    return f_sp * m;
}

static void ubvInitTables(void) {
    if (ubvTablesReady) return;
    for (int n = 0; n < UBV_NFFT; n++) {
        ubvWindow[n] = 0.5 - 0.5 * cos(2.0 * M_PI * n / UBV_NFFT);
        if (n < UBV_NFFT / 2) {
            ubvCos[n] = cos(2.0 * M_PI * n / UBV_NFFT);
            ubvSin[n] = sin(2.0 * M_PI * n / UBV_NFFT);
        }
    }
    for (int k = 0; k < UBV_NMELS; k++) {
        for (int n = 0; n < UBV_NMELS; n++) {
            double v = cos(M_PI * k * (n + 0.5) / UBV_NMELS);
            if (k == 0) v *= sqrt(1.0 / UBV_NMELS);
            else v *= sqrt(2.0 / UBV_NMELS);
            ubvDct[k][n] = v;
        }
    }
    double melMin = ubvHzToMel(0.0);
    double melMax = ubvHzToMel(UBV_SR / 2.0);
    double hzPts[UBV_NMELS + 2];
    for (int i = 0; i < UBV_NMELS + 2; i++) {
        double mel = melMin + (melMax - melMin) * i / (UBV_NMELS + 1);
        hzPts[i] = ubvMelToHz(mel);
    }
    for (int k = 0; k <= UBV_NFFT / 2; k++) {
        double freq = (double)k * UBV_SR / UBV_NFFT;
        for (int m = 0; m < UBV_NMELS; m++) {
            double lower = hzPts[m], center = hzPts[m + 1], upper = hzPts[m + 2];
            double w = 0.0;
            if (freq >= lower && freq <= center && center > lower)
                w = (freq - lower) / (center - lower);
            else if (freq > center && freq <= upper && upper > center)
                w = (upper - freq) / (upper - center);
            if (w > 0.0) {
                double norm = 2.0 / (upper - lower);
                w *= norm;
            }
            ubvMel[m][k] = w;
        }
    }
    ubvTablesReady = 1;
}

static void ubvFFT(const double *in, double *re, double *im) {
    for (int i = 0; i < UBV_NFFT; i++) {
        int j = 0;
        for (int b = 0; b < 9; b++) j = (j << 1) | ((i >> b) & 1);
        re[j] = in[i];
        im[j] = 0.0;
    }
    for (int len = 2; len <= UBV_NFFT; len <<= 1) {
        int half = len >> 1;
        int step = UBV_NFFT / len;
        for (int i = 0; i < UBV_NFFT; i += len) {
            for (int j = 0; j < half; j++) {
                double wr = ubvCos[j * step];
                double wi = -ubvSin[j * step];
                int a = i + j, b = a + half;
                double tr = re[b] * wr - im[b] * wi;
                double ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}

static void ubvLSTM(const float *x, int steps, int inputSize,
                    const float *W, const float *R, const float *B, float *out) {
    const int H = UBV_HIDDEN;
    const int G = 4 * H;
    float h[2][UBV_HIDDEN];
    float c[2][UBV_HIDDEN];
    memset(h, 0, sizeof(h));
    memset(c, 0, sizeof(c));
    float bias[2][4 * UBV_HIDDEN];
    for (int d = 0; d < 2; d++) {
        for (int g = 0; g < G; g++) {
            bias[d][g] = B[d * 2 * G + g] + B[d * 2 * G + G + g];
        }
    }
    float gates[4 * UBV_HIDDEN];
    for (int t = 0; t < steps; t++) {
        for (int d = 0; d < 2; d++) {
            int tt = d ? steps - 1 - t : t;
            const float *Wdir = W + d * G * inputSize;
            const float *Rdir = R + d * G * H;
            for (int g = 0; g < G; g++) {
                float sum = bias[d][g];
                const float *wrow = Wdir + g * inputSize;
                const float *xrow = x + tt * inputSize;
                for (int j = 0; j < inputSize; j++) sum += wrow[j] * xrow[j];
                const float *rrow = Rdir + g * H;
                for (int j = 0; j < H; j++) sum += rrow[j] * h[d][j];
                gates[g] = sum;
            }
            float *hrow = out + tt * (2 * H) + d * H;
            for (int j = 0; j < H; j++) {
                float ig = 1.0f / (1.0f + expf(-gates[j]));
                float og = 1.0f / (1.0f + expf(-gates[H + j]));
                float fg = 1.0f / (1.0f + expf(-gates[2 * H + j]));
                float cg = tanhf(gates[3 * H + j]);
                float cnew = fg * c[d][j] + ig * cg;
                float hnew = og * tanhf(cnew);
                c[d][j] = cnew;
                h[d][j] = hnew;
                hrow[j] = hnew;
            }
        }
    }
}

float UBVoiceClassifySamples(const float *samples, int count, float *logitOut) {
    ubvInitTables();
    static float phr[UBV_WINDOW];
    memset(phr, 0, sizeof(phr));
    if (samples && count > 0) {
        int n = count > UBV_WINDOW ? UBV_WINDOW : count;
        memcpy(phr, samples + (count - n), n * sizeof(float));
    }
    static float padded[UBV_NFFT / 2 + UBV_WINDOW + UBV_NFFT / 2];
    memset(padded, 0, sizeof(padded));
    memcpy(padded + UBV_NFFT / 2, phr, UBV_WINDOW * sizeof(float));
    static double time[UBV_NFFT], re[UBV_NFFT], im[UBV_NFFT];
    static float dbs[UBV_NMELS * UBV_FRAMES];
    for (int t = 0; t < UBV_FRAMES; t++) {
        const float *frame = padded + t * UBV_HOP;
        for (int n = 0; n < UBV_NFFT; n++) time[n] = frame[n] * ubvWindow[n];
        ubvFFT(time, re, im);
        double power[UBV_NFFT / 2 + 1];
        for (int k = 0; k <= UBV_NFFT / 2; k++) power[k] = re[k] * re[k] + im[k] * im[k];
        for (int m = 0; m < UBV_NMELS; m++) {
            double sum = 0.0;
            for (int k = 0; k <= UBV_NFFT / 2; k++) sum += ubvMel[m][k] * power[k];
            if (sum < 1e-10) sum = 1e-10;
            dbs[m * UBV_FRAMES + t] = (float)(10.0 * log10(sum));
        }
    }
    float maxDb = -1e30f;
    for (int i = 0; i < UBV_NMELS * UBV_FRAMES; i++)
        if (dbs[i] > maxDb) maxDb = dbs[i];
    float floorDb = maxDb - 80.0f;
    for (int i = 0; i < UBV_NMELS * UBV_FRAMES; i++)
        if (dbs[i] < floorDb) dbs[i] = floorDb;
    static float feat[UBV_FRAMES * UBV_NMFCC];
    for (int k = 0; k < UBV_NMFCC; k++) {
        float vals[UBV_FRAMES];
        double mean = 0.0;
        for (int t = 0; t < UBV_FRAMES; t++) {
            double v = 0.0;
            for (int n = 0; n < UBV_NMELS; n++) v += ubvDct[k][n] * dbs[n * UBV_FRAMES + t];
            vals[t] = (float)v;
            mean += v;
        }
        mean /= UBV_FRAMES;
        double var = 0.0;
        for (int t = 0; t < UBV_FRAMES; t++) {
            double d = vals[t] - mean;
            var += d * d;
        }
        double sd = sqrt(var / UBV_FRAMES);
        for (int t = 0; t < UBV_FRAMES; t++)
            feat[t * UBV_NMFCC + k] = (float)((vals[t] - mean) / (sd + 1e-8));
    }
    static float h1[UBV_FRAMES * 2 * UBV_HIDDEN];
    static float h2[UBV_FRAMES * 2 * UBV_HIDDEN];
    ubvLSTM(feat, UBV_FRAMES, UBV_NMFCC, UBV_L1_W, UBV_L1_R, UBV_L1_B, h1);
    ubvLSTM(h1, UBV_FRAMES, 2 * UBV_HIDDEN, UBV_L2_W, UBV_L2_R, UBV_L2_B, h2);
    double scores[UBV_FRAMES];
    double maxScore = -1e30;
    for (int t = 0; t < UBV_FRAMES; t++) {
        double a[UBV_HIDDEN];
        for (int j = 0; j < UBV_HIDDEN; j++) {
            double v = UBV_ATT_B[j];
            for (int k = 0; k < 2 * UBV_HIDDEN; k++) v += h2[t * 2 * UBV_HIDDEN + k] * UBV_ATT_W[k * UBV_HIDDEN + j];
            a[j] = tanh(v);
        }
        double score = UBV_ATT2_B[0];
        for (int j = 0; j < UBV_HIDDEN; j++) score += a[j] * UBV_ATT2_W[j];
        scores[t] = score;
        if (score > maxScore) maxScore = score;
    }
    double weightSum = 0.0;
    double pooled[2 * UBV_HIDDEN] = {0};
    for (int t = 0; t < UBV_FRAMES; t++) {
        double w = exp(scores[t] - maxScore);
        weightSum += w;
        for (int k = 0; k < 2 * UBV_HIDDEN; k++) pooled[k] += w * h2[t * 2 * UBV_HIDDEN + k];
    }
    for (int k = 0; k < 2 * UBV_HIDDEN; k++) pooled[k] /= weightSum;
    double hidden[32];
    for (int j = 0; j < 32; j++) {
        double v = UBV_FC1_B[j];
        for (int k = 0; k < 2 * UBV_HIDDEN; k++) v += pooled[k] * UBV_FC1_W[j * 2 * UBV_HIDDEN + k];
        hidden[j] = v > 0.0 ? v : 0.0;
    }
    double logit = UBV_FC2_B[0];
    for (int j = 0; j < 32; j++) logit += hidden[j] * UBV_FC2_W[j];
    if (logitOut) *logitOut = (float)logit;
    double clamped = logit;
    if (clamped > 30.0) clamped = 30.0;
    if (clamped < -30.0) clamped = -30.0;
    return (float)(1.0 / (1.0 + exp(-clamped)));
}
#endif

#if TARGET_OS_OSX
static double ubvTestProb = 0.5;
static double ubvTestAt;
static int ubvTestValid;

void UBVoiceInstall(void) {}
void UBVoiceReset(void) { ubvTestValid = 0; }
void UBVoiceRestart(void) { ubvTestValid = 0; }
void UBVoiceSetActive(int active) { (void)active; }
void UBVoiceSetTestState(double probFemale, double updatedAt) {
    ubvTestProb = probFemale;
    ubvTestAt = updatedAt;
    ubvTestValid = 1;
}
void UBVoiceClearTestState(void) { ubvTestValid = 0; }
int UBVoiceGetState(double now, double maxAge, double *probFemale, double *updatedAt) {
    (void)now;
    (void)maxAge;
    if (!ubvTestValid) return 0;
    if (probFemale) *probFemale = ubvTestProb;
    if (updatedAt) *updatedAt = ubvTestAt;
    return 1;
}
#ifndef UBV_HAVE_MODEL
float UBVoiceClassifySamples(const float *samples, int count, float *logitOut) {
    (void)samples; (void)count;
    if (logitOut) *logitOut = 0.0f;
    return 0.5f;
}
#endif
#else
static os_unfair_lock ubvStateLock = OS_UNFAIR_LOCK_INIT;
static double ubvProbFemale = 0.5;
static double ubvUpdatedAt;
static int ubvStateActive;
static atomic_bool ubvEnabled;

static double ubvNow(void) { return CACurrentMediaTime(); }

void UBVoiceReset(void) {
    os_unfair_lock_lock(&ubvStateLock);
    ubvProbFemale = 0.5;
    ubvUpdatedAt = 0.0;
    ubvStateActive = 0;
    os_unfair_lock_unlock(&ubvStateLock);
}

void UBVoiceSetTestState(double probFemale, double updatedAt) { (void)probFemale; (void)updatedAt; }
void UBVoiceClearTestState(void) {}

int UBVoiceGetState(double now, double maxAge, double *probFemale, double *updatedAt) {
    os_unfair_lock_lock(&ubvStateLock);
    int ok = ubvStateActive && ubvUpdatedAt > 0.0 && now >= ubvUpdatedAt - 0.05 &&
        now - ubvUpdatedAt <= maxAge;
    if (ok) {
        if (probFemale) *probFemale = ubvProbFemale;
        if (updatedAt) *updatedAt = ubvUpdatedAt;
    }
    os_unfair_lock_unlock(&ubvStateLock);
    return ok;
}

static void ubvPublish(double probFemale) {
    os_unfair_lock_lock(&ubvStateLock);
    ubvProbFemale = probFemale;
    ubvUpdatedAt = ubvNow();
    ubvStateActive = 1;
    os_unfair_lock_unlock(&ubvStateLock);
}

// Rolling 3-second PCM buffer analyzed on the serial voice queue.
static float ubvRing[UBV_WINDOW];
static int ubvRingWrite, ubvRingCount, ubvSinceInfer;
static int ubvHaveEstimate;
static double ubvSmoothed = 0.5;
static double ubvLastInferWall;
static int ubvInitSign, ubvInitCount;
static dispatch_queue_t ubvQueue;

static double ubvRingRms(int samples) {
    int n = MIN(samples, ubvRingCount);
    if (n <= 0) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        int idx = (ubvRingWrite - 1 - i + UBV_WINDOW) % UBV_WINDOW;
        double v = ubvRing[idx];
        sum += v * v;
    }
    return sqrt(sum / n);
}

static void ubvAnalyzeRing(void) {
    float window[UBV_WINDOW];
    memset(window, 0, sizeof(window));
    int count = MIN(ubvRingCount, UBV_WINDOW);
    if (count > 0) {
        int start = (ubvRingWrite - count + UBV_WINDOW) % UBV_WINDOW;
        int first = MIN(count, UBV_WINDOW - start);
        memcpy(window, ubvRing + start, first * sizeof(float));
        if (first < count) memcpy(window + first, ubvRing, (count - first) * sizeof(float));
    }
    float logit = 0.0f;
    float prob = UBVoiceClassifySamples(window, count, &logit);
    if (!ubvHaveEstimate) {
        int sign = prob >= .5 ? 1 : -1;
        if (sign == ubvInitSign) ubvInitCount++;
        else { ubvInitSign = sign; ubvInitCount = 1; }
        if (ubvInitCount >= 2) {
            ubvSmoothed = prob;
            ubvHaveEstimate = 1;
            ubvInitCount = 0;
        }
    } else {
        ubvSmoothed = 0.85 * ubvSmoothed + 0.15 * prob;
    }
    if (ubvHaveEstimate) ubvPublish(ubvSmoothed);
}

static void UBVFeedSamples(const float *samples, int count) {
    if (!samples || count <= 0 || !atomic_load(&ubvEnabled)) return;
    int offset = 0;
    while (offset < count) {
        int chunk = MIN(count - offset, UBV_WINDOW - ubvRingWrite);
        memcpy(ubvRing + ubvRingWrite, samples + offset, chunk * sizeof(float));
        ubvRingWrite = (ubvRingWrite + chunk) % UBV_WINDOW;
        ubvRingCount = MIN(UBV_WINDOW, ubvRingCount + chunk);
        ubvSinceInfer += chunk;
        offset += chunk;
        if (ubvSinceInfer >= 12000) {
            ubvSinceInfer = 0;
            double wall = ubvNow();
            if (wall - ubvLastInferWall >= 0.55 && ubvRingCount >= 2400) {
                double rms = ubvRingRms(8000);
                if (rms >= 0.06) {
                    ubvLastInferWall = wall;
                    ubvAnalyzeRing();
                }
            }
        }
    }
}

typedef struct {
    void *bytes;
    UInt32 length;
    UInt32 channels;
    UInt32 packets;
    AudioStreamPacketDescription *descs;
    bool consumed;
} UBVInputCtx;

static OSStatus UBVInputProc(AudioConverterRef converter, UInt32 *ioNumberPackets,
                             AudioBufferList *ioData, AudioStreamPacketDescription **desc,
                             void *userData) {
    (void)converter;
    UBVInputCtx *ctx = (UBVInputCtx *)userData;
    if (ctx->consumed || ioData->mNumberBuffers == 0) {
        *ioNumberPackets = 0;
        return noErr;
    }
    ctx->consumed = true;
    ioData->mBuffers[0].mData = ctx->bytes;
    ioData->mBuffers[0].mDataByteSize = ctx->length;
    ioData->mBuffers[0].mNumberChannels = ctx->channels;
    *ioNumberPackets = ctx->packets;
    if (desc) *desc = ctx->descs;
    return noErr;
}

@interface UBVoiceDecoder : NSObject
- (NSData *)decode:(CMSampleBufferRef)sb;
@end

@implementation UBVoiceDecoder {
    AudioConverterRef _converter;
    AudioStreamBasicDescription _inFormat;
    float *_decoded;
    size_t _capacity;
}

- (void)dealloc {
    if (_converter) AudioConverterDispose(_converter);
    free(_decoded);
}

- (BOOL)ensureConverter:(CMAudioFormatDescriptionRef)fmt {
    const AudioStreamBasicDescription *asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fmt);
    if (!asbd || asbd->mChannelsPerFrame == 0) return NO;
    if (_converter && memcmp(&_inFormat, asbd, sizeof(_inFormat)) == 0) return YES;
    if (_converter) { AudioConverterDispose(_converter); _converter = NULL; }
    _inFormat = *asbd;
    AudioStreamBasicDescription out = {0};
    out.mSampleRate = UBV_SR;
    out.mFormatID = kAudioFormatLinearPCM;
    out.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    out.mBytesPerPacket = sizeof(float);
    out.mFramesPerPacket = 1;
    out.mBytesPerFrame = sizeof(float);
    out.mChannelsPerFrame = 1;
    out.mBitsPerChannel = 32;
    if (AudioConverterNew(&_inFormat, &out, &_converter) != noErr) {
        _converter = NULL;
        return NO;
    }
    size_t cookieSize = 0;
    const void *cookie = CMAudioFormatDescriptionGetMagicCookie(fmt, &cookieSize);
    if (cookie && cookieSize <= UINT32_MAX) {
        AudioConverterSetProperty(_converter, kAudioConverterDecompressionMagicCookie,
                                  (UInt32)cookieSize, cookie);
    }
    return YES;
}

- (NSData *)decode:(CMSampleBufferRef)sb {
    CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sb);
    if (!fmt || ![self ensureConverter:(CMAudioFormatDescriptionRef)fmt]) return nil;
    CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sb);
    if (!block) return nil;
    size_t contiguousLength = 0;
    size_t length = 0;
    char *bytes = NULL;
    if (CMBlockBufferGetDataPointer(block, 0, &contiguousLength, &length, &bytes) != kCMBlockBufferNoErr ||
        length == 0 || length > UINT32_MAX) return nil;
    if (!_decoded) {
        _capacity = UBV_SR;
        _decoded = calloc(_capacity, sizeof(float));
    }
    if (!_decoded) return nil;
    UInt32 frames = (UInt32)_capacity;
    AudioBufferList out = {0};
    out.mNumberBuffers = 1;
    out.mBuffers[0].mNumberChannels = 1;
    out.mBuffers[0].mDataByteSize = frames * sizeof(float);
    out.mBuffers[0].mData = _decoded;
    CMItemCount packetCount = CMSampleBufferGetNumSamples(sb);
    if (packetCount <= 0) packetCount = 1;
    AudioStreamPacketDescription descs[64];
    AudioStreamPacketDescription *packetDescriptions = NULL;
    if (_inFormat.mFormatID == kAudioFormatLinearPCM) {
        UInt32 bytesPerPacket = _inFormat.mBytesPerPacket;
        if ((_inFormat.mFormatFlags & kAudioFormatFlagIsNonInterleaved) ||
            !bytesPerPacket || length % bytesPerPacket ||
            length / bytesPerPacket != (size_t)packetCount) return nil;
    } else {
        if (packetCount > 64) return nil;
        size_t offset = 0;
        for (CMItemCount i = 0; i < packetCount; i++) {
            size_t packetSize = CMSampleBufferGetSampleSize(sb, i);
            if (!packetSize && packetCount == 1) packetSize = length;
            if (!packetSize || packetSize > length - offset) return nil;
            descs[i] = (AudioStreamPacketDescription){ (SInt64)offset, 0, (UInt32)packetSize };
            offset += packetSize;
        }
        if (offset != length) return nil;
        packetDescriptions = descs;
    }
    __attribute__((objc_precise_lifetime)) NSMutableData *contiguousCopy = nil;
    if (contiguousLength < length) {
        contiguousCopy = [NSMutableData dataWithLength:length];
        bytes = contiguousCopy.mutableBytes;
        if (!bytes || CMBlockBufferCopyDataBytes(block, 0, length, bytes) != kCMBlockBufferNoErr) return nil;
    }
    UBVInputCtx ctx = { bytes, (UInt32)length, _inFormat.mChannelsPerFrame,
                        (UInt32)packetCount, packetDescriptions, false };
    if (_inFormat.mFormatID == kAudioFormatOpus) AudioConverterReset(_converter);
    OSStatus status = AudioConverterFillComplexBuffer(_converter, UBVInputProc, &ctx,
                                                      &frames, &out, NULL);
    if (status != noErr || frames == 0) return nil;
    return [NSData dataWithBytes:_decoded length:frames * sizeof(float)];
}
@end

static const char UBVDecoderKey;
static void (*UBOrigEnqueue)(id, SEL, CMSampleBufferRef);
static void (*UBOrigFlush)(id, SEL);
static void (*UBOrigFlushFrom)(id, SEL, CMTime, void (^)(BOOL));
static atomic_int ubvPending;
static int ubvInstalled;
static int ubvSawAudio;

static void UBVEnqueue(id renderer, SEL selector, CMSampleBufferRef buffer) {
    if (UBOrigEnqueue) UBOrigEnqueue(renderer, selector, buffer);
    if (!atomic_load(&ubvEnabled) || !buffer) return;
    if (atomic_load(&ubvPending) > 96) return;
    UBVoiceDecoder *decoder;
    @synchronized (renderer) {
        decoder = objc_getAssociatedObject(renderer, &UBVDecoderKey);
        if (!decoder) {
            decoder = [UBVoiceDecoder new];
            objc_setAssociatedObject(renderer, &UBVDecoderKey, decoder, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
    }
    if (!decoder) return;
    atomic_fetch_add(&ubvPending, 1);
    CFRetain(buffer);
    dispatch_async(ubvQueue, ^{ @autoreleasepool {
        NSData *pcm = [decoder decode:buffer];
        CFRelease(buffer);
        atomic_fetch_sub(&ubvPending, 1);
        if (pcm.length >= sizeof(float)) UBVFeedSamples(pcm.bytes, (int)(pcm.length / sizeof(float)));
    }});
    if (!ubvSawAudio) {
        ubvSawAudio = 1;
        NSLog(@"UniversalBlur voice audio buffers received");
    }
}

static void UBVResetAudioState(void) {
    ubvRingWrite = ubvRingCount = ubvSinceInfer = 0;
    ubvHaveEstimate = 0;
    ubvSmoothed = 0.5;
    ubvLastInferWall = 0;
    ubvInitSign = ubvInitCount = 0;
    UBVoiceReset();
}

void UBVoiceRestart(void) {
    dispatch_async(ubvQueue, ^{ UBVResetAudioState(); });
}

static void UBVFlush(id renderer, SEL selector) {
    dispatch_async(ubvQueue, ^{ UBVResetAudioState(); });
    if (UBOrigFlush) UBOrigFlush(renderer, selector);
}

static void UBVFlushFromSourceTime(id renderer, SEL selector, CMTime time, void (^completion)(BOOL)) {
    dispatch_async(ubvQueue, ^{ UBVResetAudioState(); });
    if (UBOrigFlushFrom) UBOrigFlushFrom(renderer, selector, time, completion);
}

void UBVoiceSetActive(int active) {
    atomic_store(&ubvEnabled, active ? true : false);
    if (!active) {
        dispatch_async(ubvQueue, ^{ UBVResetAudioState(); });
    }
}

void UBVoiceInstall(void) {
    if (ubvInstalled) return;
    ubvInstalled = 1;
    ubvQueue = dispatch_queue_create("UniversalBlur.voice", DISPATCH_QUEUE_SERIAL);
    atomic_init(&ubvEnabled, false);
    atomic_init(&ubvPending, 0);
    Class cls = NSClassFromString(@"AVSampleBufferAudioRenderer");
    if (!cls) return;
    Method enqueue = class_getInstanceMethod(cls, @selector(enqueueSampleBuffer:));
    Method flush = class_getInstanceMethod(cls, @selector(flush));
    if (enqueue) {
        UBOrigEnqueue = (void *)method_getImplementation(enqueue);
        method_setImplementation(enqueue, (IMP)UBVEnqueue);
    }
    if (flush) {
        UBOrigFlush = (void *)method_getImplementation(flush);
        method_setImplementation(flush, (IMP)UBVFlush);
    }
    Method partial = class_getInstanceMethod(cls, @selector(flushFromSourceTime:completionHandler:));
    if (partial) {
        UBOrigFlushFrom = (void *)method_getImplementation(partial);
        method_setImplementation(partial, (IMP)UBVFlushFromSourceTime);
    }
    NSLog(@"UniversalBlur voice hook installed");
}
#endif
