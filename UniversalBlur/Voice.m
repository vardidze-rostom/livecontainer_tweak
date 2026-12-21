#import <TargetConditionals.h>
#import "Voice.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#if !TARGET_OS_OSX || defined(UBV_TEST_PIPELINE)
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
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
            mean += vals[t];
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

#if TARGET_OS_OSX && !defined(UBV_TEST_PIPELINE)
void UBVoiceInstall(void) {}
void UBVoiceSetActive(int active) { (void)active; }
double UBVoiceForFrame(CMTimebaseRef timebase, double pts) {
    (void)timebase; (void)pts;
    return NAN;
}
#ifndef UBV_HAVE_MODEL
float UBVoiceClassifySamples(const float *samples, int count, float *logitOut) {
    (void)samples; (void)count;
    if (logitOut) *logitOut = 0.0f;
    return 0.5f;
}
#endif
#else
static atomic_bool ubvEnabled;
static dispatch_queue_t ubvQueue;

// YouTube can enqueue over four seconds of audio before a frame appears.
// Keep the most recent windows (including silence) in presentation order.
typedef struct { double end, female; } UBVEstimate;
enum { UBVHistorySize = 16, UBVStep = 12000 };
typedef struct { UBVEstimate estimates[UBVHistorySize]; int count; } UBVHistory;

static void ubvRecord(UBVHistory *h, double end, double female) {
    if (h->count && end <= h->estimates[0].end) h->count = 0;
    int keep = MIN(h->count, UBVHistorySize - 1);
    memmove(h->estimates + 1, h->estimates, keep * sizeof(UBVEstimate));
    h->estimates[0] = (UBVEstimate){end, female};
    h->count = keep + 1;
}

static double ubvEstimateAt(const UBVHistory *h, double pts) {
    for (int i = 0; i + 1 < h->count; i++) {
        UBVEstimate a = h->estimates[i], b = h->estimates[i + 1];
        if (a.end > pts) continue;
        if (pts - a.end > 1.0 || a.end - b.end > 1.0) return NAN;
        if ((a.female <= .25 && b.female <= .25) ||
            (a.female >= .75 && b.female >= .75)) return (a.female + b.female) / 2;
        return NAN;
    }
    return NAN;
}

@class UBVoiceDecoder;
static NSMapTable<AVSampleBufferAudioRenderer *, UBVoiceDecoder *> *ubvDecoders;

// Sibling audio and video timebases have distinct identities, but share
// their synchronizer's source timebase. Never match on timestamps alone.
static id ubvSource(CMTimebaseRef timebase) {
    return timebase ? CFBridgingRelease(CMTimebaseCopySourceTimebase(timebase)) : nil;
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

@interface UBVoiceDecoder : NSObject {
@public
    UBVHistory history;  // Protected by the same lock as ubvDecoders.
}
@property(nonatomic,strong) id source;
- (void)consume:(CMSampleBufferRef)buffer;
@end

double UBVoiceForFrame(CMTimebaseRef timebase, double pts) {
    if (!atomic_load(&ubvEnabled) || !isfinite(pts)) return NAN;
    id source = ubvSource(timebase);
    if (!source) return NAN;
    double result = NAN;
    @synchronized (ubvDecoders) {
        for (UBVoiceDecoder *decoder in ubvDecoders.objectEnumerator) {
            if (decoder.source != source) continue;
            double p = ubvEstimateAt(&decoder->history, pts);
            if (!isfinite(p)) continue;
            if (isfinite(result) && (p < .5) != (result < .5)) return NAN;
            result = p;
        }
    }
    return result;
}

@implementation UBVoiceDecoder {
    AudioConverterRef _converter;
    AudioStreamBasicDescription _inFormat;
    float *_decoded;
    size_t _capacity;
    // Only the serial voice queue accesses the per-renderer PCM window.
    float *_window;
    int _count, _sinceInfer;
    double _end;
}

- (void)dealloc {
    if (_converter) AudioConverterDispose(_converter);
    free(_decoded);
    free(_window);
}

- (void)feed:(const float *)samples count:(int)count pts:(double)pts {
    if (!_window) _window = calloc(UBV_WINDOW, sizeof(float));
    if (!_window) return;
    if (_count && fabs(pts - _end) > .10) {
        _count = _sinceInfer = 0;
        @synchronized (ubvDecoders) { history.count = 0; }
    }
    for (int offset = 0; offset < count; ) {
        int chunk = MIN(count - offset, UBVStep - _sinceInfer);
        if (_count + chunk > UBV_WINDOW) {
            // Evict one hop at a time, even for tiny renderer packets.
            memmove(_window, _window + UBVStep, (UBV_WINDOW - UBVStep) * sizeof(float));
            _count -= UBVStep;
        }
        memcpy(_window + _count, samples + offset, chunk * sizeof(float));
        _count += chunk;
        _sinceInfer += chunk;
        offset += chunk;
        _end = pts + (double)offset / UBV_SR;
        if (_sinceInfer < UBVStep) continue;
        _sinceInfer = 0;
        double power = 0;
        for (int i = _count - 8000; i < _count; i++) {
            double sample = _window[i];
            power += sample * sample;
        }
        double prob = power >= 8000 * .06 * .06 ?
            UBVoiceClassifySamples(_window, _count, NULL) : NAN;
        @synchronized (ubvDecoders) { ubvRecord(&history, _end, prob); }
    }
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
    return [NSData dataWithBytesNoCopy:_decoded length:frames * sizeof(float) freeWhenDone:NO];
}

- (void)consume:(CMSampleBufferRef)buffer {
    double pts = CMTimeGetSeconds(CMSampleBufferGetOutputPresentationTimeStamp(buffer));
    if (!isfinite(pts)) return;
    NSData *pcm = [self decode:buffer];
    if (pcm.length) [self feed:pcm.bytes count:(int)(pcm.length / sizeof(float)) pts:pts];
}
@end

static void (*UBOrigEnqueue)(id, SEL, CMSampleBufferRef);
static void (*UBOrigFlush)(id, SEL);
static void (*UBOrigFlushFrom)(id, SEL, CMTime, void (^)(BOOL));
static atomic_int ubvPending;
static int ubvInstalled;

static void UBVEnqueue(AVSampleBufferAudioRenderer *renderer, SEL selector, CMSampleBufferRef buffer) {
    if (UBOrigEnqueue) UBOrigEnqueue(renderer, selector, buffer);
    if (!atomic_load(&ubvEnabled) || !buffer || atomic_load(&ubvPending) > 96) return;
    id source = ubvSource(renderer.timebase);
    if (!source) return;
    UBVoiceDecoder *decoder;
    @synchronized (ubvDecoders) {
        if (!atomic_load(&ubvEnabled)) return;
        decoder = [ubvDecoders objectForKey:renderer];
        if (decoder.source != source) {
            decoder = [UBVoiceDecoder new];
            decoder.source = source;
            [ubvDecoders setObject:decoder forKey:renderer];
        }
    }
    atomic_fetch_add(&ubvPending, 1);
    CFRetain(buffer);
    dispatch_async(ubvQueue, ^{ @autoreleasepool {
        if (atomic_load(&ubvEnabled)) [decoder consume:buffer];
        CFRelease(buffer);
        atomic_fetch_sub(&ubvPending, 1);
    }});
}

// In-flight work only retains the detached decoder. A flush for another
// renderer (e.g. a preloaded Short) cannot erase the current estimates.
static void UBVFlush(id renderer, SEL selector) {
    @synchronized (ubvDecoders) { [ubvDecoders removeObjectForKey:renderer]; }
    if (UBOrigFlush) UBOrigFlush(renderer, selector);
}

static void UBVFlushFromSourceTime(id renderer, SEL selector, CMTime time, void (^completion)(BOOL)) {
    @synchronized (ubvDecoders) { [ubvDecoders removeObjectForKey:renderer]; }
    if (UBOrigFlushFrom) UBOrigFlushFrom(renderer, selector, time, completion);
}

void UBVoiceSetActive(int active) {
    if (atomic_exchange(&ubvEnabled, active != 0) && !active) {
        @synchronized (ubvDecoders) { [ubvDecoders removeAllObjects]; }
    }
}

void UBVoiceInstall(void) {
    if (ubvInstalled) return;
    ubvInstalled = 1;
    ubvDecoders = [NSMapTable weakToStrongObjectsMapTable];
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
