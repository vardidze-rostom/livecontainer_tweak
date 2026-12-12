#import <AudioToolbox/AudioToolbox.h>
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <os/lock.h>
#import <dlfcn.h>
#import <stdatomic.h>

#import "DeepFilterBridge.h"
#import "MusicFilter.h"

#pragma mark - Model

static dispatch_queue_t MKModelQueue;
static id<MKDeepFilterModel> MKModel; // Accessed only on MKModelQueue.
static atomic_bool MKModelReady;
static atomic_uint MKFilterState; // The low bit enables filtering. Other bits identify the stream generation.

static void MKLoadModel(void) {
    MKModel = LCLoadModel();
    atomic_store(&MKModelReady, MKModel != nil);
}

void LCInstagramSetEnabled(BOOL enabled) {
    unsigned previous = atomic_load(&MKFilterState);
    if ((previous & 1u) != enabled) {
        atomic_store(&MKFilterState, ((previous & ~1u) + 2u) | enabled);
    }
    if (enabled && !atomic_load(&MKModelReady)) {
        dispatch_async(MKModelQueue, ^{
            if (!MKModel) MKLoadModel();
        });
    }
}

#pragma mark - Streaming PCM

typedef struct {
    float left;
    float right;
} MKStereoFrame;

// Each ring is protected by the stream lock. The render callback never waits for it.
typedef struct {
    MKStereoFrame *samples;
    NSUInteger capacity;
    NSUInteger read;
    NSUInteger count;
} MKRing;

static void MKReadRing(MKRing *ring, MKStereoFrame *output, NSUInteger count) {
    NSUInteger first = MIN(count, ring->capacity - ring->read);
    memcpy(output, ring->samples + ring->read, first * sizeof(*output));
    memcpy(output + first, ring->samples, (count - first) * sizeof(*output));
    ring->read = (ring->read + count) % ring->capacity;
    ring->count -= count;
}

static void MKWriteRing(MKRing *ring, const MKStereoFrame *input, NSUInteger count) {
    NSUInteger write = (ring->read + ring->count) % ring->capacity;
    NSUInteger first = MIN(count, ring->capacity - write);
    memcpy(ring->samples + write, input, first * sizeof(*input));
    memcpy(ring->samples, input + first, (count - first) * sizeof(*input));
    ring->count += count;
}

@interface MKStream : NSObject
- (instancetype)initWithFormat:(AudioStreamBasicDescription)format maxFrames:(UInt32)maxFrames;
- (void)render:(AudioBufferList *)io frames:(UInt32)frames flags:(AudioQueueProcessingTapFlags)flags;
- (void)requestReset;
@end

@implementation MKStream {
    os_unfair_lock _lock;
    MKRing _input;
    MKRing _output;
    MKStereoFrame *_renderBuffer;
    MKStereoFrame *_workerBuffer;
    NSUInteger _maxFrames;
    NSUInteger _batchFrames;
    NSUInteger _primeFrames;
    unsigned _filterState;
    unsigned _epoch;
    unsigned _workerEpoch;
    BOOL _primed;
    BOOL _reportedPlayback;
    BOOL _pendingPlaybackReport;
    BOOL _reportedError;
    BOOL _planar;
    UInt32 _channels;
    atomic_bool _resetRequested;
    dispatch_source_t _work;
    AVAudioFormat *_nativeFormat;
    AVAudioFormat *_modelFormat;
    AVAudioConverter *_up;
    AVAudioConverter *_down;
    id<MKDeepFilterSession> _session;
}

- (instancetype)initWithFormat:(AudioStreamBasicDescription)format maxFrames:(UInt32)maxFrames {
    BOOL planar = (format.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
    UInt32 channels = format.mChannelsPerFrame;
    if (format.mFormatID != kAudioFormatLinearPCM ||
        !(format.mFormatFlags & kAudioFormatFlagIsFloat) ||
        (format.mFormatFlags & kAudioFormatFlagIsBigEndian) ||
        format.mBitsPerChannel != 32 || channels < 1 || channels > 2 ||
        format.mBytesPerFrame != sizeof(float) * (planar ? 1 : channels) ||
        format.mSampleRate < 8000 || format.mSampleRate > 192000 ||
        !maxFrames || maxFrames > 16384) return nil;

    if (!(self = [super init])) return nil;
    _lock = OS_UNFAIR_LOCK_INIT;
    _planar = planar;
    _channels = channels;
    _maxFrames = maxFrames;
    _batchFrames = MAX(maxFrames, (UInt32)(format.mSampleRate * 0.02));
    _primeFrames = MAX(maxFrames, (UInt32)(format.mSampleRate * 0.06));
    _input.capacity = _output.capacity = MAX(4 * _batchFrames, (NSUInteger)(format.mSampleRate * 0.25));
    _input.samples = calloc(_input.capacity, sizeof(MKStereoFrame));
    _output.samples = calloc(_output.capacity, sizeof(MKStereoFrame));
    _renderBuffer = calloc(_maxFrames, sizeof(MKStereoFrame));
    _workerBuffer = calloc(_batchFrames, sizeof(MKStereoFrame));
    if (!_input.samples || !_output.samples || !_renderBuffer || !_workerBuffer) return nil;

    _nativeFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                   sampleRate:format.mSampleRate channels:2 interleaved:YES];
    _modelFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                  sampleRate:48000 channels:2 interleaved:YES];
    if (format.mSampleRate != 48000) {
        _up = [[AVAudioConverter alloc] initFromFormat:_nativeFormat toFormat:_modelFormat];
        _down = [[AVAudioConverter alloc] initFromFormat:_modelFormat toFormat:_nativeFormat];
        if (!_up || !_down) return nil;
        _up.primeMethod = AVAudioConverterPrimeMethod_None;
        _down.primeMethod = AVAudioConverterPrimeMethod_None;
    }

    _work = dispatch_source_create(DISPATCH_SOURCE_TYPE_DATA_ADD, 0, 0, MKModelQueue);
    __weak MKStream *weakSelf = self;
    dispatch_source_set_event_handler(_work, ^{ [weakSelf processPendingAudio]; });
    dispatch_resume(_work);
    return self;
}

- (void)dealloc {
    if (_work) dispatch_source_cancel(_work);
    free(_input.samples);
    free(_output.samples);
    free(_renderBuffer);
    free(_workerBuffer);
}

- (void)requestReset {
    atomic_store(&_resetRequested, true);
}

- (void)resetRings {
    _input.count = _output.count = 0;
    _primed = NO;
    _epoch++;
}

- (void)render:(AudioBufferList *)io frames:(UInt32)frames flags:(AudioQueueProcessingTapFlags)flags {
    if (flags & kAudioQueueProcessingTap_StartOfStream) [self requestReset];
    unsigned state = atomic_load(&MKFilterState);
    if (!(state & 1u) || !atomic_load(&MKModelReady)) return;
    if (!io || !frames || frames > _maxFrames || io->mNumberBuffers != (_planar ? _channels : 1)) return;

    AudioBuffer *left = &io->mBuffers[0];
    AudioBuffer *right = _planar && _channels == 2 ? &io->mBuffers[1] : left;
    NSUInteger stride = _planar ? 1 : _channels;
    if (!left->mData || left->mDataByteSize < frames * stride * sizeof(float) ||
        !right->mData || right->mDataByteSize < frames * sizeof(float)) return;

    if (!os_unfair_lock_trylock(&_lock)) {
        [self requestReset];
        return;
    }
    BOOL reset = atomic_exchange(&_resetRequested, false);
    if (_filterState != state || reset || _input.capacity - _input.count < frames) {
        _filterState = state;
        [self resetRings];
    }

    float *leftSamples = left->mData;
    float *rightSamples = right->mData;
    UInt32 rightOffset = !_planar && _channels == 2 ? 1 : 0;
    for (UInt32 i = 0; i < frames; i++) {
        _renderBuffer[i] = (MKStereoFrame){leftSamples[i * stride],
                                           rightSamples[i * stride + rightOffset]};
    }
    MKWriteRing(&_input, _renderBuffer, frames);
    if (_primed && _output.count < frames) _primed = NO;
    if (_output.count >= MAX(_primeFrames, frames)) _primed = YES;
    BOOL useFiltered = _primed;
    if (useFiltered) {
        MKReadRing(&_output, _renderBuffer, frames);
        if (!_reportedPlayback) {
            _reportedPlayback = YES;
            _pendingPlaybackReport = YES;
        }
    }
    os_unfair_lock_unlock(&_lock);

    if (useFiltered && atomic_load(&MKFilterState) == state) {
        for (UInt32 i = 0; i < frames; i++) {
            leftSamples[i * stride] = _renderBuffer[i].left;
            rightSamples[i * stride + rightOffset] = _renderBuffer[i].right;
        }
    }
    dispatch_source_merge_data(_work, 1);
}

static AVAudioPCMBuffer *MKConvert(AVAudioConverter *converter, AVAudioPCMBuffer *input,
                                   NSError **error) {
    if (!converter) return input;
    double ratio = converter.outputFormat.sampleRate / input.format.sampleRate;
    AVAudioFrameCount capacity = (AVAudioFrameCount)ceil(input.frameLength * ratio) + 128;
    AVAudioPCMBuffer *output = [[AVAudioPCMBuffer alloc] initWithPCMFormat:converter.outputFormat
                                                           frameCapacity:capacity];
    __block BOOL provided = NO;
    AVAudioConverterOutputStatus status = [converter convertToBuffer:output error:error
        withInputFromBlock:^AVAudioBuffer *(__unused AVAudioPacketCount count, AVAudioConverterInputStatus *status) {
            *status = provided ? AVAudioConverterInputStatus_NoDataNow : AVAudioConverterInputStatus_HaveData;
            if (provided) return nil;
            provided = YES;
            return input;
        }];
    return status == AVAudioConverterOutputStatus_Error ? nil : output;
}

- (AVAudioPCMBuffer *)filterFrames:(NSUInteger)count error:(NSError **)error {
    AVAudioPCMBuffer *native = [[AVAudioPCMBuffer alloc] initWithPCMFormat:_nativeFormat
                                                            frameCapacity:(AVAudioFrameCount)count];
    native.frameLength = (AVAudioFrameCount)count;
    memcpy(native.mutableAudioBufferList->mBuffers[0].mData, _workerBuffer, count * sizeof(MKStereoFrame));
    AVAudioPCMBuffer *modelInput = MKConvert(_up, native, error);
    if (!modelInput || !modelInput.frameLength) return modelInput;

    if (!_session) _session = [MKModel makeSessionAndReturnError:error];
    const AudioBuffer *input = &modelInput.audioBufferList->mBuffers[0];
    NSData *filtered = [_session pushStereo:[NSData dataWithBytes:input->mData length:input->mDataByteSize]
                                      error:error];
    if (!filtered) return nil;
    AVAudioFrameCount frames = (AVAudioFrameCount)(filtered.length / sizeof(MKStereoFrame));
    if (!frames) {
        modelInput.frameLength = 0;
        return modelInput;
    }
    AVAudioPCMBuffer *modelOutput = [[AVAudioPCMBuffer alloc] initWithPCMFormat:_modelFormat
                                                                frameCapacity:frames];
    modelOutput.frameLength = frames;
    memcpy(modelOutput.mutableAudioBufferList->mBuffers[0].mData, filtered.bytes,
           frames * sizeof(MKStereoFrame));
    return MKConvert(_down, modelOutput, error);
}

- (void)processPendingAudio {
    os_unfair_lock_lock(&_lock);
    unsigned state = _filterState;
    unsigned epoch = _epoch;
    NSUInteger count = MIN(_input.count, _batchFrames);
    BOOL report = _pendingPlaybackReport;
    _pendingPlaybackReport = NO;
    if (count) MKReadRing(&_input, _workerBuffer, count);
    os_unfair_lock_unlock(&_lock);

    if (report) MKLogStr(@"DeepFilterNet PCM written to the Reel audio output");
    if (!count || state != atomic_load(&MKFilterState)) return;
    if (_workerEpoch != epoch) {
        _workerEpoch = epoch;
        _session = nil;
        [_up reset];
        [_down reset];
    }

    NSError *error = nil;
    AVAudioPCMBuffer *filtered = [self filterFrames:count error:&error];
    if (!filtered) {
        if (!_reportedError) {
            _reportedError = YES;
            MKLogStr([NSString stringWithFormat:@"DeepFilterNet stream failed: %@", error.localizedDescription]);
        }
        [self requestReset];
        return;
    }
    os_unfair_lock_lock(&_lock);
    if (_epoch == epoch && filtered.frameLength <= _output.capacity - _output.count && filtered.frameLength) {
        MKWriteRing(&_output, filtered.audioBufferList->mBuffers[0].mData, filtered.frameLength);
    }
    BOOL more = _input.count != 0;
    os_unfair_lock_unlock(&_lock);
    if (more) dispatch_source_merge_data(_work, 1);
}

@end

#pragma mark - Instagram's FNF audio output

static os_unfair_lock MKStreamsLock = OS_UNFAIR_LOCK_INIT;
static CFMutableDictionaryRef MKStreams;
static uintptr_t MKNextStream;
static char MKStreamLeaseKey;
// Instagram 458.0.0 strips this class's ivar metadata. _newOutputWithStreamDescription:
// passes self + 8 as AudioQueueNewOutput's out-parameter in this build.
static const ptrdiff_t MKQueueOffset = 8;

@interface MKStreamLease : NSObject
@property (nonatomic) uintptr_t token;
@end

@implementation MKStreamLease
- (void)dealloc {
    os_unfair_lock_lock(&MKStreamsLock);
    CFDictionaryRemoveValue(MKStreams, (const void *)_token);
    os_unfair_lock_unlock(&MKStreamsLock);
}
@end

static MKStream *MKStreamForToken(const void *token, BOOL mayWait) {
    if (mayWait) os_unfair_lock_lock(&MKStreamsLock);
    else if (!os_unfair_lock_trylock(&MKStreamsLock)) return nil;
    MKStream *stream = (__bridge MKStream *)CFDictionaryGetValue(MKStreams, token);
    os_unfair_lock_unlock(&MKStreamsLock);
    return stream;
}

static void MKAudioTap(void *token, AudioQueueProcessingTapRef tap, UInt32 requested,
                       AudioTimeStamp *time, AudioQueueProcessingTapFlags *flags,
                       UInt32 *frames, AudioBufferList *io) {
    *frames = 0;
    if (AudioQueueProcessingTapGetSourceAudio(tap, requested, time, flags, frames, io) != noErr) return;
    @autoreleasepool {
        [MKStreamForToken(token, NO) render:io frames:*frames flags:*flags];
    }
}

static OSStatus (*MKOriginalNewOutput)(id, SEL, AudioStreamBasicDescription);
static void (*MKOriginalReset)(id, SEL);
static void (*MKOriginalFlush)(id, SEL);
static void (*MKOriginalInvalidate)(id, SEL);

static OSStatus MKNewOutput(id wrapper, SEL cmd, AudioStreamBasicDescription format) {
    OSStatus status = MKOriginalNewOutput(wrapper, cmd, format);
    if (status != noErr) return status;
    AudioQueueRef queue = *(AudioQueueRef *)((char *)(__bridge void *)wrapper + MKQueueOffset);
    if (!queue) return status;

    os_unfair_lock_lock(&MKStreamsLock);
    uintptr_t token = ++MKNextStream;
    os_unfair_lock_unlock(&MKStreamsLock);
    AudioQueueProcessingTapRef tap = NULL;
    AudioStreamBasicDescription pcm = {0};
    UInt32 maxFrames = 0;
    OSStatus tapStatus = AudioQueueProcessingTapNew(queue, MKAudioTap, (void *)token,
        kAudioQueueProcessingTap_PostEffects, &maxFrames, &pcm, &tap);
    MKStream *stream = tapStatus == noErr ? [[MKStream alloc] initWithFormat:pcm maxFrames:maxFrames] : nil;
    if (!stream) {
        if (tap) AudioQueueProcessingTapDispose(tap);
        MKLogStr([NSString stringWithFormat:@"FNF PCM tap unavailable (%d, %.0f Hz, %u ch, flags=0x%x, %u bits)",
                   (int)tapStatus, pcm.mSampleRate, pcm.mChannelsPerFrame, pcm.mFormatFlags, pcm.mBitsPerChannel]);
        return status;
    }

    MKStreamLease *lease = [MKStreamLease new];
    lease.token = token;
    os_unfair_lock_lock(&MKStreamsLock);
    CFDictionarySetValue(MKStreams, (const void *)token, (__bridge const void *)stream);
    os_unfair_lock_unlock(&MKStreamsLock);
    objc_setAssociatedObject(wrapper, &MKStreamLeaseKey, lease, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    MKLogStr([NSString stringWithFormat:@"FNF PCM tap connected (%.0f Hz, %u ch, flags=0x%x, %u frames)",
              pcm.mSampleRate, pcm.mChannelsPerFrame, pcm.mFormatFlags, maxFrames]);
    return status;
}

static void MKResetStream(id wrapper) {
    MKStreamLease *lease = objc_getAssociatedObject(wrapper, &MKStreamLeaseKey);
    if (lease) [MKStreamForToken((const void *)lease.token, YES) requestReset];
}

static void MKReset(id wrapper, SEL cmd) {
    MKResetStream(wrapper);
    MKOriginalReset(wrapper, cmd);
}

static void MKFlush(id wrapper, SEL cmd) {
    MKResetStream(wrapper);
    MKOriginalFlush(wrapper, cmd);
}

static void MKInvalidate(id wrapper, SEL cmd) {
    objc_setAssociatedObject(wrapper, &MKStreamLeaseKey, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    MKOriginalInvalidate(wrapper, cmd);
}

BOOL LCInstallInstagramAudio(void) {
    Class cls = NSClassFromString(@"FNFCoreAudioWrapper");
    Method newOutput = class_getInstanceMethod(cls, NSSelectorFromString(@"_newOutputWithStreamDescription:"));
    if (!newOutput) {
        MKLogStr(@"FNFCoreAudioWrapper output method missing");
        return NO;
    }
    if (![[NSBundle.mainBundle objectForInfoDictionaryKey:@"CFBundleShortVersionString"]
            isEqualToString:@"458.0.0"] ||
        class_getInstanceSize(cls) != 208 ||
        strcmp(method_getTypeEncoding(newOutput), "i56@0:8{AudioStreamBasicDescription=dIIIIIIII}16") != 0) {
        MKLogStr(@"FNFCoreAudioWrapper layout does not match Instagram 458.0.0");
        return NO;
    }

    MKModelQueue = dispatch_queue_create("lc.music.instagram", DISPATCH_QUEUE_SERIAL);
    MKStreams = CFDictionaryCreateMutable(NULL, 0, NULL, &kCFTypeDictionaryValueCallBacks);
    MKOriginalNewOutput = (void *)method_getImplementation(newOutput);
    method_setImplementation(newOutput, (IMP)MKNewOutput);

    struct { const char *selector; void (**original)(id, SEL); IMP replacement; } hooks[] = {
        { "reset", &MKOriginalReset, (IMP)MKReset },
        { "flush", &MKOriginalFlush, (IMP)MKFlush },
        { "invalidate", &MKOriginalInvalidate, (IMP)MKInvalidate },
    };
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++) {
        Method method = class_getInstanceMethod(cls, sel_registerName(hooks[i].selector));
        if (!method) continue;
        *hooks[i].original = (void *)method_getImplementation(method);
        method_setImplementation(method, hooks[i].replacement);
    }
    MKLogStr(@"FNFCoreAudioWrapper PCM output hook installed");
    return YES;
}
