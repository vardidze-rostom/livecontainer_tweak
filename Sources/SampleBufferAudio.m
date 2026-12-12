#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <objc/runtime.h>
#import "MusicFilter.h"

static const NSUInteger kOutChannels = 2;
static const double kOutRate = 48000;
static const NSUInteger kStereoFrameBytes = 2 * sizeof(float);
static const NSUInteger kMaxQueuedPCMBytes = 4 * 48000 * 2 * sizeof(float);
static const NSUInteger kMaxCachedBuffers = 4096;
static const NSUInteger kMaxCachedBytes = 8 * 1024 * 1024;
static void (*MKOrigEnqueue)(id, SEL, CMSampleBufferRef);
static void (*MKOrigFlush)(id, SEL);
static void (*MKOrigFlushFromSourceTime)(id, SEL, CMTime, void (^)(BOOL));
static const char MKRendererKey;
static const char MKSynchronizerKey;
static void (*MKOrigAddRenderer)(id, SEL, id);

@interface MKRendererClock : NSObject
@property(nonatomic, weak) AVSampleBufferRenderSynchronizer *synchronizer;
@end
@implementation MKRendererClock
@end

static void MKAddRenderer(AVSampleBufferRenderSynchronizer *synchronizer, SEL selector, id renderer) {
    if ([renderer isKindOfClass:AVSampleBufferAudioRenderer.class]) {
        MKRendererClock *clock = [MKRendererClock new];
        clock.synchronizer = synchronizer;
        objc_setAssociatedObject(renderer, &MKSynchronizerKey, clock, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    MKOrigAddRenderer(synchronizer, selector, renderer);
}
static dispatch_queue_t MKModelQueue;
static NSHashTable *MKRendererStates;
static void MKInitializeModelQueue(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        MKModelQueue = dispatch_queue_create("lcmusicfilter.deepfilternet", DISPATCH_QUEUE_SERIAL);
        MKRendererStates = [NSHashTable weakObjectsHashTable];
    });
}
static id<MKDeepFilterModel> MKModel;
static BOOL MKSeparationEnabled;
static BOOL MKCacheYouTubeAudio;
static BOOL MKModelLoading;
static NSTimeInterval MKEnabledAt;
static NSUInteger MKGeneration;

@interface MKRenderer : NSObject
- (instancetype)initWithRenderer:(id)renderer;
- (void)enqueue:(CMSampleBufferRef)buffer;
- (void)reset;
- (void)flush;
- (void)scheduleCachedAudio;
- (void)restartCachedAudio;
@end

static void MKPrepareModel(void) {
    @synchronized (MKModelQueue) {
        if (MKModel || MKModelLoading) return;
        MKModelLoading = YES;
    }
    dispatch_async(MKModelQueue, ^{
        id<MKDeepFilterModel> model = LCLoadModel();
        NSArray<MKRenderer *> *states;
        @synchronized (MKModelQueue) {
            MKModel = model;
            MKModelLoading = NO;
            if (model && MKCacheYouTubeAudio && MKSeparationEnabled) {
                states = MKRendererStates.allObjects;
            }
        }
        for (MKRenderer *state in states) {
            @synchronized (state) { [state scheduleCachedAudio]; }
        }
    });
}

static size_t MKSampleBytes(CMSampleBufferRef buffer) {
    CMBlockBufferRef data = CMSampleBufferGetDataBuffer(buffer);
    return data ? CMBlockBufferGetDataLength(data) : 0;
}

@implementation MKRenderer {
    __weak id _renderer;
    AudioConverterRef _converter;
    AudioStreamBasicDescription _inFormat;
    CMAudioFormatDescriptionRef _lpcmFormat;
    float *_decoded;
    size_t _capacity;
    NSUInteger _generation;
    NSMutableArray *_cachedAudio;
    NSUInteger _cachedBytes;
    NSUInteger _cachedReadIndex;
    BOOL _cachedWorkScheduled;
    NSUInteger _batchID;
    CMTime _expected;
    id<MKDeepFilterSession> _deepFilterSession;
    CMTime _deepFilterNextPTS;
    NSUInteger _deepFilterQueuedBytes;
    NSUInteger _deepFilterWindows;
    NSUInteger _deepFilterSubmittedFrames;
    NSUInteger _deepFilterProducedFrames;
    BOOL _mutedOriginal;
    BOOL _auxiliaryUnavailable;
    AVSampleBufferAudioRenderer *_auxiliary;
    AVSampleBufferRenderSynchronizer *_auxiliarySynchronizer;
    __weak AVSampleBufferRenderSynchronizer *_synchronizer;
    id _timeObserver;
    NSMutableArray<NSValue *> *_filteredRanges;
}

- (instancetype)initWithRenderer:(id)renderer {
    if ((self = [super init])) {
        _renderer = renderer;
        _filteredRanges = [NSMutableArray new];
        if (MKCacheYouTubeAudio) _cachedAudio = [NSMutableArray new];
        _expected = _deepFilterNextPTS = kCMTimeInvalid;
    }
    return self;
}

- (void)dealloc {
    if (_timeObserver) [_synchronizer removeTimeObserver:_timeObserver];
    if (_converter) AudioConverterDispose(_converter);
    if (_lpcmFormat) CFRelease(_lpcmFormat);
    free(_decoded);
}

- (BOOL)ensureConverter:(CMAudioFormatDescriptionRef)fmt {
    const AudioStreamBasicDescription *asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fmt);
    if (!asbd || asbd->mChannelsPerFrame == 0) { return NO; }
    if (_converter && memcmp(&_inFormat, asbd, sizeof(_inFormat)) == 0) { return YES; }
    if (_converter) { AudioConverterDispose(_converter); _converter = NULL; }
    _inFormat = *asbd;

    AudioStreamBasicDescription out = {0};
    out.mSampleRate = kOutRate;
    out.mFormatID = kAudioFormatLinearPCM;
    out.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    out.mBytesPerPacket = sizeof(Float32) * kOutChannels;
    out.mFramesPerPacket = 1;
    out.mBytesPerFrame = sizeof(Float32) * kOutChannels;
    out.mChannelsPerFrame = kOutChannels;
    out.mBitsPerChannel = 32;

    if (AudioConverterNew(&_inFormat, &out, &_converter) != noErr) {
        MKLogStr([NSString stringWithFormat:@"converter failed in=%.0f ch=%u fmt=%u",
                  _inFormat.mSampleRate, _inFormat.mChannelsPerFrame, _inFormat.mFormatID]);
        _converter = NULL;
        return NO;
    }
    if (!_lpcmFormat) {
        CMAudioFormatDescriptionCreate(kCFAllocatorDefault, &out, 0, NULL, 0, NULL, NULL, &_lpcmFormat);
    }
    size_t cookieSize = 0;
    const void *cookie = CMAudioFormatDescriptionGetMagicCookie(fmt, &cookieSize);
    if (cookie && cookieSize <= UINT32_MAX) {
        AudioConverterSetProperty(_converter, kAudioConverterDecompressionMagicCookie, (UInt32)cookieSize, cookie);
    }
    MKLogStr([NSString stringWithFormat:@"converter ready in=%.0f ch=%u fpp=%u",
              _inFormat.mSampleRate, _inFormat.mChannelsPerFrame, _inFormat.mFramesPerPacket]);
    return YES;
}

typedef struct {
    void *bytes;
    UInt32 length;
    UInt32 channels;
    UInt32 packets;
    AudioStreamPacketDescription *descs;
    bool consumed;
} MKInputCtx;

static OSStatus MKInputProc(__unused AudioConverterRef converter, UInt32 *ioNumberPackets,
                            AudioBufferList *ioData, AudioStreamPacketDescription **desc,
                            void *userData) {
    MKInputCtx *ctx = (MKInputCtx *)userData;
    if (ctx->consumed || ioData->mNumberBuffers == 0) {
        *ioNumberPackets = 0;
        return noErr;
    }
    ctx->consumed = true;
    ioData->mBuffers[0].mData = ctx->bytes;
    ioData->mBuffers[0].mDataByteSize = ctx->length;
    ioData->mBuffers[0].mNumberChannels = ctx->channels;
    *ioNumberPackets = ctx->packets;
    if (desc) { *desc = ctx->descs; }
    return noErr;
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
        length == 0 || length > UINT32_MAX) {
        return nil;
    }

    if (!_decoded) {
        _capacity = (size_t)(kOutRate * 0.3);
        _decoded = calloc(_capacity * kOutChannels, sizeof(Float32));
    }
    if (!_decoded) return nil;

    UInt32 frames = (UInt32)_capacity;
    AudioBufferList out = {0};
    out.mNumberBuffers = 1;
    out.mBuffers[0].mNumberChannels = kOutChannels;
    out.mBuffers[0].mDataByteSize = frames * sizeof(Float32) * kOutChannels;
    out.mBuffers[0].mData = _decoded;

    CMItemCount packetCount = CMSampleBufferGetNumSamples(sb);
    if (packetCount <= 0) packetCount = 1;
    AudioStreamPacketDescription descs[64];
    AudioStreamPacketDescription *packetDescriptions = NULL;
    if (_inFormat.mFormatID == kAudioFormatLinearPCM) {
        UInt32 bytesPerPacket = _inFormat.mBytesPerPacket;
        if ((_inFormat.mFormatFlags & kAudioFormatFlagIsNonInterleaved) ||
            !bytesPerPacket || length % bytesPerPacket || length / bytesPerPacket != (size_t)packetCount) {
            return nil;
        }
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

    MKInputCtx ctx = { .bytes = bytes, .length = (UInt32)length,
                       .channels = _inFormat.mChannelsPerFrame,
                       .packets = (UInt32)packetCount,
                       .descs = packetDescriptions, .consumed = false };
    // The converter sees an end of input on each independent Opus buffer.
    if (_inFormat.mFormatID == kAudioFormatOpus) AudioConverterReset(_converter);
    OSStatus status = AudioConverterFillComplexBuffer(_converter, MKInputProc,
                                                      &ctx, &frames, &out, NULL);
    if (status != noErr || frames == 0) {
        return nil;
    }

    return [NSData dataWithBytes:_decoded length:frames * 2 * sizeof(float)];
}

- (void)restoreOriginal {
    _auxiliary.muted = YES;
    if (_mutedOriginal) {
        ((AVSampleBufferAudioRenderer *)_renderer).muted = NO;
        _mutedOriginal = NO;
    }
}

- (void)reset {
    _batchID++;
    _deepFilterSession = nil;
    _deepFilterNextPTS = kCMTimeInvalid;
    _deepFilterWindows = 0;
    _deepFilterSubmittedFrames = _deepFilterProducedFrames = 0;
    _expected = kCMTimeInvalid;
    [_filteredRanges removeAllObjects];
    [self restoreOriginal];
    if (_auxiliary) {
        [_auxiliarySynchronizer setRate:0];
        MKOrigFlush(_auxiliary, @selector(flush));
    }
    if (_converter) AudioConverterReset(_converter);
}

- (void)flush {
    [_cachedAudio removeAllObjects];
    _cachedBytes = 0;
    _cachedReadIndex = 0;
    [self reset];
}

- (void)updateOutputAtTime:(CMTime)time {
    AVSampleBufferAudioRenderer *original = _renderer;
    AVSampleBufferRenderSynchronizer *synchronizer = _synchronizer;
    CMTime current = synchronizer.currentTime;
    if (CMTIME_IS_NUMERIC(current)) time = current;
    float rate = synchronizer.rate;
    if (_auxiliary && CMTIME_IS_NUMERIC(time)) {
        double drift = CMTimeGetSeconds(CMTimeSubtract(time, _auxiliarySynchronizer.currentTime));
        if (rate != _auxiliarySynchronizer.rate || !isfinite(drift) || fabs(drift) > 0.08) {
            if (@available(iOS 14.5, *)) {
                CMTime hostTime = CMClockGetTime(CMClockGetHostTimeClock());
                [_auxiliarySynchronizer setRate:rate time:time atHostTime:hostTime];
            } else {
                [_auxiliarySynchronizer setRate:rate time:time];
            }
        }
    }
    while (_filteredRanges.count && CMTIME_IS_NUMERIC(time) &&
           CMTimeCompare(time, CMTimeRangeGetEnd(_filteredRanges.firstObject.CMTimeRangeValue)) >= 0) {
        [_filteredRanges removeObjectAtIndex:0];
    }
    BOOL useFiltered = original && CMTIME_IS_NUMERIC(time) && _filteredRanges.count &&
        CMTimeRangeContainsTime(_filteredRanges.firstObject.CMTimeRangeValue, time) &&
        _auxiliary.status == AVQueuedSampleBufferRenderingStatusRendering;
    if (!useFiltered) {
        [self restoreOriginal];
    } else if (_mutedOriginal || !original.muted) {
        _auxiliary.volume = original.volume;
        _auxiliary.muted = NO;
        original.muted = YES;
        if (!_mutedOriginal) {
            NSTimeInterval enabledAt;
            @synchronized (MKModelQueue) { enabledAt = MKEnabledAt; }
            MKLogStr([NSString stringWithFormat:@"Filtered audio routed (%.0f ms since enable)",
                      (NSProcessInfo.processInfo.systemUptime - enabledAt) * 1000]);
        }
        _mutedOriginal = YES;
    }
}

- (BOOL)prepareAuxiliary:(AVSampleBufferRenderSynchronizer *)synchronizer {
    if (_auxiliaryUnavailable || !_lpcmFormat) return NO;
    if (_auxiliary) return _synchronizer == synchronizer;
    AVSampleBufferAudioRenderer *auxiliary = [AVSampleBufferAudioRenderer new];
    auxiliary.muted = YES;
    AVSampleBufferRenderSynchronizer *auxiliarySynchronizer = [AVSampleBufferRenderSynchronizer new];
    if (@available(iOS 14.5, *)) auxiliarySynchronizer.delaysRateChangeUntilHasSufficientMediaData = NO;
    @try {
        MKOrigAddRenderer(auxiliarySynchronizer, @selector(addRenderer:), auxiliary);
    } @catch (NSException *exception) {
        _auxiliaryUnavailable = YES;
        MKLogStr([@"DeepFilterNet MLX audio renderer unavailable: " stringByAppendingString:exception.name]);
        return NO;
    }
    _auxiliary = auxiliary;
    _auxiliarySynchronizer = auxiliarySynchronizer;
    _synchronizer = synchronizer;
    __weak MKRenderer *weakSelf = self;
    _timeObserver = [synchronizer addPeriodicTimeObserverForInterval:CMTimeMake(1, 25)
        queue:dispatch_get_main_queue() usingBlock:^(CMTime time) {
            MKRenderer *state = weakSelf;
            @synchronized (state) { [state updateOutputAtTime:time]; }
        }];
    return YES;
}

- (BOOL)submitVocals:(NSData *)data atTime:(CMTime)start {
    size_t bytes = data.length;
    CMBlockBufferRef block = NULL;
    if (CMBlockBufferCreateWithMemoryBlock(kCFAllocatorDefault, NULL, bytes, kCFAllocatorDefault,
                                         NULL, 0, bytes, 0, &block) != noErr) return NO;
    OSStatus status = CMBlockBufferReplaceDataBytes(data.bytes, block, 0, bytes);
    CMSampleBufferRef buffer = NULL;
    if (status == noErr) {
        size_t frameBytes = 2 * sizeof(float);
        CMSampleTimingInfo timing = { CMTimeMake(1, 48000), start, kCMTimeInvalid };
        status = CMSampleBufferCreateReady(kCFAllocatorDefault, block, _lpcmFormat, bytes / frameBytes,
                                          1, &timing, 1, &frameBytes, &buffer);
    }
    CFRelease(block);
    if (status != noErr || !buffer) {
        MKLogStr([NSString stringWithFormat:@"DeepFilterNet MLX PCM sample creation failed: %d", (int)status]);
        return NO;
    }
    MKOrigEnqueue(_auxiliary, @selector(enqueueSampleBuffer:), buffer);
    CFRelease(buffer);
    CMTime duration = CMTimeMake(bytes / kStereoFrameBytes, 48000);
    CMTimeRange range = CMTimeRangeMake(start, duration);
    CMTimeRange previous = _filteredRanges.count ? _filteredRanges.lastObject.CMTimeRangeValue : kCMTimeRangeInvalid;
    if (_filteredRanges.count && CMTimeCompare(CMTimeRangeGetEnd(previous), start) == 0) {
        [_filteredRanges removeLastObject];
        range = CMTimeRangeGetUnion(previous, range);
    }
    [_filteredRanges addObject:[NSValue valueWithCMTimeRange:range]];
    return YES;
}

- (void)enqueueDeepFilter:(NSData *)pcm atTime:(CMTime)pts model:(id<MKDeepFilterModel>)model {
    NSUInteger batch = _batchID;
    if (!CMTIME_IS_NUMERIC(_deepFilterNextPTS)) _deepFilterNextPTS = pts;
    _deepFilterQueuedBytes += pcm.length;
    dispatch_async(MKModelQueue, ^{
        id<MKDeepFilterSession> session;
        @synchronized (self) {
            if (self->_batchID != batch) {
                self->_deepFilterQueuedBytes -= pcm.length;
                return;
            }
            session = self->_deepFilterSession;
        }
        NSError *error = nil;
        if (!session) session = [model makeSessionAndReturnError:&error];
        NSData *vocals = [session pushStereo:pcm error:&error];
        @synchronized (self) {
            self->_deepFilterQueuedBytes -= pcm.length;
            [self scheduleCachedAudio];
            if (self->_batchID != batch) return;
            if (!vocals) {
                MKLogStr([@"DeepFilterNet MLX stream failed: " stringByAppendingString:error.localizedDescription ?: @"unknown error"]);
                [self reset];
                return;
            }
            self->_deepFilterSession = session;
            CMTime start = self->_deepFilterNextPTS;
            NSUInteger frames = vocals.length / kStereoFrameBytes;
            if (frames == 0) return;
            CMTime end = CMTimeAdd(start, CMTimeMake(frames, 48000));
            self->_deepFilterNextPTS = end;
            MKRendererClock *clock = objc_getAssociatedObject(self->_renderer, &MKSynchronizerKey);
            AVSampleBufferRenderSynchronizer *sync = clock.synchronizer;
            CMTime now = sync.currentTime;
            NSUInteger submitted = 0;
            if (sync && (!CMTIME_IS_NUMERIC(now) || CMTimeCompare(now, end) < 0) &&
                [self prepareAuxiliary:sync]) {
                NSData *remaining = vocals;
                if (CMTIME_IS_NUMERIC(now) && CMTimeCompare(now, start) > 0) {
                    int64_t past = CMTimeConvertScale(CMTimeSubtract(now, start), 48000,
                                      kCMTimeRoundingMethod_RoundTowardPositiveInfinity).value;
                    NSUInteger offset = MIN(frames, (NSUInteger)past) * kStereoFrameBytes;
                    remaining = [vocals subdataWithRange:NSMakeRange(offset, vocals.length - offset)];
                    start = CMTimeAdd(start, CMTimeMake(offset / kStereoFrameBytes, 48000));
                }
                if (remaining.length && [self submitVocals:remaining atTime:start]) {
                    submitted = remaining.length / kStereoFrameBytes;
                    [self updateOutputAtTime:now];
                }
            }
            self->_deepFilterSubmittedFrames += submitted;
            self->_deepFilterProducedFrames += frames;
            NSUInteger windows = ++self->_deepFilterWindows;
            if (windows == 1 || windows % 25 == 0) {
                MKLogStr([NSString stringWithFormat:@"DeepFilterNet MLX delivered %lu/%lu frames",
                    (unsigned long)self->_deepFilterSubmittedFrames, (unsigned long)self->_deepFilterProducedFrames]);
            }
        }
    });
}

- (void)processBuffer:(CMSampleBufferRef)buffer model:(id<MKDeepFilterModel>)model {
    CMTime pts = CMSampleBufferGetPresentationTimeStamp(buffer);
    if (!CMTIME_IS_NUMERIC(pts)) {
        [self reset];
        return;
    }
    // Allow small decoder timing differences without joining across missing packets.
    if (CMTIME_IS_NUMERIC(_expected) &&
        fabs(CMTimeGetSeconds(CMTimeSubtract(pts, _expected))) > 0.01) [self reset];
    NSData *decoded = [self decode:buffer];
    if (!decoded) {
        [self reset];
        return;
    }
    if (CMTIME_IS_NUMERIC(_expected)) pts = _expected;
    _expected = CMTimeAdd(pts, CMTimeMake(decoded.length / (2 * sizeof(float)), 48000));
    [self enqueueDeepFilter:decoded atTime:pts model:model];
}

- (void)trimCachedAudioForClock:(CMTime)time {
    NSUInteger count = _cachedAudio.count;
    NSUInteger removeCount = 0;
    // Keep a short preroll for the decoder and filter, but drop audio already played.
    CMTime cutoff = CMTimeSubtract(time, CMTimeMake(150, 1000));
    while (removeCount < count) {
        CMSampleBufferRef buffer = (__bridge CMSampleBufferRef)_cachedAudio[removeCount];
        CMTime pts = CMSampleBufferGetPresentationTimeStamp(buffer);
        CMTime duration = CMSampleBufferGetDuration(buffer);
        CMTime end = CMTIME_IS_NUMERIC(duration) ? CMTimeAdd(pts, duration) : pts;
        BOOL expired = CMTIME_IS_NUMERIC(cutoff) && CMTIME_IS_NUMERIC(end)
            && CMTimeCompare(end, cutoff) < 0;
        if (!expired && count - removeCount <= kMaxCachedBuffers && _cachedBytes <= kMaxCachedBytes) {
            break;
        }
        _cachedBytes -= MKSampleBytes(buffer);
        removeCount++;
    }
    if (removeCount) {
        [_cachedAudio removeObjectsInRange:NSMakeRange(0, removeCount)];
        _cachedReadIndex -= MIN(_cachedReadIndex, removeCount);
    }
}

- (void)drainCachedAudio {
    id<MKDeepFilterModel> model;
    BOOL enabled;
    NSUInteger generation;
    @synchronized (MKModelQueue) {
        model = MKModel;
        enabled = MKSeparationEnabled;
        generation = MKGeneration;
    }
    if (!enabled || !model || _auxiliaryUnavailable) return;
    if (_generation != generation) {
        [self reset];
        _generation = generation;
        _cachedReadIndex = 0;
        MKRendererClock *clock = objc_getAssociatedObject(_renderer, &MKSynchronizerKey);
        [self trimCachedAudioForClock:clock.synchronizer.currentTime];
        MKLogStr([NSString stringWithFormat:@"YouTube audio buffers ready at enable: %lu",
                  (unsigned long)_cachedAudio.count]);
    }

    // Yield to the queued filter work instead of decoding the whole lookahead under the renderer lock.
    for (NSUInteger i = 0; i < 8 && _cachedReadIndex < _cachedAudio.count
             && _deepFilterQueuedBytes < kMaxQueuedPCMBytes; i++) {
        CMSampleBufferRef buffer = (__bridge CMSampleBufferRef)_cachedAudio[_cachedReadIndex++];
        if (CMSampleBufferIsValid(buffer)) [self processBuffer:buffer model:model];
    }
    [self scheduleCachedAudio];
}

- (void)restartCachedAudio {
    _cachedReadIndex = 0;
    [self scheduleCachedAudio];
}

- (void)scheduleCachedAudio {
    if (_cachedWorkScheduled || _cachedReadIndex >= _cachedAudio.count ||
        _deepFilterQueuedBytes >= kMaxQueuedPCMBytes || _auxiliaryUnavailable) return;
    @synchronized (MKModelQueue) {
        if (!MKSeparationEnabled || !MKModel) return;
    }
    _cachedWorkScheduled = YES;
    __weak MKRenderer *weakSelf = self;
    dispatch_async(MKModelQueue, ^{
        MKRenderer *state = weakSelf;
        if (!state) return;
        @synchronized (state) {
            state->_cachedWorkScheduled = NO;
            [state drainCachedAudio];
        }
    });
}

- (void)enqueue:(CMSampleBufferRef)buffer {
    id renderer = _renderer;
    if (!renderer) return;
    MKOrigEnqueue(renderer, @selector(enqueueSampleBuffer:), buffer);

    if (_cachedAudio) {
        size_t bytes = MKSampleBytes(buffer);
        if (!bytes || bytes > kMaxCachedBytes ||
            !CMTIME_IS_NUMERIC(CMSampleBufferGetPresentationTimeStamp(buffer))) return;
        [_cachedAudio addObject:(__bridge id)buffer];
        _cachedBytes += bytes;

        MKRendererClock *clock = objc_getAssociatedObject(renderer, &MKSynchronizerKey);
        [self trimCachedAudioForClock:clock.synchronizer.currentTime];
        [self scheduleCachedAudio];
        return;
    }

    id<MKDeepFilterModel> model;
    BOOL enabled;
    NSUInteger generation;
    @synchronized (MKModelQueue) {
        model = MKModel;
        enabled = MKSeparationEnabled;
        generation = MKGeneration;
    }
    if (_generation != generation) {
        [self reset];
        _generation = generation;
    }
    if (!enabled || !model || _auxiliaryUnavailable) return;
    if (_deepFilterQueuedBytes >= kMaxQueuedPCMBytes) {
        if (CMTIME_IS_NUMERIC(_expected)) [self reset];
        return;
    }
    [self processBuffer:buffer model:model];
}

@end

static void MKEnqueue(id renderer, SEL selector, CMSampleBufferRef buffer) {
    MKRenderer *state;
    @synchronized (renderer) {
        state = objc_getAssociatedObject(renderer, &MKRendererKey);
        BOOL enabled;
        @synchronized (MKModelQueue) { enabled = MKSeparationEnabled; }
        if (!state && (enabled || MKCacheYouTubeAudio)) {
            MKLogStr(@"Audio sample buffers received");
            state = [[MKRenderer alloc] initWithRenderer:renderer];
            objc_setAssociatedObject(renderer, &MKRendererKey, state, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            @synchronized(MKModelQueue) { [MKRendererStates addObject:state]; }
        }
    }
    if (!state) {
        MKOrigEnqueue(renderer, selector, buffer);
        return;
    }
    @synchronized (state) { [state enqueue:buffer]; }
}

static void MKFlush(id renderer, SEL selector) {
    MKRenderer *state = objc_getAssociatedObject(renderer, &MKRendererKey);
    @synchronized (state) { [state flush]; MKOrigFlush(renderer, selector); }
}

static void MKFlushFromSourceTime(id renderer, SEL selector, CMTime time, void (^completion)(BOOL)) {
    MKRenderer *state = objc_getAssociatedObject(renderer, &MKRendererKey);
    @synchronized (state) { [state flush]; }
    MKOrigFlushFromSourceTime(renderer, selector, time, completion);
}

BOOL LCInstallSampleBufferAudio(void) {
    MKInitializeModelQueue();
    Class cls = NSClassFromString(@"AVSampleBufferAudioRenderer");
    Method enqueue = class_getInstanceMethod(cls, @selector(enqueueSampleBuffer:));
    Method flush = class_getInstanceMethod(cls, @selector(flush));
    Method add = class_getInstanceMethod(AVSampleBufferRenderSynchronizer.class, @selector(addRenderer:));
    if (!enqueue || !flush || !add) return NO;
    MKCacheYouTubeAudio = [NSBundle.mainBundle.bundleIdentifier isEqualToString:@"com.google.ios.youtube"];
    MKOrigEnqueue = (void *)method_getImplementation(enqueue);
    MKOrigFlush = (void *)method_getImplementation(flush);
    method_setImplementation(enqueue, (IMP)MKEnqueue);
    method_setImplementation(flush, (IMP)MKFlush);
    Method partialFlush = class_getInstanceMethod(cls, @selector(flushFromSourceTime:completionHandler:));
    if (partialFlush) {
        MKOrigFlushFromSourceTime = (void *)method_getImplementation(partialFlush);
        method_setImplementation(partialFlush, (IMP)MKFlushFromSourceTime);
    }
    MKOrigAddRenderer = (void *)method_getImplementation(add);
    method_setImplementation(add, (IMP)MKAddRenderer);
    MKLogStr(@"Sample buffer audio hook installed");
    if (MKCacheYouTubeAudio) MKPrepareModel();
    return YES;
}

void LCSampleBufferSetEnabled(BOOL enabled) {
    MKInitializeModelQueue();
    NSArray *states;
    @synchronized (MKModelQueue) {
        if (MKSeparationEnabled != enabled) {
            MKGeneration++;
            if (enabled) MKEnabledAt = NSProcessInfo.processInfo.systemUptime;
        }
        MKSeparationEnabled = enabled;
        states = MKRendererStates.allObjects;
    }
    MKLogStr(enabled ? @"DeepFilterNet MLX enabled" : @"DeepFilterNet MLX disabled");
    if (enabled) MKPrepareModel();
    for (MKRenderer *state in states) {
        @synchronized (state) {
            if (enabled) {
                // A new enable starts at the playback clock instead of the next packet YouTube enqueues.
                [state restartCachedAudio];
            } else {
                [state reset];
            }
        }
    }
}
