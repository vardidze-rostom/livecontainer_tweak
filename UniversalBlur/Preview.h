#pragma once
#import <VideoToolbox/VideoToolbox.h>
#import <objc/runtime.h>

// Packet queues belong to the renderer. Only the visible renderer runs
// inference. Packets never leave memory and the player keeps its own clock.
@interface UBPacket : NSObject
@property(nonatomic,strong) id sample;
@property double pts;
@end
@implementation UBPacket
@end

@interface UBPreview : NSObject {
    VTDecompressionSessionRef decoder;
}
@property(nonatomic,strong) NSMutableArray<UBPacket *> *pending;
@property(nonatomic,strong) NSMutableArray<UBPrediction *> *results;
@property double previousPosition, analyzed;
@property int mode;
@property unsigned epoch;
@property(nonatomic,strong) UBPrediction *painted;
@end

@implementation UBPreview
- (instancetype)init {
    if ((self=[super init])) {
        _pending=[NSMutableArray array];
        _results=[NSMutableArray array];
        _analyzed=-1;
        _previousPosition=NAN;
    }
    return self;
}
- (void)dealloc {
    if (decoder) { VTDecompressionSessionInvalidate(decoder); CFRelease(decoder); }
}
// Synchronous decode on the existing serial analysis queue, never on the
// player thread. Decode dependencies even when skipping inference.
- (CIImage *)decode:(CMSampleBufferRef)sample {
    CMFormatDescriptionRef fmt=CMSampleBufferGetFormatDescription(sample);
    if (!fmt) return nil;
    if (decoder && !VTDecompressionSessionCanAcceptFormatDescription(decoder,fmt)) {
        VTDecompressionSessionInvalidate(decoder); CFRelease(decoder); decoder=NULL;
    }
    if (!decoder) {
        NSDictionary *attrs=@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}};
        if (VTDecompressionSessionCreate(NULL,fmt,NULL,(__bridge CFDictionaryRef)attrs,NULL,&decoder)) return nil;
    }
    __block CIImage *image=nil;
    OSStatus status=VTDecompressionSessionDecodeFrameWithOutputHandler(decoder,sample,0,NULL,
        ^(OSStatus err,VTDecodeInfoFlags flags,CVImageBufferRef frame,CMTime time,CMTime duration) {
            if (!err && frame) image=[CIImage imageWithCVPixelBuffer:frame];
        });
    return status ? nil : image;
}
@end

static char previewKey;
static void (*enqueueOriginal)(id,SEL,CMSampleBufferRef);
static void previewEnqueue(AVSampleBufferVideoRenderer *renderer,SEL selector,CMSampleBufferRef sample) {
    if (sample && !CMSampleBufferGetImageBuffer(sample) && CMSampleBufferDataIsReady(sample)) {
        double pts=CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample));
        if (isfinite(pts)) {
            UBPacket *p=[UBPacket new];
            p.pts=pts; p.sample=(__bridge id)sample;
            dispatch_async(dispatch_get_main_queue(), ^{
                if ((opt.mode!=Women && opt.mode!=Men) || opt.faces || opt.silhouette ||
                    UIApplication.sharedApplication.applicationState!=UIApplicationStateActive) return;
                UBPreview *s=objc_getAssociatedObject(renderer,&previewKey);
                if (!s) {
                    s=[UBPreview new];
                    objc_setAssociatedObject(renderer,&previewKey,s,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                }
                if (s.pending.count>=100) [s.pending removeObjectAtIndex:0];
                [s.pending addObject:p];
            });
        }
    }
    enqueueOriginal(renderer,selector,sample);
}
static void installPreview(void) {
    Method method=class_getInstanceMethod(AVSampleBufferVideoRenderer.class,@selector(enqueueSampleBuffer:));
    if (method) {
        enqueueOriginal=(void *)method_getImplementation(method);
        if (!class_addMethod(AVSampleBufferVideoRenderer.class,method_getName(method),
                             (IMP)previewEnqueue,method_getTypeEncoding(method)))
            method_setImplementation(method,(IMP)previewEnqueue);
    }
}

static BOOL previewTick(void) {
    AVSampleBufferVideoRenderer *renderer=activeRenderer;
    UBPreview *s=objc_getAssociatedObject(renderer,&previewKey);
    if (!s || !renderer.timebase || opt.faces || opt.silhouette ||
        (opt.mode!=Men && opt.mode!=Women) ||
        NSProcessInfo.processInfo.thermalState>=NSProcessInfoThermalStateCritical) return NO;
    double pos=CMTimeGetSeconds(CMTimebaseGetTime(renderer.timebase));
    if (!isfinite(pos)) return NO;
    if (pos<s.previousPosition-.15) {
        while (s.pending.count && s.pending.firstObject.pts>pos+1.5)
            [s.pending removeObjectAtIndex:0];
    }
    if (pos<s.previousPosition-.15 || pos>s.previousPosition+.65 || s.mode!=opt.mode || s.epoch!=generation) {
        [s.results removeAllObjects]; s.painted=nil;
        [cover removeFromSuperlayer]; cover=nil; closeUntil=0;
        s.mode=opt.mode; s.epoch=generation; s.analyzed=-1;
    }
    s.previousPosition=pos;
    while (s.results.count && s.results.firstObject.pts<pos-.35) [s.results removeObjectAtIndex:0];
    UBPrediction *r=predictionAt(s.results,pos);
    if (r) {
        lastFrame=CACurrentMediaTime();
        if (s.painted!=r && ![s.painted.tiles isEqual:r.tiles]) {
            alternate=nil; s.painted=r;
            if (r.boxes.count) show(active,r.size,r.boxes,nil,r.tiles);
            else { [cover removeFromSuperlayer]; cover=nil; closeUntil=0; }
        }
    }
    if (!busy && s.pending.count && s.pending.firstObject.pts<pos+1.05) {
        NSMutableArray *batch=[NSMutableArray array];
        double target=MAX(pos-.04,s.analyzed+(s.analyzed>pos+.35 ? .035 : .075));
        while (s.pending.count && batch.count<12 && s.pending.firstObject.pts<pos+1.05) {
            UBPacket *p=s.pending.firstObject;
            [batch addObject:p]; [s.pending removeObjectAtIndex:0];
            if (p.pts>=target) break;
        }
        Options o=opt;
        unsigned epoch=generation;
        busy=true;
        dispatch_async(worker, ^{ @autoreleasepool {
            if (!ci) ci=[CIContext contextWithOptions:@{kCIContextCacheIntermediates:@NO}];
            CIImage *image=nil;
            UBPacket *last=nil;
            for (UBPacket *p in batch) {
                image=[s decode:(__bridge CMSampleBufferRef)p.sample];
                last=p;
            }
            UBPrediction *result=nil;
            if (image && last.pts>=target && epoch==generation) {
                result=[UBPrediction new]; result.pts=last.pts; result.size=image.extent.size;
                result.boxes=analyzeFrame(image,o,epoch,NO,NO,NO);
                result.tiles=render(image,result.boxes,o);
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                if (result && epoch==generation && activeRenderer==renderer && opt.mode==o.mode &&
                    result.pts>=s.previousPosition-.20 && result.pts<=s.previousPosition+1.2) {
                    s.analyzed=result.pts;
                    [s.results addObject:result];
                }
                busy=false;
            });
        }});
    }
    return r!=nil;
}
