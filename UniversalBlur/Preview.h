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
    UBLuma priorLuma;
    double priorTime, lastCut;
}
@property(nonatomic,strong) NSMutableArray<UBPacket *> *pending;
@property(nonatomic,strong) NSMutableArray<UBPrediction *> *results;
@property double previousPosition, analyzed;
@property int mode;
@property unsigned epoch;
@property unsigned revision;
@property BOOL discontinuity, preferDisplayed;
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
- (CIImage *)decode:(CMSampleBufferRef)sample target:(double)target time:(double *)pts
                cut:(double *)cut leadIn:(double *)leadIn {
    CMFormatDescriptionRef fmt=CMSampleBufferGetFormatDescription(sample);
    if (!fmt) return nil;
    if (decoder && !VTDecompressionSessionCanAcceptFormatDescription(decoder,fmt)) {
        VTDecompressionSessionInvalidate(decoder); CFRelease(decoder); decoder=NULL;
    }
    if (!decoder) {
        NSDictionary *attrs=@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}};
        if (VTDecompressionSessionCreate(NULL,fmt,NULL,(__bridge CFDictionaryRef)attrs,NULL,&decoder)) return nil;
    }
    // A packet may contain multiple frames. Sample near its midpoint to
    // avoid alternating long and short gaps, using the actual output PTS.
    double start=CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample));
    double span=CMTimeGetSeconds(CMSampleBufferGetDuration(sample));
    double desired=MAX(target,start+(isfinite(span) ? MIN(.12,span*.5) : 0));
    __block double best=NAN, boundary=0, first=INFINITY;
    __block CIImage *image=nil;
    OSStatus status=VTDecompressionSessionDecodeFrameWithOutputHandler(decoder,sample,0,NULL,
        ^(OSStatus err,VTDecodeInfoFlags flags,CVImageBufferRef frame,CMTime time,CMTime duration) {
            double stamp=CMTimeGetSeconds(time);
            if (err || !frame || !isfinite(stamp)) return;
            first=MIN(first,stamp);
            // Locate hard cuts to the frame, even when skipping inference.
            UBLuma current=sampleLuma(frame);
            if (stamp<=self->priorTime || stamp-self->priorTime>.10) self->lastCut=0;
            else if (current.valid && self->priorLuma.valid) {
                int changed;
                int distance=lumaDistance(self->priorLuma,current,&changed);
                if (distance>256*40 && changed>112) self->lastCut=stamp;
            }
            self->priorLuma=current;
            self->priorTime=stamp;
            if (stamp>=target &&
                (!image || fabs(stamp-desired)<fabs(best-desired))) {
                best=stamp; boundary=self->lastCut;
                image=[CIImage imageWithCVPixelBuffer:frame];
            }
        });
    *pts=best; *cut=boundary;
    *leadIn=MIN(.18,MAX(0,best-MAX(first,boundary)));
    return status ? nil : image;
}
@end

static char previewKey;
static BOOL previewTick(void);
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
                // A new visible Short can start between two UI scans.
                // Do not wait for the next timer or analyse a hidden renderer.
                if (!isfinite(s.previousPosition) && s.pending.count==1) {
                    if (activeRenderer!=renderer) [UBController tick];
                    if (activeRenderer==renderer) previewTick();
                }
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
    BOOL seek=pos<s.previousPosition-.15 || pos>s.previousPosition+.65;
    if (seek || s.mode!=opt.mode || s.epoch!=generation) {
        [s.results removeAllObjects]; s.painted=nil;
        s.revision++;
        s.preferDisplayed=NO;
        if (seek) s.discontinuity=YES;
        [cover removeFromSuperlayer]; cover=nil; closeUntil=0;
        s.mode=opt.mode; s.epoch=generation; s.analyzed=-1;
    }
    s.previousPosition=pos;
    while (s.results.count && s.results.firstObject.pts<pos-.35) [s.results removeObjectAtIndex:0];
    UBPrediction *r=predictionAt(s.results,pos);
    if (r) {
        lastFrame=CACurrentMediaTime();
        if ((s.painted!=r && ![s.painted.tiles isEqual:r.tiles]) ||
            (r.boxes.count>0)!=(cover.superlayer!=nil)) {
            alternate=nil; s.painted=r;
            if (r.boxes.count) show(active,r.size,r.boxes,nil,r.tiles);
            else { [cover removeFromSuperlayer]; cover=nil; closeUntil=0; }
        }
    }
    // After a seek, packets may decode without producing a usable image
    // until the next keyframe. Give live capture one turn instead of
    // letting the decoder take the worker on every display tick.
    if (!r && !busy && s.preferDisplayed && CACurrentMediaTime()>=due) {
        s.preferDisplayed=NO;
        return NO;
    }
    if (!busy && s.pending.count && s.pending.firstObject.pts<pos+1.05) {
        NSMutableArray *batch=[NSMutableArray array];
        double target=MAX(pos-.04,s.analyzed+(s.analyzed>pos+.35 ? .035 : .075));
        while (s.pending.count && batch.count<12 && s.pending.firstObject.pts<pos+1.05) {
            UBPacket *p=s.pending.firstObject;
            [batch addObject:p]; [s.pending removeObjectAtIndex:0];
            if (p.pts>=target || CMSampleBufferGetNumSamples((__bridge CMSampleBufferRef)p.sample)>1) break;
        }
        Options o=opt;
        UBPrediction *previous=s.results.lastObject;
        unsigned epoch=generation, revision=s.revision;
        BOOL discontinuity=s.discontinuity;
        busy=true;
        dispatch_async(worker, ^{ @autoreleasepool {
            if (!ci) ci=[CIContext contextWithOptions:@{kCIContextCacheIntermediates:@NO}];
            CIImage *image=nil;
            double stamp=NAN, cut=0, leadIn=0;
            for (UBPacket *p in batch) {
                image=[s decode:(__bridge CMSampleBufferRef)p.sample target:target time:&stamp cut:&cut leadIn:&leadIn];
            }
            UBPrediction *result=nil;
            if (image && epoch==generation) {
                result=[UBPrediction new]; result.pts=stamp; result.size=image.extent.size;
                result.cutAt=cut;
                if (!previous) result.leadIn=leadIn;
                UBGrid grid;
                double voice=UBVoiceForFrame(renderer.timebase,stamp);
                UBFrameInfo frame={.grid=&grid, .voiceFemale=voice,
                                   .cut=discontinuity || (previous && cut>previous.pts && cut<=stamp)};
                result.boxes=analyzeWithGrid(image,o,epoch,NO,NO,NO,frame);
                checkPortrait(result,previous,&grid,videoTracks,o.mode);
                NSArray *people=checkPair(result,previous,videoTracks,image,o);
                preparePairGap(result,previous,people,o);
                if (result.pendingPair)
                    result.pendingPair.tiles=render(image,result.pendingPair.boxes,o);
                prepareEntry(result,people,o);
                if (result.pendingEntry.boxes.count)
                    result.pendingEntry.tiles=render(image,result.pendingEntry.boxes,o);
                prepareBodyGap(result,previous,&grid,people,o.mode);
                if (result.pendingBody)
                    result.pendingBody.tiles=render(image,result.pendingBody.boxes,o);
                result.tiles=render(image,result.boxes,o);
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                if (epoch==generation && revision==s.revision)
                    s.preferDisplayed=!result || result.pts<s.previousPosition-.20;
                if (result && epoch==generation && revision==s.revision && activeRenderer==renderer && opt.mode==o.mode &&
                    result.pts>=s.previousPosition-.20 && result.pts<=s.previousPosition+1.2) {
                    if (previous==s.results.lastObject && previous!=s.painted)
                        checkIsolatedFace(previous,result);
                    closeBodyGap(s.results,result,s.previousPosition);
                    closePairGap(s.results,result,s.previousPosition,o.mode);
                    confirmEntry(s.results,result,s.previousPosition);
                    s.discontinuity=NO;
                    s.analyzed=result.pts;
                    [s.results addObject:result];
                    // Paint the first available mask within this UI update.
                    // busy remains set so this cannot launch a second decode.
                    if (!s.painted && result.boxes.count) previewTick();
                }
                busy=false;
            });
        }});
    }
    return r!=nil;
}
