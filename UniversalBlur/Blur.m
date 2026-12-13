#import <TargetConditionals.h>
#if !TARGET_OS_OSX
#import <UIKit/UIKit.h>
#import <AVKit/AVKit.h>
#endif
#import <QuartzCore/QuartzCore.h>
#import <Vision/Vision.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreML/CoreML.h>
#import <CoreImage/CoreImage.h>
#import <WebKit/WebKit.h>
#import "Stability.h"
#import <dlfcn.h>
#import <stdatomic.h>
#import <os/signpost.h>

enum { Off, Women, Men, Everyone, Unknown };
typedef struct { int mode, strength; BOOL faces, uncertain, silhouette; } Options;
#if !TARGET_OS_OSX
static Options opt;
static UIButton *button;
static CALayer *cover;
static __weak CALayer *active;
static __weak AVPlayerItem *item;
static __weak WKWebView *web;
static CALayer *webVideo;
static __weak WKWebView *lastBrowser;
static __weak UIView *fullHost;
static __weak UIButton *music;
static BOOL fullscreen;
static BOOL waiting;
static double requested;
static int videoID;
static AVPlayerItemVideoOutput *output;
static dispatch_queue_t worker;
static atomic_uint generation;
static atomic_bool busy;
static _Atomic(double) due;
static double lastFrame;
static CADisplayLink *frameLink;
static CVPixelBufferRef lastBuffer;
static BOOL retryFrame;
static __weak AVSampleBufferVideoRenderer *activeRenderer;
#endif
static CIContext *ci;
static MLModel *models[2];
static os_log_t logHandle;

@interface UBTrack : NSObject
@property CGRect box, face;
@property double checked, seen, supported, roll, conflictSince;
@property UBVote vote;
@property int misses;
@property(nonatomic,strong) NSData *reference;
@property CGRect anchor;
@end
@implementation UBTrack
@end

// Worker queue only. CI coordinates and Vision rectangles both start at bottom left.
static double classify(CIImage *image, CGRect rect, BOOL face) {
    if (!models[face]) {
        Dl_info info = {};
        if (!dladdr(classify, &info)) return .5;
        NSString *base = [@(info.dli_fname) stringByDeletingLastPathComponent];
        NSString *path = [base stringByAppendingPathComponent:face ? @"UBModels/Face.mlmodelc" : @"UBModels/Body.mlmodelc"];
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsAll;
        NSError *err = nil;
        models[face] = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:config error:&err];
        if (!models[face]) { NSLog(@"UniversalBlur model error %@",err); return .5; }
    }
    CGRect crop = CGRectIntersection(image.extent, VNImageRectForNormalizedRect(rect,image.extent.size.width,image.extent.size.height));
    if (crop.size.width < 12 || crop.size.height < 12) return .5;
    CGImageRef pic = [ci createCGImage:image fromRect:crop];
    if (!pic) return .5;
    MLModel *model = models[face];
    MLImageConstraint *spec = model.modelDescription.inputDescriptionsByName[@"pixels"].imageConstraint;
    MLFeatureValue *input = [MLFeatureValue featureValueWithCGImage:pic constraint:spec options:@{MLFeatureValueImageOptionCropAndScale:@(VNImageCropAndScaleOptionScaleFill)} error:nil];
    CGImageRelease(pic);
    if (!input) return .5;
    id provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels":input} error:nil];
    MLMultiArray *scores = [[model predictionFromFeatures:provider error:nil] featureValueForName:@"scores"].multiArrayValue;
    return scores.count >= 2 ? scores[face ? 1 : 0].doubleValue : .5;
}

// Rotate around the face centre in pixel space, preserving the original
// extent. The classifier expects an upright crop with little background.
static double faceScore(CIImage *image, CGRect face, double roll) {
    if (fabs(roll)<.12) return classify(image,face,YES);
    CGFloat x=CGRectGetMidX(face)*image.extent.size.width;
    CGFloat y=CGRectGetMidY(face)*image.extent.size.height;
    CGAffineTransform tr=CGAffineTransformMakeTranslation(x,y);
    tr=CGAffineTransformRotate(tr,-roll);
    tr=CGAffineTransformTranslate(tr,-x,-y);
    CIImage *upright=[[[image imageByClampingToExtent] imageByApplyingTransform:tr] imageByCroppingToRect:image.extent];
    double score=classify(upright,face,YES);
    if (fabs(score-.5)>=.30) return score;
    CGRect inner=CGRectInset(face,.06*face.size.width,.06*face.size.height);
    double second=classify(upright,inner,YES);
    if ((score-.5)*(second-.5)>0) return .5*(score+second);
    return .5;
}

// Face-only detections are common in cropped portraits. Estimate the visible
// extent from head size, stopping at the frame and adjacent people's faces.
static CGRect portraitRegion(CGRect face, NSArray<UBTrack *> *people) {
    CGFloat cx=CGRectGetMidX(face), h=face.size.height;
    CGFloat width=MIN(.89,3.55*face.size.width);
    CGFloat left=MAX(0,cx-width/2),right=MIN(1,cx+width/2);
    CGFloat top=MIN(1,CGRectGetMaxY(face)+.55*h);
    CGFloat bottom=MAX(0,CGRectGetMinY(face)-6.5*h);
    for (UBTrack *other in people) {
        CGRect f=other.face;
        if (CGRectIsEmpty(f) || CGRectEqualToRect(face,f) ||
            CGRectGetMinY(f)>=top || CGRectGetMaxY(f)<=bottom) continue;
        CGFloat mid=(cx+CGRectGetMidX(f))/2;
        if (CGRectGetMaxX(f)<CGRectGetMinX(face)) left=MAX(left,mid);
        else if (CGRectGetMinX(f)>CGRectGetMaxX(face)) right=MIN(right,mid);
        else if (CGRectGetMaxY(f)<CGRectGetMinY(face)) bottom=MAX(bottom,CGRectGetMaxY(f));
    }
    return CGRectMake(left,bottom,right-left,top-bottom);
}

static CGFloat overlap(CGRect a, CGRect b) {
    CGRect i = CGRectIntersection(a,b);
    CGFloat area = i.size.width*i.size.height;
    return area / MAX(.00001,a.size.width*a.size.height+b.size.width*b.size.height-area);
}

// A small RGB grid permits local cut detection without keeping video frames.
typedef struct { unsigned char pixel[24][24][4]; } UBGrid;
static double difference(const UBGrid *a, const UBGrid *b, CGRect r) {
    int total=0, count=0;
    for (int y=0;y<24;y++) for (int x=0;x<24;x++) {
        if (!CGRectContainsPoint(r,CGPointMake((x+.5)/24,1-(y+.5)/24))) continue;
        for (int k=0;k<3;k++) {
            total += abs(a->pixel[y][x][k]-b->pixel[y][x][k]);
            count++;
        }
    }
    return count ? (double)total/count : 255;
}

// Estimate translation over a short gap on the same downsampled grid.
static CGPoint motionNear(const UBGrid *a,const UBGrid *b,CGRect r,CGPoint expected,double *cost) {
    CGPoint shift=CGPointZero;
    *cost=255;
    int x0=MAX(0,floor(24*r.origin.x)),x1=MIN(24,ceil(24*CGRectGetMaxX(r)));
    int y0=MAX(0,floor(24*(1-CGRectGetMaxY(r)))),y1=MIN(24,ceil(24*(1-r.origin.y)));
    int ox=lround(expected.x*24), oy=lround(-expected.y*24);
    for (int dy=oy-2;dy<=oy+2;dy++) for (int dx=ox-2;dx<=ox+2;dx++) {
        if (x0+dx<0 || x1+dx>24 || y0+dy<0 || y1+dy>24) continue;
        int sum=0;
        for (int y=y0;y<y1;y++) for (int x=x0;x<x1;x++) for (int c=0;c<3;c++)
            sum+=abs(a->pixel[y][x][c]-b->pixel[y+dy][x+dx][c]);
        double err=sum/(3.*MAX(1,(y1-y0)*(x1-x0)))+2*(abs(dx-ox)+abs(dy-oy));
        if (err<*cost) { *cost=err; shift=CGPointMake(dx/24.,-dy/24.); }
    }
    return shift;
}
static CGPoint motion(const UBGrid *a,const UBGrid *b,CGRect r,double *cost) {
    return motionNear(a,b,r,CGPointZero,cost);
}

#if TARGET_OS_OSX
static BOOL simulateMiss;
static double testTime, testScore=NAN;
#endif
// Written and read on the serial analysis queue, never by photo jobs.
static BOOL needsConfirmation;
static NSArray *analyze(CIImage *image, Options o, unsigned epoch, BOOL hot, BOOL still) {
    if (!still) needsConfirmation=NO;
    static NSArray *previous;
    static unsigned oldEpoch;
    static double last;
    double now = CACurrentMediaTime();
#if TARGET_OS_OSX
    if (testTime) now=testTime;
#endif
    NSMutableArray *pool = (!still && epoch == oldEpoch && now-last < .75) ? previous.mutableCopy : [NSMutableArray new];
    static UBGrid prior;
    UBGrid grid = {0};
    CIImage *tiny = [image imageByApplyingTransform:CGAffineTransformMakeScale(24/image.extent.size.width,24/image.extent.size.height)];
    [ci render:tiny toBitmap:&grid rowBytes:96 bounds:CGRectMake(0,0,24,24) format:kCIFormatRGBA8 colorSpace:nil];
    CGRect unit = CGRectMake(0,0,1,1);
    static NSArray *recent;
    static double recentTime;
    double sceneChange=difference(&prior,&grid,unit);
    if (!pool.count || sceneChange>42) [pool removeAllObjects];
    if (!still) {
        if (epoch!=oldEpoch || sceneChange>30 || now-last>=.75) recent=nil;
        oldEpoch = epoch;
        last = now;
    }
    CGFloat scale = MIN(1., (hot ? 320. : 448.)/MAX(image.extent.size.width,image.extent.size.height));
    CIImage *small = [image imageByApplyingTransform:CGAffineTransformMakeScale(scale,scale)];
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCIImage:small options:@{}];
    VNDetectHumanRectanglesRequest *humans = [VNDetectHumanRectanglesRequest new];
    humans.upperBodyOnly = NO;
    VNDetectFaceRectanglesRequest *faces = [VNDetectFaceRectanglesRequest new];
#if TARGET_OS_OSX
    if (!simulateMiss)
#endif
    [handler performRequests:o.faces ? @[faces] : @[humans,faces] error:nil];
    NSMutableArray<UBTrack *> *tracks = [NSMutableArray new];
    for (VNHumanObservation *h in humans.results) {
        UBTrack *t = [UBTrack new]; t.box = h.boundingBox; [tracks addObject:t];
    }
    for (VNFaceObservation *f in faces.results) {
        CGRect r = f.boundingBox;
        UBTrack *match = nil;
        CGFloat distance = CGFLOAT_MAX;
        for (UBTrack *t in tracks) {
            if (!CGRectIsEmpty(t.face) || !CGRectContainsPoint(t.box,CGPointMake(CGRectGetMidX(r),CGRectGetMidY(r)))) continue;
            CGFloat d = hypot(CGRectGetMidX(t.box)-CGRectGetMidX(r),CGRectGetMaxY(t.box)-CGRectGetMaxY(r));
            if (d < distance) { match = t; distance = d; }
        }
        if (!match) { match = [UBTrack new]; match.box = r; [tracks addObject:match]; }
        match.face = r; match.roll=f.roll.doubleValue;
    }
    NSMutableArray *valid = [NSMutableArray new];
    for (UBTrack *t in tracks) {
        BOOL face = !CGRectIsEmpty(t.face);
        if (!CGRectEqualToRect(t.box,t.face)) {
            int inside = 0;
            for (VNFaceObservation *f in faces.results)
                inside += CGRectContainsPoint(t.box,CGPointMake(CGRectGetMidX(f.boundingBox),CGRectGetMidY(f.boundingBox)));
            if (inside>1 || UBTooLarge(t.box.size.width,t.box.size.height)) {
                if (!face) continue;
                t.box = t.face;
            }
        }
        if (UBTooLarge(t.box.size.width,t.box.size.height) && !face) continue;
        CGRect anchor = face ? t.face : t.box;
        UBTrack *best = nil;
        CGFloat threshold = face ? .23 : .45;
        for (UBTrack *old in pool) {
            if (face != !CGRectIsEmpty(old.face)) continue;
            CGFloat v = overlap(face ? old.face : old.box,anchor);
            if (v > threshold) { threshold = v; best = old; }
        }
        // A rapid pan can leave little overlap. Require a fresh, strong
        // prediction of the same class before reconnecting a single face.
        UBTrack *nearby=nil;
        if (!best && face && tracks.count==1 && pool.count==1) {
            UBTrack *old=pool.firstObject;
            BOOL sameFace=!CGRectIsEmpty(old.face) && overlap(old.face,anchor)>.06;
            BOOL sameBody=CGRectIsEmpty(old.face) && CGRectContainsPoint(old.box,
                CGPointMake(CGRectGetMidX(anchor),CGRectGetMidY(anchor)));
            if (old.vote.confirmed && (sameFace || sameBody)) nearby=old;
        }
        double change=0;
        if (best) {
            [pool removeObject:best];
            change=difference(&grid,&prior,CGRectInset(anchor,-.04,-.04));
            if (change>48 && !face) {
                double cost;
                motion(&prior,&grid,face ? best.face : best.box,&cost);
                if (cost>45) {
                    best=nil;
                }
            }
        }
        t.seen = now;
        if (!still) {
            t.reference=[NSData dataWithBytes:&grid length:sizeof(grid)];
            t.anchor=anchor;
        }
        if (o.mode != Everyone) {
            if (best) { t.vote = best.vote; t.checked = best.checked; t.supported=best.supported; }
            if (sceneChange>25 || change>16 || !t.vote.confirmed || t.vote.doubts || now-t.checked >= (hot ? .85 : .42)) {
                t.checked = now;
                double score = face ? faceScore(image,anchor,t.roll) : classify(image,anchor,NO);
#if TARGET_OS_OSX
                if (!still && face && isfinite(testScore)) score=testScore;
#endif
                UBVote vote = t.vote;
                if (nearby && (score-.5)*nearby.vote.confirmed>.35) {
                    vote=nearby.vote;
                    [pool removeObject:nearby];
                }
                // A few contradictory samples at display rate can span just
                // milliseconds. Debounce only while the same patch is present.
                if (best && vote.confirmed && sceneChange<14 && change<16 &&
                    (score-.5)*vote.confirmed <= -(face ? .30 : .43)) {
                    t.conflictSince=best.conflictSince ?: now;
                    if (now-t.conflictSince<.20) score=.5;
                }
                if ((change>16 || sceneChange>25) && (score-.5)*vote.confirmed < -.35) vote=(UBVote){0};
                if (change>48 && fabs(score-.5)<.2) vote=(UBVote){0};
                UBVote result = UBObserve(vote,score,face);
                // A decisive face can start a mask immediately. For weaker
                // votes corroborate with a second crop before waiting for video.
                if (!still && face && !vote.confirmed && !vote.candidate &&
                    result.candidate && !nearby &&
                    MIN(anchor.size.width*image.extent.size.width,anchor.size.height*image.extent.size.height)>=24) {
                    if (fabs(score-.5)>=.46) {
                        result.confirmed=result.candidate;
                    } else {
                        CGRect inner=CGRectInset(anchor,.055*anchor.size.width,.055*anchor.size.height);
                        double check=faceScore(image,inner,t.roll);
                        if ((check-.5)*result.candidate>=.35)
                            result.confirmed=result.candidate;
                    }
                }
                if (!still && !result.confirmed && result.candidate) needsConfirmation=YES;
                // Ambiguous angles can generate several weak predictions in
                // quick succession. Bound the grace period by wall time.
                if (result.confirmed && (score-.5)*result.confirmed>.26)
                    t.supported=now;
                if (best && !result.confirmed && vote.confirmed &&
                    (face || (change<16 && sceneChange<14)) &&
                    now-t.supported<(change<19 && sceneChange<15 ? 1.15 : .72) && fabs(score-.5)<.30 && change<38)
                    result.confirmed=vote.confirmed;
                if (still) result.confirmed=result.candidate;
                t.vote=result;
            }
        }
        [valid addObject:t];
    }
    // Bridge brief detector gaps only on a matching patch. Never overlay
    // an unmatched old box on a newly detected person.
    for (UBTrack *old in pool) {
        if (now-old.seen>1.15 || (!old.vote.confirmed && o.mode!=Everyone)) continue;
        double cost;
        CGPoint delta=motion(&prior,&grid,CGRectIsEmpty(old.face)?old.box:old.face,&cost);
        // Locate the original patch near its predicted *current* position.
        // Searching around the old detection loses a moving face after two
        // grid cells, even when every intermediate frame matches.
        if (old.misses>=2 || now-old.seen>.46) {
            if (sceneChange>13 || !old.reference) continue;
            CGRect current=CGRectIsEmpty(old.face) ? old.box : old.face;
            CGPoint expected=CGPointMake(current.origin.x-old.anchor.origin.x+delta.x,
                                         current.origin.y-old.anchor.origin.y+delta.y);
            double drift;
            CGPoint offset=motionNear(old.reference.bytes,&grid,old.anchor,expected,&drift);
            if (drift>25 || cost>23) continue;
            delta=CGPointMake(old.anchor.origin.x+offset.x-current.origin.x,
                              old.anchor.origin.y+offset.y-current.origin.y);
        }
        if (cost>23) {
            // One fast turn can change a small patch substantially. Allow
            // one extra sample only when the rest of the scene is stable.
            if (old.misses || CGRectIsEmpty(old.face) || cost>49 ||
                difference(&grid,&prior,unit)>14) continue;
        }
        old.box=CGRectOffset(old.box,delta.x,delta.y);
        if (!CGRectIsEmpty(old.face)) old.face=CGRectOffset(old.face,delta.x,delta.y);
        BOOL occupied = NO;
        for (UBTrack *t in tracks) {
            if (!CGRectIntersectsRect(t.box,old.box)) continue;
            // Keep a confirmed face through a brief switch to a body-only
            // detection, without assigning its label to the larger box.
            BOOL briefBodyConflict=now-old.seen<.20 && sceneChange<14 && cost<16 &&
                old.vote.confirmed && (t.vote.confirmed ?: t.vote.candidate)==-old.vote.confirmed;
            BOOL fallback = !CGRectIsEmpty(old.face) && CGRectIsEmpty(t.face) &&
                (briefBodyConflict || (!t.vote.confirmed && t.vote.candidate*old.vote.confirmed>=0)) &&
                CGRectContainsPoint(t.box,CGPointMake(CGRectGetMidX(old.face),CGRectGetMidY(old.face)));
            if (!fallback) occupied=YES;
        }
        if (!occupied) { old.misses++; [valid addObject:old]; }
    }
    NSMutableArray *selected = [NSMutableArray new];
    for (UBTrack *t in valid) {
        if (o.mode != Everyone) {
            int label = t.vote.confirmed;
            if (!label && (t.vote.candidate || now-t.checked>.44)) continue;
            if (!label ? !(o.uncertain || o.mode==Unknown) : (o.mode==Unknown || (label>0)!=(o.mode==Men))) continue;
        }
        CGFloat margin=CGRectEqualToRect(t.box,t.face) ? .21 : .10;
        CGRect r = CGRectInset(t.box,-margin*t.box.size.width,-margin*t.box.size.height);
        if (UBTooLarge(r.size.width,r.size.height)) r=t.box;
        if (!o.faces && !CGRectIsEmpty(t.face)) {
            if (CGRectEqualToRect(t.box,t.face)) {
                r=portraitRegion(t.face,valid);
            } else {
                // Keep the measured body, including head and shoulder margins.
                CGRect head=CGRectInset(t.face,-.22*t.face.size.width,-.45*t.face.size.height);
                r=CGRectIntersection(CGRectUnion(r,head),unit);
                if (r.size.width>.91 || r.size.width*r.size.height>.89)
                    r=portraitRegion(t.face,valid);
            }
        }
        r.origin.y = 1-CGRectGetMaxY(r);
        [selected addObject:[NSValue valueWithCGRect:CGRectIntersection(r,CGRectMake(0,0,1,1))]];
    }
    if (still) return selected;
    // A track may be rebuilt when Vision switches detectors or loses a
    // profile. Re-render a recent single region with CURRENT pixels only.
    // Never bridge a cut, an empty patch or a contrary prediction.
    if (selected.count==1 && valid.count==1 && !((UBTrack *)valid.firstObject).misses) {
        recent=selected;
        recentTime=now;
    } else if (!selected.count && recent.count && now-recentTime<.42 &&
               sceneChange<15 && (o.mode==Women || o.mode==Men)) {
        CGRect patch;
        [recent.firstObject getValue:&patch size:sizeof(patch)];
        patch.origin.y=1-CGRectGetMaxY(patch);
        double cost;
        CGPoint d=motion(&prior,&grid,patch,&cost);
        BOOL conflict=NO;
        int target=o.mode==Women ? -1 : 1;
        for (UBTrack *t in valid) {
            if (CGRectIntersectsRect(t.box,patch) &&
                (t.vote.candidate==-target || t.vote.confirmed==-target)) conflict=YES;
        }
        if (!conflict && cost<27) {
            patch=CGRectOffset(patch,d.x,d.y);
            patch.origin.y=1-CGRectGetMaxY(patch);
            [selected addObject:[NSValue valueWithCGRect:CGRectIntersection(patch,unit)]];
            recent=selected;
        } else recent=nil;
    } else if (selected.count>1) recent=nil;
    prior=grid;
    previous = valid;
    return selected;
}

static NSArray *detect(CIImage *image, Options o, unsigned epoch, BOOL hot) {
    return analyze(image,o,epoch,hot,NO);
}

#if !TARGET_OS_OSX
#import "Media.h"
// Map selected rectangles to instance IDs by sampling their centers.
static UIImage *silhouette(CIImage *image, NSArray *boxes) {
    CGFloat s = MIN(1.,448./MAX(image.extent.size.width,image.extent.size.height));
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCIImage:[image imageByApplyingTransform:CGAffineTransformMakeScale(s,s)] options:@{}];
    VNGeneratePersonInstanceMaskRequest *request = [VNGeneratePersonInstanceMaskRequest new];
    if (![handler performRequests:@[request] error:nil]) return nil;
    VNInstanceMaskObservation *obs = request.results.firstObject;
    CVPixelBufferRef labels = obs.instanceMask;
    if (!labels || CVPixelBufferGetPixelFormatType(labels)!=kCVPixelFormatType_OneComponent8 ||
        CVPixelBufferLockBaseAddress(labels,kCVPixelBufferLock_ReadOnly)) return nil;
    NSMutableIndexSet *ids = [NSMutableIndexSet new];
    uint8_t *base = CVPixelBufferGetBaseAddress(labels);
    for (NSValue *value in boxes) {
        CGRect r = value.CGRectValue;
        size_t x = CGRectGetMidX(r)*CVPixelBufferGetWidth(labels);
        size_t y = CGRectGetMidY(r)*CVPixelBufferGetHeight(labels);
        int label = base[y*CVPixelBufferGetBytesPerRow(labels)+x];
        if (label) [ids addIndex:label];
    }
    CVPixelBufferUnlockBaseAddress(labels,kCVPixelBufferLock_ReadOnly);
    if (!ids.count) return nil;
    CVPixelBufferRef mask = [obs generateMaskForInstances:ids error:nil];
    if (!mask) return nil;
    CIImage *alpha = [[CIImage imageWithCVPixelBuffer:mask] imageByApplyingFilter:@"CIMaskToAlpha"];
    CGImageRef pic = [ci createCGImage:alpha fromRect:alpha.extent];
    CVPixelBufferRelease(mask);
    if (!pic) return nil;
    UIImage *result = [UIImage imageWithCGImage:pic];
    CGImageRelease(pic);
    return result;
}

// Render only the selected rectangles, at reduced resolution. Core Image evaluates
// the cropped extent lazily, so a small face does not require a full-frame blur.
static NSArray *render(CIImage *image, NSArray *boxes, Options o) {
    CGFloat scale = MIN(1.,480./MAX(image.extent.size.width,image.extent.size.height));
    CIImage *small = [image imageByApplyingTransform:CGAffineTransformMakeScale(scale,scale)];
    CIImage *blur = [[small imageByClampingToExtent] imageByApplyingGaussianBlurWithSigma:4+5*o.strength];
    NSMutableArray *tiles = [NSMutableArray new];
    for (NSValue *box in boxes) {
        CGRect r = box.CGRectValue;
        r.origin.y = 1-CGRectGetMaxY(r);
        CGRect crop = CGRectIntegral(VNImageRectForNormalizedRect(r,small.extent.size.width,small.extent.size.height));
        CGImageRef pic = [ci createCGImage:blur fromRect:crop];
        if (!pic) return @[];
        [tiles addObject:CFBridgingRelease(pic)];
    }
    return tiles;
}

static void show(CALayer *layer, CGSize size, NSArray *boxes, UIImage *shape, NSArray *tiles) {
    // A render failure is not a negative detection. Replace the previous
    // overlay and install its successor within one Core Animation transaction.
    static double lastPaint;
    if (boxes.count && !tiles.count && CACurrentMediaTime()-lastPaint<.20) return;
    if (!tiles.count || !layer.superlayer) {
        [cover removeFromSuperlayer]; cover=nil;
        return;
    }
    CGRect bounds = layer.bounds;
    NSString *gravity = layer == webVideo ? AVLayerVideoGravityResizeAspect : [(AVPlayerLayer *)layer videoGravity];
    CGRect video = bounds;
    if (![gravity isEqual:AVLayerVideoGravityResize]) {
        CGFloat sx = bounds.size.width/size.width, sy = bounds.size.height/size.height;
        CGFloat scale = [gravity isEqual:AVLayerVideoGravityResizeAspectFill] ? MAX(sx,sy) : MIN(sx,sy);
        video = CGRectMake(CGRectGetMidX(bounds)-size.width*scale/2,CGRectGetMidY(bounds)-size.height*scale/2,size.width*scale,size.height*scale);
    }
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    [cover removeFromSuperlayer];
    cover = [CALayer layer];
    cover.frame = bounds;
    cover.masksToBounds = YES;
    video = CGRectOffset(video,-bounds.origin.x,-bounds.origin.y);
    for (NSUInteger i=0;i<tiles.count;i++) {
        CGRect r = [boxes[i] CGRectValue];
        CALayer *tile = [CALayer layer];
        tile.frame = CGRectOffset(VNImageRectForNormalizedRect(r,video.size.width,video.size.height),video.origin.x,video.origin.y);
        CGRect visible=CGRectIntersection(tile.frame,cover.bounds);
        CGFloat vw=visible.size.width/MAX(1,cover.bounds.size.width);
        CGFloat vh=visible.size.height/MAX(1,cover.bounds.size.height);
        if (CGRectIsEmpty(visible) || vw*vh>.91 || (vw>.96 && vh>.80)) continue;
        tile.contents = tiles[i];
        tile.cornerRadius = 8;
        tile.masksToBounds = YES;
        [cover addSublayer:tile];
    }
    if (shape) {
        CALayer *mask = [CALayer layer];
        mask.frame = video;
        mask.contents = (__bridge id)shape.CGImage;
        cover.mask = mask;
    }
    [layer addSublayer:cover];
    lastPaint=CACurrentMediaTime();
    [CATransaction commit];
}

#import "Pictures.h"

static void submit(CALayer *layer, CVPixelBufferRef buffer, NSData *jpeg) {
    double now = CACurrentMediaTime();
    if ((!buffer && !jpeg) || layer != active || now < due || atomic_exchange(&busy,true)) return;
    unsigned epoch = generation;
    if (buffer) CVPixelBufferRetain(buffer);
    // Capture callbacks already run on the main queue.
    Options o = opt;
    BOOL useDOM = jpeg && !fullscreen;
    BOOL hot = NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateSerious;
    due = hot ? now+.30 : 0;
    lastFrame = now;
    dispatch_async(worker, ^{ @autoreleasepool {
        os_signpost_interval_begin(logHandle,OS_SIGNPOST_ID_EXCLUSIVE,"Vision");
        if (!ci) ci = [CIContext contextWithOptions:@{kCIContextCacheIntermediates:@NO}];
        CIImage *image = jpeg ? [CIImage imageWithData:jpeg] : [CIImage imageWithCVPixelBuffer:buffer];
        if (!image || CGRectIsEmpty(image.extent)) {
            if (buffer) CVPixelBufferRelease(buffer);
            os_signpost_interval_end(logHandle,OS_SIGNPOST_ID_EXCLUSIVE,"Vision");
            busy=false; return;
        }
        CGSize size = image.extent.size;
        NSArray *boxes = detect(image,o,epoch,hot);
        BOOL retrySoon=needsConfirmation && !hot;
        BOOL refine = !useDOM && o.silhouette && !hot && !o.faces && boxes.count;
        NSArray *tiles = useDOM ? nil : render(image,boxes,o);
        // New silhouettes start with the body rectangle. Refine in place
        // once Vision has the instance mask, without holding up first paint.
        if (refine && tiles.count) dispatch_async(dispatch_get_main_queue(), ^{
            if (epoch==generation && layer==active && !cover && CACurrentMediaTime()-now<.4)
                show(layer,size,boxes,nil,tiles);
        });
        UIImage *shape=refine ? silhouette(image,boxes) : nil;
        if (buffer) CVPixelBufferRelease(buffer);
        os_signpost_interval_end(logHandle,OS_SIGNPOST_ID_EXCLUSIVE,"Vision");
        dispatch_async(dispatch_get_main_queue(), ^{
            if (epoch == generation && layer == active && CACurrentMediaTime()-now < .4)
            {
                retryFrame=retrySoon;
                if (useDOM) paintWeb(@"video",videoID,boxes,0,0);
                else show(layer,size,boxes,shape,tiles);
            }
            busy = false;
        });
    }});
}

static void resetVideo(void) {
    generation++; due = 0; lastFrame=0;
    if (lastBuffer) { CVPixelBufferRelease(lastBuffer); lastBuffer=NULL; }
    retryFrame=NO; requested=0;
    fullHost=nil;
    [webVideo removeFromSuperlayer]; webVideo=nil; web=nil; waiting=NO; videoID=0;
    [cover removeFromSuperlayer]; cover = nil;
    if (output && [item.outputs containsObject:output]) [item removeOutput:output];
    item = nil; output = nil; active = nil; activeRenderer = nil;
}

static void reset(void) {
    clearPictures();
    resetVideo();
}

// Browser video is composited in a separate process. Only read an origin-clean
// visible video in an isolated content world, never the surrounding page.
static WKWebView *visibleBrowser(UIView *v, UIWindow *window) {
    if (v.hidden || v.alpha<.01 || !CGRectIntersectsRect([v convertRect:v.bounds toView:window],window.bounds)) return nil;
    if ([v isKindOfClass:WKWebView.class] && v.bounds.size.width>150 && v.bounds.size.height>120)
        return (WKWebView *)v;
    for (UIView *child in v.subviews.reverseObjectEnumerator) {
        WKWebView *found = visibleBrowser(child,window);
        if (found) return found;
    }
    return nil;
}

static void browserFrame(void) {
    if (waiting) return;
    waiting=YES; requested=CACurrentMediaTime();
    unsigned epoch=generation;
    NSString *script = @"(()=>{let v,r,max=0;for(const e of document.querySelectorAll('video')){"
    "if(e.readyState<2||!e.videoWidth||e.ended||e.mediaKeys)continue;"
    "const b=e.getBoundingClientRect(),a=(Math.min(innerWidth,b.right)-Math.max(0,b.left))*(Math.min(innerHeight,b.bottom)-Math.max(0,b.top));"
    "if(e.webkitDisplayingFullscreen||e.webkitPresentationMode==='fullscreen'){v=e;r=b;break}"
    "if(b.right>0&&b.bottom>0&&b.left<innerWidth&&b.top<innerHeight&&a>Math.max(max,4096)){v=e;r=b;max=a}}"
    "if(!v)return null;const c=globalThis.ubCanvas||=document.createElement('canvas');"
    "if(globalThis.ubVideo!==v){globalThis.ubVideo=v;globalThis.ubID=(globalThis.ubID||0)+1;c.width=0}"
    "if(v.currentTime===globalThis.ubTime&&c.width&&performance.now()-globalThis.ubRead<(v.paused?150:40))return false;"
    "globalThis.ubTime=v.currentTime;globalThis.ubRead=performance.now();"
    "const s=Math.min(1,448/Math.max(v.videoWidth,v.videoHeight)),w=Math.round(v.videoWidth*s),h=Math.round(v.videoHeight*s);"
    "if(c.width!==w||c.height!==h){c.width=w;c.height=h}"
    "const ctx=c.getContext('2d');ctx.drawImage(v,0,0,w,h);"
    "const fit=getComputedStyle(v).objectFit,k=(fit==='cover'?Math.max:Math.min)(r.width/w,r.height/h);"
    "const dw=fit==='fill'?r.width:k*w,dh=fit==='fill'?r.height:k*h;"
    "return [r.x+(r.width-dw)/2,r.y+(r.height-dh)/2,dw,dh,innerWidth,globalThis.ubID,c.toDataURL('image/jpeg',.84).split(',')[1]]})()";
    [web evaluateJavaScript:script inFrame:nil inContentWorld:WKContentWorld.defaultClientWorld completionHandler:^(id value,NSError *error){
        if (epoch!=generation) return;
        waiting=NO;
        if ([value isEqual:@NO]) return;
        if (![value isKindOfClass:NSArray.class] || [value count]!=7 || !web || CACurrentMediaTime()-requested>.45) {
            due=CACurrentMediaTime()+.08;
            if (CACurrentMediaTime()-lastFrame>.22) webScript(@"ubMedia.clearVideo()"); return;
        }
        NSArray *a=value;
        CGFloat scale=web.bounds.size.width/MAX(1,[a[4] doubleValue]);
        if (videoID!=[a[5] intValue]) { generation++; videoID=[a[5] intValue]; [cover removeFromSuperlayer]; cover=nil; }
        [CATransaction begin]; [CATransaction setDisableActions:YES];
        webVideo.frame=fullscreen ? webVideo.superlayer.bounds : CGRectMake([a[0] doubleValue]*scale,[a[1] doubleValue]*scale+web.scrollView.adjustedContentInset.top,[a[2] doubleValue]*scale,[a[3] doubleValue]*scale);
        [CATransaction commit];
        submit(webVideo,NULL,[[NSData alloc] initWithBase64EncodedString:a[6] options:0]);
    }];
}

static void findVideo(CALayer *p, UIWindow *w, CALayer **best, CGFloat *area) {
    if (p.hidden || p.opacity < .01 || p == cover || p == button.layer) return;
    if ([p isKindOfClass:AVPlayerLayer.class] || [p isKindOfClass:AVSampleBufferDisplayLayer.class]) {
        CGRect r = CGRectIntersection(w.bounds,[p convertRect:p.bounds toLayer:w.layer]);
        if (r.size.width*r.size.height > *area) { *area = r.size.width*r.size.height; *best = p; }
    }
    for (CALayer *child in p.sublayers) findVideo(child,w,best,area);
}

// WebKit keeps the HTML video in the original tab while AVKit presents it.
static AVPlayerViewController *playerController(UIViewController *controller) {
    if ([controller isKindOfClass:AVPlayerViewController.class]) return (AVPlayerViewController *)controller;
    for (UIViewController *child in controller.childViewControllers) {
        AVPlayerViewController *found=playerController(child);
        if (found) return found;
    }
    return nil;
}

// WebKit can present an AVKit view without an AVPlayerViewController child.
// Use the controls' own parent so the video stays below our tiles.
static UIView *playbackControls(UIView *root) {
    NSString *name=NSStringFromClass(root.class);
    if ([name hasPrefix:@"AV"] && [name containsString:@"ControlsView"] &&
        root.bounds.size.width>200 && root.bounds.size.height>160) return root;
    for (UIView *child in root.subviews) {
        UIView *found=playbackControls(child);
        if (found) return found;
    }
    return nil;
}

static NSArray *names;

static UIView *panel;
static void refresh(void) {
    [button setTitle:@[@"◎",@"Ж",@"М",@"Все",@"?"][opt.mode] forState:UIControlStateNormal];
    BOOL removing = music && [NSUserDefaults.standardUserDefaults boolForKey:@"LCMusicFilter.enabled"];
    [button setImage:music ? [UIImage systemImageNamed:removing ? @"music.note.slash" : @"music.note"] : nil forState:UIControlStateNormal];
    button.tintColor=UIColor.whiteColor;
    button.titleLabel.font=[UIFont boldSystemFontOfSize:15];
    button.accessibilityLabel = [@"Фильтры · " stringByAppendingString:names[opt.mode]];
    button.backgroundColor = opt.mode ? [UIColor colorWithRed:.18 green:.32 blue:.76 alpha:.9] : [UIColor colorWithWhite:.1 alpha:.8];
}
@interface UBController : NSObject
+ (void)tick;
@end
static void togglePanel(void) {
    if (panel) { [panel removeFromSuperview]; panel = nil; return; }
    UIWindow *w = button.window;
    CGFloat height=music?322:272;
    panel = [[UIView alloc] initWithFrame:CGRectMake((w.bounds.size.width-308)/2,(w.bounds.size.height-height)/2,308,height)];
    panel.backgroundColor = [UIColor colorWithWhite:.08 alpha:.97];
    panel.layer.cornerRadius = 22;
    panel.autoresizingMask = UIViewAutoresizingFlexibleLeftMargin|UIViewAutoresizingFlexibleRightMargin|UIViewAutoresizingFlexibleTopMargin|UIViewAutoresizingFlexibleBottomMargin;
    if (music) {
        UIButton *audio=[UIButton buttonWithType:UIButtonTypeCustom];
        audio.frame=CGRectMake(16,13,276,44);
        audio.layer.cornerRadius=12;
        BOOL enabled=[NSUserDefaults.standardUserDefaults boolForKey:@"LCMusicFilter.enabled"];
        [audio setTitle:enabled ? @"Удаление музыки включено" : @"Удаление музыки выключено" forState:UIControlStateNormal];
        audio.backgroundColor=enabled ? [UIColor colorWithRed:.09 green:.44 blue:.28 alpha:1] : [UIColor colorWithWhite:.22 alpha:1];
        audio.titleLabel.font=[UIFont systemFontOfSize:16 weight:UIFontWeightMedium];
        [audio addAction:[UIAction actionWithHandler:^(UIAction *action){
            [music sendActionsForControlEvents:UIControlEventTouchUpInside];
            refresh();
            togglePanel(); togglePanel();
        }] forControlEvents:UIControlEventTouchUpInside];
        [panel addSubview:audio];
    }
    NSArray *rows = @[@[@"Выкл.",@"Женщин",@"Мужчин"],@[@"Всех",@"Неопределённых"],@[@"Тело",@"Лицо",@"Силуэт"],@[@"Слабо",@"Средне",@"Сильно"],@[@"Размывать при сомнении",@"Закрыть"]];
    int current[] = {opt.mode,opt.mode-3,opt.faces?1:opt.silhouette?2:0,opt.strength,opt.uncertain?0:-1};
    for (int i=0;i<5;i++) {
        NSArray *row = rows[i];
        CGFloat width = 280./row.count;
        for (int j=0;j<row.count;j++) {
            UIButton *b = [UIButton buttonWithType:UIButtonTypeCustom];
            b.frame=CGRectMake(16+width*j+(i==4 && j ? 62:0),13+(music?50:0)+i*50,width-4+(i==4?(j?-62:62):0),44);
            b.titleLabel.font = [UIFont systemFontOfSize:15 weight:UIFontWeightMedium];
            [b setTitle:row[j] forState:UIControlStateNormal];
            b.layer.cornerRadius=12;
            b.backgroundColor = current[i]==j ? UIColor.systemBlueColor : [UIColor colorWithWhite:.22 alpha:1];
            [b addAction:[UIAction actionWithHandler:^(UIAction *action){
                togglePanel();
                if (i==4 && j) return;
                reset();
                if (i<2) opt.mode=i*3+j;
                if (i==2) { opt.faces=j==1; opt.silhouette=j==2; }
                if (i==3) opt.strength=j;
                if (i==4) opt.uncertain=!opt.uncertain;
                [NSUserDefaults.standardUserDefaults setObject:@[@(opt.mode),@(opt.strength),@(opt.faces),@(opt.uncertain),@(opt.silhouette)] forKey:@"UniversalBlur.v1"];
                refresh();
                frameLink.paused=!opt.mode;
                if (opt.mode) [UBController tick];
                if (i>=2) togglePanel();
            }] forControlEvents:UIControlEventTouchUpInside];
            [panel addSubview:b];
        }
    }
    [w addSubview:panel];
}
@implementation UBController
+ (void)drag:(UIPanGestureRecognizer *)pan {
    CGPoint d = [pan translationInView:button.window];
    button.center = CGPointMake(button.center.x+d.x,button.center.y+d.y);
    [pan setTranslation:CGPointZero inView:button.window];
}
+ (void)capture:(CADisplayLink *)link {
    if (!active || busy || CACurrentMediaTime()<due || !opt.mode ||
        UIApplication.sharedApplication.applicationState!=UIApplicationStateActive) return;
    if (web) { browserFrame(); return; }
    if (activeRenderer) {
        CVPixelBufferRef frame=[activeRenderer copyDisplayedPixelBuffer];
        if (!frame) return;
        // Keep one reference to prevent address reuse while comparing frames.
        if (frame==lastBuffer && !retryFrame && CACurrentMediaTime()-lastFrame<.15) {
            CVPixelBufferRelease(frame);
            return;
        }
        if (lastBuffer) CVPixelBufferRelease(lastBuffer);
        lastBuffer=frame;
        submit(active,frame,nil);
        return;
    }
    if (!output) return;
    CMTime time=[output itemTimeForHostTime:link.targetTimestamp];
    if (![output hasNewPixelBufferForItemTime:time]) return;
    CVPixelBufferRef buf=[output copyPixelBufferForItemTime:time itemTimeForDisplay:NULL];
    if (buf) { submit(active,buf,nil); CVPixelBufferRelease(buf); }
}
+ (void)tick {
    UIWindow *w = nil, *base=nil;
    UIViewController *full=nil;
    UIButton *audio=nil;
    for (UIWindowScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if (![scene isKindOfClass:UIWindowScene.class] || scene.activationState!=UISceneActivationStateForegroundActive) continue;
        for (UIWindow *candidate in scene.windows) {
            if (candidate.hidden || !candidate.alpha) continue;
            if (candidate.windowLevel==UIWindowLevelNormal && (!base || candidate.isKeyWindow)) base=candidate;
            for (UIView *control in candidate.subviews) {
                if (![NSStringFromClass(control.class) isEqualToString:@"LCMusicControl"]) continue;
                for (UIView *v in control.subviews)
                    if ([v isKindOfClass:UIButton.class] && [v.accessibilityIdentifier isEqual:@"LCMusicFilter.Toggle"]) audio=(UIButton *)v;
            }
            UIViewController *vc=candidate.rootViewController;
            while (vc.presentedViewController) vc=vc.presentedViewController;
            if ([NSStringFromClass(vc.class) hasPrefix:@"AVFullScreen"]) {
                full=vc; w=candidate;
            }
        }
        if (!w) w=base;
    }
    if (music!=audio) {
        music.superview.hidden=NO;
        music=audio;
        if (panel) togglePanel();
        refresh();
    }
    music.superview.hidden=YES;
    if (fullscreen!=(full!=nil)) {
        reset(); fullscreen=full!=nil;
        if (panel) togglePanel();
    }
    if (!w) { if (active || pictures.count) reset(); return; }
    if (button.window != w) {
        reset(); [w addSubview:button]; button.frame=CGRectMake(10,CGRectGetMidY(w.bounds),54,44);
    }
    CGPoint c = button.center;
    button.center=CGPointMake(MAX(28,MIN(w.bounds.size.width-28,c.x)),MAX(w.safeAreaInsets.top+23,MIN(w.bounds.size.height-w.safeAreaInsets.bottom-23,c.y)));
    [w bringSubviewToFront:button];
    if (panel) [w bringSubviewToFront:panel];
    button.layer.borderColor = (!opt.mode ? UIColor.lightGrayColor : !active ? UIColor.systemRedColor : CACurrentMediaTime()-lastFrame>.85 ? UIColor.systemOrangeColor : UIColor.systemGreenColor).CGColor;
    WKWebView *browser=base ? visibleBrowser(base,base) : nil;
    if (browser && !full) lastBrowser=browser;
    if (!opt.mode) return;
    CALayer *layer = nil; CGFloat area = 4096;
    findVideo(w.layer,w,&layer,&area);
    if (full && (lastBrowser || browser)) {
        AVPlayerViewController *player=playerController(full);
        UIView *controls=player.contentOverlayView ? nil : playbackControls(full.view);
        UIView *host=player.contentOverlayView ?: controls.superview ?: full.view;
        WKWebView *tab=lastBrowser ?: browser;
        if (web!=tab || fullHost!=host || !webVideo.superlayer) {
            reset(); web=tab; fullHost=host;
            webVideo=[CALayer layer]; active=webVideo;
            if (player.contentOverlayView) [host.layer addSublayer:webVideo];
            else if (controls) [host.layer insertSublayer:webVideo below:controls.layer];
            else if (layer) [layer addSublayer:webVideo];
            else [host.layer addSublayer:webVideo];
        }
        if (cover && CACurrentMediaTime()-lastFrame>.7) { [cover removeFromSuperlayer]; cover=nil; }
        return;
    }
    if (!layer) {
        if (browser) {
            if (web!=browser) {
                reset(); web=browser; webVideo=[CALayer layer]; active=webVideo;
                prepareWeb();
            }
            scanWeb();
            if (CACurrentMediaTime()-lastFrame>.6) { [cover removeFromSuperlayer]; cover=nil; }
            return;
        }
    }
    AVPlayerItem *next = [layer isKindOfClass:AVPlayerLayer.class] ? ((AVPlayerLayer *)layer).player.currentItem : nil;
    if (layer != active || item != next || (!layer && (cover || output || webVideo))) {
        if (web) clearPictures();
        resetVideo(); active = layer;
        NSLog(@"UniversalBlur video %@",NSStringFromClass(layer.class));
        if (next) {
            item = next;
            output = [[AVPlayerItemVideoOutput alloc] initWithPixelBufferAttributes:nil];
            [next addOutput:output];
        } else if ([layer isKindOfClass:AVSampleBufferDisplayLayer.class]) {
            id renderer = ((AVSampleBufferDisplayLayer *)layer).sampleBufferRenderer;
            // Do not retain the display layer from its renderer.
            activeRenderer = renderer;
        }
    }
    scanPictures(w);
    if (cover && CACurrentMediaTime()-lastFrame > .85) { [cover removeFromSuperlayer]; cover=nil; }
}
@end

__attribute__((constructor)) static void start(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        worker = dispatch_queue_create("UniversalBlur.analysis",dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0));
        logHandle = os_log_create("UniversalBlur","performance");

        names = @[@"Выкл.",@"Женщин",@"Мужчин",@"Всех",@"Только неопределённых"];
        NSArray *a = [NSUserDefaults.standardUserDefaults arrayForKey:@"UniversalBlur.v1"];
        opt = (Options){Off,2};
        if (a.count==5 && [a[0] unsignedIntegerValue]<5 && [a[1] unsignedIntegerValue]<3)
            opt=(Options){[a[0] intValue],[a[1] intValue],[a[2] boolValue],[a[3] boolValue],[a[4] boolValue]};
        button = [UIButton buttonWithType:UIButtonTypeCustom];
        button.layer.cornerRadius=22; button.layer.borderWidth=1;
        [button addAction:[UIAction actionWithHandler:^(UIAction *a){ togglePanel(); }] forControlEvents:UIControlEventTouchUpInside];
        [button addGestureRecognizer:[[UIPanGestureRecognizer alloc] initWithTarget:UBController.class action:@selector(drag:)]];
        refresh();
        NSRunLoop *loop=NSRunLoop.mainRunLoop;
        [loop addTimer:[NSTimer timerWithTimeInterval:.12 repeats:YES block:^(NSTimer *t){ [UBController tick]; }] forMode:NSRunLoopCommonModes];
        frameLink=[CADisplayLink displayLinkWithTarget:UBController.class selector:@selector(capture:)];
        frameLink.preferredFrameRateRange=CAFrameRateRangeMake(30,60,60);
        frameLink.paused=!opt.mode;
        [frameLink addToRunLoop:loop forMode:NSRunLoopCommonModes];
    });
}

#endif
