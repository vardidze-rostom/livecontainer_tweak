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
#import "Voice.h"
#import <dlfcn.h>
#import <stdatomic.h>
#import <os/signpost.h>

enum { Off, Women, Men, Everyone, Unknown };
enum { Solid, Mosaic, Strong };
typedef struct { int mode, style; BOOL faces, uncertain, silhouette; } Options;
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
static MLModel *models[4];
static os_log_t logHandle;
static double regionSceneChange;

typedef struct { float v[256]; } UBFacePatch;
@interface UBTrack : NSObject
@property UBFacePatch patch;
@property BOOL hasPatch;
@property CGRect box, face;
@property double checked, seen, since, altChecked, supported, roll, yaw, pitch, conflictSince;
@property UBVote vote;
@property int misses;
@property BOOL fromFace, recovered, altFemale, child, childFirm, fairAdultFemale, fairRescue, visualFemale, fairFemaleMatch, closeFemale;
@property int altRun, fairRun;
@property double childChecked, childPrev1, childPrev2;
@property int childChecks;
@property double refAt;
@property BOOL fairHasGender, wideMale;
@property double fairFemale;
@property BOOL hasVoice;
@property double voiceFemale;
@property int memoryLabel;
@property BOOL memoryVoice;
@property double memoryAt, personAt;
@property int strongFemaleRun;
@property double strongFemaleAt, closeFemaleAt;
@property(nonatomic,strong) NSData *reference;
@property CGRect anchor, measuredBody;
@property CGFloat splitEdge; // positive for a left boundary, negative for a right boundary
@end
@implementation UBTrack
@end

// Worker queue only. CI coordinates and Vision rectangles both start at bottom left.
typedef struct { const void *image; int model; CGRect rect; double value; } UBPredictionCache;
static UBPredictionCache predictionCache[48];
static int predictionCacheNext;
typedef struct { const void *image; CGRect face; double roll; double value; } UBScoreCache;
static UBScoreCache faceScoreCache[32], mirrorScoreCache[16];
static int faceScoreCacheNext, mirrorScoreCacheNext;

static void clearAnalysisCaches(void) {
    for (int i=0;i<48;i++) if (predictionCache[i].image) {
        id old=(__bridge_transfer id)predictionCache[i].image; (void)old;
    }
    for (int i=0;i<32;i++) if (faceScoreCache[i].image) {
        id old=(__bridge_transfer id)faceScoreCache[i].image; (void)old;
    }
    for (int i=0;i<16;i++) if (mirrorScoreCache[i].image) {
        id old=(__bridge_transfer id)mirrorScoreCache[i].image; (void)old;
    }
    memset(predictionCache,0,sizeof(predictionCache));
    memset(faceScoreCache,0,sizeof(faceScoreCache));
    memset(mirrorScoreCache,0,sizeof(mirrorScoreCache));
    predictionCacheNext=faceScoreCacheNext=mirrorScoreCacheNext=0;
}
static void cacheImage(const void **slot, CIImage *image) {
    if (*slot) { id old=(__bridge_transfer id)((void *)*slot); (void)old; }
    *slot=(__bridge_retained void *)image;
}
static CGColorSpaceRef srgbColorSpace(void) {
    static CGColorSpaceRef space;
    if (!space) space=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    return space;
}
static CVPixelBufferRef modelInputBuffer(int modelIndex, MLImageConstraint *spec) {
    static CVPixelBufferRef buffers[4];
    static size_t widths[4], heights[4];
    if (modelIndex<0 || modelIndex>=4 || !spec) return NULL;
    size_t w=spec.pixelsWide, h=spec.pixelsHigh;
    if (!w || !h) return NULL;
    if (!buffers[modelIndex] || widths[modelIndex]!=w || heights[modelIndex]!=h) {
        if (buffers[modelIndex]) CVPixelBufferRelease(buffers[modelIndex]);
        NSDictionary *attrs=@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}};
        if (CVPixelBufferCreate(kCFAllocatorDefault,w,h,kCVPixelFormatType_32BGRA,
                                (__bridge CFDictionaryRef)attrs,&buffers[modelIndex])) return NULL;
        widths[modelIndex]=w; heights[modelIndex]=h;
    }
    return buffers[modelIndex];
}
static double predictAttribute(CIImage *image, CGRect rect, int modelIndex) {
    if (!models[modelIndex]) {
        Dl_info info = {};
        if (!dladdr(predictAttribute, &info)) return .5;
        NSString *base = [@(info.dli_fname) stringByDeletingLastPathComponent];
        NSString *modelName=modelIndex==1 ? @"Face" : modelIndex==2 ? @"BodyResNet" : @"Body";
        NSString *path = [base stringByAppendingPathComponent:[NSString stringWithFormat:@"UBModels/%@.mlmodelc",modelName]];
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsAll;
        NSError *err = nil;
        models[modelIndex] = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:config error:&err];
        if (!models[modelIndex]) { NSLog(@"UniversalBlur model error %@",err); return .5; }
    }
    CGRect crop = CGRectIntersection(image.extent, VNImageRectForNormalizedRect(rect,image.extent.size.width,image.extent.size.height));
    if (crop.size.width < 12 || crop.size.height < 12) return .5;
    for (int i=0;i<48;i++)
        if (predictionCache[i].image==(__bridge const void *)image && predictionCache[i].model==modelIndex &&
            CGRectEqualToRect(predictionCache[i].rect,crop)) return predictionCache[i].value;
    CGImageRef pic = NULL;
    MLModel *model = models[modelIndex];
    MLImageConstraint *spec = model.modelDescription.inputDescriptionsByName[@"pixels"].imageConstraint;
    MLFeatureValue *input = nil;
    CVPixelBufferRef pb = modelInputBuffer(modelIndex,spec);
    if (pb) {
        CIImage *cropped=[[[image imageByCroppingToRect:crop]
            imageByApplyingTransform:CGAffineTransformMakeTranslation(-crop.origin.x,-crop.origin.y)]
            imageByApplyingTransform:CGAffineTransformMakeScale(spec.pixelsWide/crop.size.width,spec.pixelsHigh/crop.size.height)];
        [ci render:cropped toCVPixelBuffer:pb bounds:CGRectMake(0,0,spec.pixelsWide,spec.pixelsHigh) colorSpace:srgbColorSpace()];
        input=[MLFeatureValue featureValueWithPixelBuffer:pb];
    }
    if (!input) {
        pic=[ci createCGImage:image fromRect:crop];
        if (!pic) return .5;
        input=[MLFeatureValue featureValueWithCGImage:pic constraint:spec options:@{MLFeatureValueImageOptionCropAndScale:@(VNImageCropAndScaleOptionScaleFill)} error:nil];
        CGImageRelease(pic);
    }
    if (!input) return .5;
    id provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels":input} error:nil];
    MLMultiArray *scores = [[model predictionFromFeatures:provider error:nil] featureValueForName:@"scores"].multiArrayValue;
    double value = scores.count >= 2 ? scores[modelIndex ? 1 : 0].doubleValue : NAN;
    UBPredictionCache *entry=&predictionCache[predictionCacheNext++ % 48];
    cacheImage(&entry->image,image); entry->model=modelIndex; entry->rect=crop; entry->value=value;
    return value;
}

static double classify(CIImage *image, CGRect rect, BOOL face) {
    double score=predictAttribute(image,rect,face ? 1 : 0);
    return isfinite(score) ? score : .5;
}

// At the side of a group, a bent figure can include the neighbour's
// arms in the lower crop. Require agreement on two of three shoulder crops.
static BOOL sideUpperFemale(CIImage *image, CGRect box) {
    if (CGRectGetMidX(box)<.5) {
        image=[image imageByApplyingOrientation:kCGImagePropertyOrientationUpMirrored];
        box.origin.x=1-CGRectGetMaxX(box);
    }
    CGRect upper=box;
    upper.size.height*=.44;
    upper.origin.y=CGRectGetMaxY(box)-upper.size.height;
    int matches=0, shoulders=0, heads=0;
    CGRect head=upper;
    head.size.height=.32*box.size.height;
    head.origin.y=CGRectGetMaxY(box)-head.size.height;
    for (int i=0;i<3;i++) {
        CGRect crop=CGRectInset(upper,i*.06*upper.size.width,0);
        double value=classify(image,crop,NO);
        if (value<.33 && predictAttribute(image,crop,2)<.30) matches++;
        if (matches>=2) return YES;
        if (value<.42) shoulders++;
        if (classify(image,CGRectInset(head,i*.06*head.size.width,0),NO)<.26) heads++;
    }
    return shoulders==3 && heads>=2;

}

static double bodyScore(CIImage *image, CGRect rect, BOOL resnet) {
    if (resnet) {
        double score=predictAttribute(image,rect,2);
        if (isfinite(score) && models[2] && fabs(score-.5)>.35) return score;
    }
    return classify(image,rect,NO);
}

// Rotate around the face centre in pixel space, preserving the original
// extent. The classifier expects an upright crop with little background.
static CIImage *alignedFace(CIImage *image, CGRect face, double roll) {
    CGFloat x=CGRectGetMidX(face)*image.extent.size.width;
    CGFloat y=CGRectGetMidY(face)*image.extent.size.height;
    CGAffineTransform tr=CGAffineTransformMakeTranslation(x,y);
    tr=CGAffineTransformRotate(tr,-roll);
    tr=CGAffineTransformTranslate(tr,-x,-y);
    return [[[image imageByClampingToExtent] imageByApplyingTransform:tr] imageByCroppingToRect:image.extent];
}
static double faceScoreCompute(CIImage *image, CGRect face, double roll) {
    if (fabs(roll)<.12) {
        double base=classify(image,face,YES);
        // Washed-out close-ups can be confidently misclassified. Require
        // agreement at two contrasts and slightly different framing.
        if (MAX(face.size.width,face.size.height)<.32 || fabs(base-.5)>.24) return base;
        CIImage *enhanced=[image imageByApplyingFilter:@"CIColorControls" withInputParameters:@{@"inputContrast":@1.5}];
        double first=classify(enhanced,face,YES);
        if (fabs(first-.5)<.46 || (first-.5)*(base-.5)>=0) return base;
        enhanced=[image imageByApplyingFilter:@"CIColorControls" withInputParameters:@{@"inputContrast":@1.8}];
        double second=classify(enhanced,CGRectOffset(face,0,-.06*face.size.height),YES);
        if ((first-.5)*(second-.5)>0 && fabs(second-.5)>.46) return (first+second)*.5;
        return base;
    }
    CIImage *upright=alignedFace(image,face,roll);
    double score=classify(upright,face,YES);
    if (fabs(score-.5)>=.30) return score;
    CGRect inner=CGRectInset(face,.06*face.size.width,.06*face.size.height);
    double second=classify(upright,inner,YES);
    if ((score-.5)*(second-.5)>0) return .5*(score+second);
    return .5;
}
static double faceScore(CIImage *image, CGRect face, double roll) {
    for (int i=0;i<32;i++) {
        UBScoreCache *e=&faceScoreCache[i];
        if (e->image==(__bridge const void *)image && CGRectEqualToRect(e->face,face) && e->roll==roll)
            return e->value;
    }
    double value=faceScoreCompute(image,face,roll);
    UBScoreCache *e=&faceScoreCache[faceScoreCacheNext++ % 32];
    cacheImage(&e->image,image); e->face=face; e->roll=roll; e->value=value;
    return value;
}

// A profile face can flip between classes when the image is mirrored.
// Require both orientations to support a decision; if they disagree, the
// face is not reliable enough to overrule the body or a tracked label.
static double faceScoreMirror(CIImage *image, CGRect face, double roll) {
    for (int i=0;i<16;i++) {
        UBScoreCache *e=&mirrorScoreCache[i];
        if (e->image==(__bridge const void *)image && CGRectEqualToRect(e->face,face) && e->roll==roll)
            return e->value;
    }
    CGRect extent=image.extent;
    CIImage *mirror=[[image imageByApplyingTransform:CGAffineTransformMakeScale(-1,1)]
        imageByApplyingTransform:CGAffineTransformMakeTranslation(2*extent.origin.x+extent.size.width,0)];
    CGRect mirrored=CGRectMake(1-face.origin.x-face.size.width,face.origin.y,
                               face.size.width,face.size.height);
    double value=faceScore(mirror,mirrored,-roll);
    UBScoreCache *e=&mirrorScoreCache[mirrorScoreCacheNext++ % 16];
    cacheImage(&e->image,image); e->face=face; e->roll=roll; e->value=value;
    return value;
}
// FairFace (ResNet-34) is trained on balanced age groups including children;
// use its age head to keep children out of the Women mask. Input crop must
// be square, like the model's training pipeline.
static double fairFace(CIImage *image, CGRect face, double factor, BOOL upsideDown, double *teen, double *female) {
    if (!models[3]) {
        Dl_info info = {};
        if (!dladdr(fairFace, &info)) return NAN;
        NSString *base = [@(info.dli_fname) stringByDeletingLastPathComponent];
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsAll;
        NSError *err = nil;
        models[3] = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:
            [base stringByAppendingPathComponent:@"UBModels/Child.mlmodelc"]] configuration:config error:&err];
        if (!models[3]) { NSLog(@"UniversalBlur model error %@",err); return NAN; }
    }
    CGFloat W=image.extent.size.width, H=image.extent.size.height;
    CGRect px=VNImageRectForNormalizedRect(face,W,H);
    CGFloat side=MAX(px.size.width,px.size.height)*factor;
    CGPoint c=CGPointMake(CGRectGetMidX(px),CGRectGetMidY(px));
    CGRect crop=CGRectIntersection(CGRectMake(c.x-side/2,c.y-side/2,side,side),image.extent);
    if (CGRectIsEmpty(crop) || MIN(crop.size.width,crop.size.height)<24) return NAN;
    // Core ML's CGImage feature conversion mis-scales non-model-sized crops,
    // so render the square crop to the 224x224 input explicitly.
    CIImage *sub=[image imageByCroppingToRect:crop];
    CIImage *shifted=[sub imageByApplyingTransform:CGAffineTransformMakeTranslation(-crop.origin.x,-crop.origin.y)];
    CIImage *scaled=[[shifted imageByApplyingTransform:CGAffineTransformMakeScale(224/crop.size.width,224/crop.size.height)]
        imageByCroppingToRect:CGRectMake(0,0,224,224)];
    if (upsideDown)
        scaled=[[scaled imageByApplyingTransform:CGAffineTransformMake(-1,0,0,-1,224,224)]
            imageByCroppingToRect:CGRectMake(0,0,224,224)];
    MLImageConstraint *spec=models[3].modelDescription.inputDescriptionsByName[@"pixels"].imageConstraint;
    MLFeatureValue *input=nil;
    CVPixelBufferRef pb=modelInputBuffer(3,spec);
    if (pb) {
        [ci render:scaled toCVPixelBuffer:pb bounds:CGRectMake(0,0,spec.pixelsWide,spec.pixelsHigh) colorSpace:srgbColorSpace()];
        input=[MLFeatureValue featureValueWithPixelBuffer:pb];
    }
    if (!input) {
        CGImageRef pic=[ci createCGImage:scaled fromRect:CGRectMake(0,0,224,224)];
        if (!pic) return NAN;
        input=[MLFeatureValue featureValueWithCGImage:pic constraint:spec options:@{MLFeatureValueImageOptionCropAndScale:@(VNImageCropAndScaleOptionScaleFill)} error:nil];
        CGImageRelease(pic);
    }
    if (!input) return NAN;
    MLDictionaryFeatureProvider *provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels":input} error:nil];
    MLMultiArray *scores=[[models[3] predictionFromFeatures:provider error:nil] featureValueForName:@"scores"].multiArrayValue;
    if (scores.count<18) return NAN;
    double top=-DBL_MAX;
    for (int i=9;i<18;i++) top=MAX(top,scores[i].doubleValue);
    double sum=0, child=0, older=0;
    for (int i=9;i<18;i++) {
        double e=exp(scores[i].doubleValue-top);
        sum+=e;
        if (i<12) child+=e;
        if (i==11) older=e;
    }
    if (teen) *teen=sum>0 ? older/sum : NAN;
    double gtop=MAX(scores[7].doubleValue,scores[8].doubleValue);
    double gf=exp(scores[8].doubleValue-gtop);
    double gm=exp(scores[7].doubleValue-gtop);
    if (female) *female=gf+gm>0 ? gf/(gf+gm) : NAN;
    return sum>0 ? child/sum : NAN;
}

static double faceScoreConsensusWithOriginal(CIImage *image, CGRect face, double roll, double *original) {
    double first=faceScore(image,face,roll);
    double second=faceScoreMirror(image,face,roll);
    if (original) *original=first;
    double a=first-.5, b=second-.5;
    if (a*b<0) {
        if (fabs(a)<.12) return second;
        if (fabs(b)<.12) return first;
        return .5;
    }
    return .5+(a<0 ? -1 : a>0 ? 1 : 0)*MIN(fabs(a),fabs(b));
}

// A wider crop can include the same misleading background at both
// scales. Check the face alone, with support from both orientations.
static BOOL tightPortraitMatch(CIImage *image, CGRect face, double roll, double age, double *female) {
    if (!isfinite(*female) || !(age<.55)) return NO;
    double score=faceScoreConsensusWithOriginal(image,face,roll,NULL);
    if (!(score<=.35)) return NO;
    if (*female>=.95) return YES;
    double tight=NAN;
    double tightAge=fairFace(image,face,1.0,NO,NULL,&tight);
    if (!(tight>=.95 && tightAge<.30)) return NO;
    *female=tight;
    return YES;
}

static const CGFloat portraitWidthLimit = .89;

// An aspect-fill player can zoom a bounded portrait past the full-screen
// guard. Crop its tile in player space, keeping the pixels aligned with the
// subject. Never make an already oversized source box eligible this way.
static CGRect fittedTile(CGRect box, CGRect video, CGRect bounds, CGRect *contents) {
    *contents=CGRectMake(0,0,1,1);
    if (CGRectIsEmpty(bounds) || CGRectIsEmpty(video) || CGRectIsEmpty(box)) return CGRectZero;
    CGRect frame=CGRectOffset(VNImageRectForNormalizedRect(box,video.size.width,video.size.height),
                              video.origin.x,video.origin.y);
    CGRect visible=CGRectIntersection(frame,bounds);
    if (CGRectIsEmpty(visible)) return CGRectZero;
    CGFloat vw=visible.size.width/bounds.size.width, vh=visible.size.height/bounds.size.height;
    if (vw*vh<=.91 && (vw<=.96 || vh<=.80)) return frame;
    if (video.size.width<=bounds.size.width || box.size.width>.91) return CGRectZero;

    CGFloat width=portraitWidthLimit*bounds.size.width;
    CGFloat x=MAX(CGRectGetMinX(visible),MIN(CGRectGetMaxX(visible)-width,CGRectGetMidX(frame)-width/2));
    contents->origin.x=(x-frame.origin.x)/frame.size.width;
    contents->size.width=width/frame.size.width;
    return CGRectMake(x,frame.origin.y,width,frame.size.height);
}

// Face-only detections are common in cropped portraits. Estimate the visible
// extent from head size, stopping at the frame and adjacent people's faces.
static CGRect portraitRegion(CGRect face, NSArray<UBTrack *> *people) {
    CGFloat cx=CGRectGetMidX(face), h=face.size.height;
    CGFloat width=MIN(portraitWidthLimit,3.55*face.size.width);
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

// Two people leaning towards each other can share one visible face. The
// nearest box centre may belong to the person whose face is hidden. Test
// both bodies again outside the shared face before overriding the match.
static CGRect outsideFace(CGRect box,CGRect face) {
    if (CGRectGetMidX(box)<CGRectGetMidX(face))
        box.size.width=face.origin.x-box.origin.x;
    else {
        box.size.width=CGRectGetMaxX(box)-CGRectGetMaxX(face);
        box.origin.x=CGRectGetMaxX(face);
    }
    return box;
}

static BOOL sharedFaceGeometry(CGRect left,CGRect right,CGRect face) {
    CGPoint centre=CGPointMake(CGRectGetMidX(face),CGRectGetMidY(face));
    if (face.size.width<.08 || face.size.height<.05 ||
        !CGRectContainsPoint(left,centre) || !CGRectContainsPoint(right,centre) ||
        CGRectGetMidX(left)>=face.origin.x || CGRectGetMidX(right)<=CGRectGetMaxX(face) ||
        MAX(CGRectGetMidY(left),CGRectGetMidY(right))>=centre.y ||
        MIN(left.size.height,right.size.height)<.35 || overlap(left,right)>.35) return NO;
    return MIN(outsideFace(left,face).size.width,outsideFace(right,face).size.width)>=.20;
}

static BOOL separateLeaningPair(CIImage *image,NSArray<UBTrack *> *tracks,VNFaceObservation *face) {
    UBTrack *left=nil,*right=nil;
    CGRect f=face.boundingBox;
    for (UBTrack *t in tracks) {
        if (t.box.size.width>.85 && t.box.size.height>.78) continue;
        if (!CGRectIsEmpty(t.face)) return NO;
        if (CGRectGetMidX(t.box)<CGRectGetMidX(f)) {
            if (left) return NO;
            left=t;
        } else {
            if (right) return NO;
            right=t;
        }
    }
    if (!left || !right || !sharedFaceGeometry(left.box,right.box,f)) return NO;
    double a=predictAttribute(image,left.box,2),b=predictAttribute(image,right.box,2);
    if (!((a>=.90 && b<=.10) || (a<=.10 && b>=.90))) return NO;
    UBTrack *owner=a>b ? left : right, *other=a>b ? right : left;
    CGRect torso=outsideFace(other.box,f);
    if (!(predictAttribute(image,outsideFace(owner.box,f),2)>=.90 &&
          predictAttribute(image,torso,2)<=.10 && classify(image,torso,NO)<.35 &&
          faceScore(image,f,face.roll.doubleValue)>=.85)) return NO;
    double female=NAN, age=fairFace(image,f,1.2,NO,NULL,&female);
    if (!(female<=.10 && age<.45)) return NO;
    owner.face=f;
    owner.roll=face.roll.doubleValue; owner.yaw=face.yaw.doubleValue; owner.pitch=face.pitch.doubleValue;
    CGFloat edge=owner==left ? CGRectGetMaxX(f) : CGRectGetMinX(f);
    left.splitEdge=-edge;
    right.splitEdge=edge;
    return YES;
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
    for (int dy=oy-4;dy<=oy+4;dy++) for (int dx=ox-4;dx<=ox+4;dx++) {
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

// A blink can move the detected eye line and hence the whole face box.
// Match the central lower face separately, away from eyes and frame edges.
// A 24x24 grid has too few samples here for a distant face.
static BOOL lowerFaceMotion(const UBGrid *prior,const UBGrid *grid,CGRect face,
                            CGPoint expected, CGPoint *delta) {
    if (face.size.width<.28 || face.size.height<.16) return NO;
    CGRect patch=CGRectInset(face,.20*face.size.width,.06*face.size.height);
    patch.size.height*=.48;
    double cost;
    CGPoint shift=motionNear(prior,grid,patch,expected,&cost);
    if (cost>14) return NO;
    *delta=shift;
    return YES;
}

// A clipped face may disappear, move outside the body rectangle or
// briefly return with a poor score. Follow the measured torso instead.
static BOOL nearFrameEdge(CGRect r) {
    return !CGRectIsEmpty(r) && (CGRectGetMaxY(r)>.92 || CGRectGetMinY(r)<.08 ||
        CGRectGetMinX(r)<.06 || CGRectGetMaxX(r)>.94);
}

// A lower crop is common when someone turns away near the camera. One
// missed measurement need not end a confirmed track if the upper body
// remains inside the frame and still matches the last measured pixels.
static BOOL croppedTorsoPresent(UBTrack *old, const UBGrid *grid, double now) {
    CGRect b=old.measuredBody;
    if (!old.fromFace || !old.vote.confirmed || old.misses || old.child || old.childFirm ||
        !old.reference || now<old.seen || now-old.seen>.35 || b.origin.y>=.08 ||
        b.origin.x<.06 || CGRectGetMaxX(b)>.94 || CGRectGetMaxY(b)>.96 ||
        b.size.width<.13 || b.size.height<.34) return NO;
    CGRect chest=CGRectMake(b.origin.x+.18*b.size.width,b.origin.y+.34*b.size.height,
                            .64*b.size.width,.42*b.size.height);
    return difference(old.reference.bytes,grid,chest)<18;
}

// A small face can be assigned to the wrong body during an overlap.
// Recheck only after separation, while independent face evidence is fresh.
static BOOL disputedBack(UBTrack *t, CGSize size, double now) {
    CGRect b=t.box;
    CGFloat width=b.size.width*size.width, height=b.size.height*size.height;
    return t.fromFace && CGRectIsEmpty(t.face) && t.vote.confirmed==1 &&
        t.fairHasGender && t.fairFemale>=.95 && !t.child && !t.childFirm && !t.wideMale &&
        now>=t.childChecked && now-t.childChecked<1.6 && now-t.checked>=.24 &&
        b.origin.x>.025 && CGRectGetMaxX(b)<.975 && b.size.height>=.32 &&
        width>=48 && width>=.18*height && width<=.48*height;
}

static BOOL sameEdgeBody(UBTrack *old, UBTrack *current, const UBGrid *prior,
                         const UBGrid *grid, double now, double sceneChange) {
    if (!old.vote.confirmed || (CGRectIsEmpty(old.face) && !old.fromFace) ||
        old.misses>1 || now-old.seen>.45 || sceneChange>42 ||
        CGRectEqualToRect(current.box,current.face)) return NO;
    if (!nearFrameEdge(current.box) || (!nearFrameEdge(old.face) && !old.fromFace &&
        !nearFrameEdge(current.face))) return NO;
    if (!CGRectIsEmpty(current.face) && !nearFrameEdge(current.face)) return NO;
    // Vision sometimes drops the body one frame before the face.
    CGRect body=CGRectEqualToRect(old.box,old.face) ? portraitRegion(old.face,nil) : old.box;
    CGFloat iou=overlap(body,current.box);
    if (iou<.42) return NO;
    CGRect common=CGRectIntersection(body,current.box);
    if (common.size.width<.15 || common.size.height<.28) return NO;
    CGRect core=CGRectInset(common,.20*common.size.width,.20*common.size.height);
    double cost;
    motion(prior,grid,core,&cost);
    if (sceneChange<29 && cost<(iou>.58 ? 23 : 16) && difference(prior,grid,common)<36) return YES;
    // A zoom can change the mean error abruptly. Require matching pixels
    // both inside the torso and outside BOTH boxes before bridging it.
    if (iou<.58 || common.size.height<.60 || !old.fromFace) return NO;
    CGRect bounds=CGRectUnion(body,current.box);
    int inside=0,outside=0,shirt=0,background=0;
    for (int y=0;y<24;y++) for (int x=0;x<24;x++) {
        CGPoint p=CGPointMake((x+.5)/24,1-(y+.5)/24);
        int delta=0;
        for (int k=0;k<3;k++) delta+=abs(prior->pixel[y][x][k]-grid->pixel[y][x][k]);
        if (CGRectContainsPoint(core,p)) { inside++; shirt+=delta<3*28; }
        else if (!CGRectContainsPoint(bounds,p)) { outside++; background+=delta<3*22; }
    }
    return inside>=16 && outside>=80 && shirt>=.42*inside && background>=.45*outside;
}

#if TARGET_OS_OSX
static BOOL simulateMiss;
static CGRect testBody, testFace;
static double testBodyScore=NAN;
static double testTime, testScore=NAN;
#endif
// Look for distinct silhouettes when the rectangle detector misses a figure.
// Vision returns a top-left mask. Track boxes use bottom-left coordinates.
static NSArray *figureRegions(CIImage *image) {
    VNGeneratePersonSegmentationRequest *seg=[VNGeneratePersonSegmentationRequest new];
    seg.qualityLevel=VNGeneratePersonSegmentationRequestQualityLevelFast;
    seg.outputPixelFormat=kCVPixelFormatType_OneComponent8;
    VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCIImage:image options:@{}];
    if (![handler performRequests:@[seg] error:nil]) return @[];
    CVPixelBufferRef mask=seg.results.firstObject.pixelBuffer;
    if (!mask || CVPixelBufferLockBaseAddress(mask,kCVPixelBufferLock_ReadOnly)) return @[];
    size_t w=CVPixelBufferGetWidth(mask),h=CVPixelBufferGetHeight(mask),stride=CVPixelBufferGetBytesPerRow(mask);
    const uint8_t *base=CVPixelBufferGetBaseAddress(mask);
    enum { N=96, R=2 };
    uint8_t raw[N*N], pixels[N*N];
    for (int y=0;y<N;y++) for (int x=0;x<N;x++)
        raw[y*N+x]=base[(y*h/N)*stride+x*w/N]>=128;
    CVPixelBufferUnlockBaseAddress(mask,kCVPixelBufferLock_ReadOnly);
    // Fast segmentation can split one person into hair, skin and clothing
    // pieces. Bridge small gaps before labels, but keep bounds from the
    // original mask so boxes do not grow.
    for (int y=0;y<N;y++) for (int x=0;x<N;x++) {
        uint8_t on=0;
        for (int dy=-R;dy<=R && !on;dy++) for (int dx=-R;dx<=R;dx++) {
            if (dx*dx+dy*dy>R*R+1) continue;
            int xx=x+dx,yy=y+dy;
            if (xx>=0 && xx<N && yy>=0 && yy<N && raw[yy*N+xx]) { on=1; break; }
        }
        pixels[y*N+x]=on;
    }
    NSMutableArray *boxes=[NSMutableArray new];
    int queue[N*N];
    for (int i=0;i<N*N && boxes.count<12;i++) {
        if (!pixels[i]) continue;
        int left=N,right=0,top=N,bottom=0,end=1,count=0;
        pixels[i]=0; queue[0]=i;
        for (int j=0;j<end;j++) {
            int x=queue[j]%N,y=queue[j]/N;
            if (raw[y*N+x]) {
                left=MIN(left,x); right=MAX(right,x+1); top=MIN(top,y); bottom=MAX(bottom,y+1); count++;
            }
            for (int dy=-1;dy<=1;dy++) for (int dx=-1;dx<=1;dx++) {
                if (x+dx<0 || x+dx>=N || y+dy<0 || y+dy>=N) continue;
                int index=(y+dy)*N+x+dx;
                if (pixels[index]) { pixels[index]=0; queue[end++]=index; }
            }
        }
        if (count<45 || bottom-top<10 || right-left<4) continue;
        CGRect box=CGRectMake(left/(double)N,1-bottom/(double)N,(right-left)/(double)N,(bottom-top)/(double)N);
        if (box.size.width*box.size.height<.87) [boxes addObject:[NSValue valueWithCGRect:box]];
    }
    return boxes;
}

// Written and read on the serial analysis queue, never by photo jobs.
static BOOL needsConfirmation;
// Small normalized face patches from confirmed women in this video. They
// recover the same person after a cut when the age/gender model is
// inconsistent on a small or low-contrast face.
enum { MaxFaceRefs=32 };
static UBFacePatch faceRefs[MaxFaceRefs];
static int faceRefCount, faceRefNext;
static unsigned faceRefEpoch;
static BOOL faceRefReady;
static BOOL facePatch(CIImage *image, CGRect rect, UBFacePatch *out) {
    CGRect r=CGRectIntersection(rect,CGRectMake(0,0,1,1));
    if (r.size.width<.18 || r.size.height<.10) return NO;
    CGRect px=VNImageRectForNormalizedRect(r,image.extent.size.width,image.extent.size.height);
    if (px.size.width<12 || px.size.height<12) return NO;
    unsigned char buf[16*16*4];
    CIImage *small=[image imageByApplyingTransform:CGAffineTransformMake(
        16/px.size.width,0,0,16/px.size.height,
        -px.origin.x*16/px.size.width,-px.origin.y*16/px.size.height)];
    [ci render:small toBitmap:buf rowBytes:64 bounds:CGRectMake(0,0,16,16) format:kCIFormatRGBA8 colorSpace:nil];
    double sum=0, sum2=0, gray[256];
    for (int i=0;i<256;i++) {
        gray[i]=(buf[i*4]+buf[i*4+1]+buf[i*4+2])/3.;
        sum+=gray[i]; sum2+=gray[i]*gray[i];
    }
    double mean=sum/256, var=sum2/256-mean*mean;
    if (var<6) return NO;
    double sd=sqrt(var);
    for (int i=0;i<256;i++) out->v[i]=(float)((gray[i]-mean)/sd);
    return YES;
}
static double facePatchSimilarity(const UBFacePatch *a, const UBFacePatch *b) {
    double dot=0;
    for (int i=0;i<256;i++) dot+=a->v[i]*b->v[i];
    return dot/256.;
}
// Recent face patches remember the gender of each person across cuts.
enum { MaxPersonRefs=64 };
static const double PersonMemorySeconds=30.0;
typedef struct { UBFacePatch patch; int label, voice; double at; } UBPersonRef;
static UBPersonRef personRefs[MaxPersonRefs];
static int personRefCount, personRefNext;
static unsigned personRefEpoch;
static BOOL personRefReady;
static UBPersonRef *personRefBest(const UBFacePatch *patch,double now,double *similarity) {
    UBPersonRef *best=NULL;
    double bestScore=0, bestRank=0, bestAt=0;
    for (int i=0;i<personRefCount;i++) {
        UBPersonRef *r=&personRefs[i];
        if (now-r->at>PersonMemorySeconds || r->at>now+1.0) continue;
        double s=facePatchSimilarity(patch,&r->patch);
        double rank=s+(r->voice?.02:0.0);
        if (s>=.90 && (rank>bestRank || (rank==bestRank && r->at>bestAt))) {
            best=r; bestScore=s; bestRank=rank; bestAt=r->at;
        }
    }
    if (similarity) *similarity=bestScore;
    return best;
}
static void personRefRemember(const UBFacePatch *patch,int label,BOOL voice,double now) {
    UBPersonRef *same=NULL;
    double bestScore=0;
    for (int i=0;i<personRefCount;i++) {
        UBPersonRef *r=&personRefs[i];
        if (now-r->at>PersonMemorySeconds || r->at>now+1.0) continue;
        double s=facePatchSimilarity(patch,&r->patch);
        if (s>bestScore) { bestScore=s; same=r; }
    }
    if (same && bestScore>=.95) {
        if (same->label!=label && same->voice && !voice) return;
        BOOL sameLabel=same->label==label;
        same->voice=(voice || (sameLabel && same->voice))?1:0;
        same->label=label; same->at=now;
        return;
    }
    UBPersonRef *r=&personRefs[personRefNext++ % MaxPersonRefs];
    r->patch=*patch; r->label=label; r->voice=voice?1:0; r->at=now;
    if (personRefCount<MaxPersonRefs) personRefCount++;
}
// The 10–19 bin overlaps young adults. Keep the 0–9 evidence intact.
static inline BOOL ubvFairFemaleMatch(double female, double young, double roll, double width) {
    return female>=.95 && young<.20 && fabs(roll)<=.35 && width>=.08;
}
// A profile can fool the frontal classifier. Require agreement across
// two crops before overriding a contrary vote for a large face.
// A high teen score alone is not evidence for the small-child exclusion.
// Require independent agreement before discounting that age bin.
static BOOL shoulderFaceAgreement(double female, double young, double teen, double face) {
    return female>=.78 && young<.30 && teen>=.50 && face<.22;
}

// Keep the 0–9 evidence. A dominant 10–19 bin during a turn should not
// suppress a previously confirmed woman with a continuous face track.
static BOOL continuingFemale(UBTrack *old, CGRect face, double female, double young,
                             double teen, double now) {
    return old.vote.confirmed==-1 && !old.child && old.fairHasGender &&
        old.fairFemale>=.75 && old.childChecks && old.childPrev1<.50 &&
        now-old.childChecked<.65 && now>=old.childChecked &&
        face.size.width>=.12 && overlap(face,old.face)>.40 &&
        female>=.75 && young<.50 && teen>=.45;
}

static BOOL closeFemaleMatch(double female, double aligned, double age, double alignedAge) {
    if (!isfinite(female) || !isfinite(aligned) || !isfinite(age) || !isfinite(alignedAge)) return NO;
    return (female>=.72 && aligned>=.52 && MAX(female,aligned)>=.80 &&
            MIN(age,alignedAge)<.25 && alignedAge<.60) ||
           (female>=.95 && aligned>=.93 && alignedAge<.55);
}
static inline BOOL ubvStrongFemaleCrop(double original,double consensus,double roll,double width) {
    return original<=.07 && consensus<=.10 && fabs(roll)<=.35 && width>=.12;
}
static inline BOOL ubvFaceBodyBlocked(BOOL face,BOOL strongProfileBody,BOOL weakFace,
                                      double score,double original,int sign) {
    if (!face || strongProfileBody) return NO;
    double disagreement=(score-.5)*sign;
    double originalDisagreement=(original-.5)*sign;
    return (!weakFace && (disagreement<-.03 || originalDisagreement<-.20)) ||
           disagreement<-.20;
}
static inline BOOL ubvFairMaleVeto(int mode,BOOL face,BOOL hasGender,double fairFemale,
                                   BOOL child,BOOL childFirm,BOOL reliableFemale) {
    return mode==Women && face && !child && !childFirm && hasGender && fairFemale<.05 &&
           !reliableFemale;
}
// A close-up can fool both revisions of the same face detector. Check
// the wider crop before accepting a weak second opinion over a male face.
static BOOL wideMaleMatch(double width,double female,double wideFemale) {
    return width>=.35 && female<.50 && wideFemale<.50 && MIN(female,wideFemale)<.25;
}
// A tilted face with no independently measured torso needs stronger
// evidence when both the original and mirrored views disagree.
static BOOL disputedProfile(UBTrack *old,UBTrack *t,double original,double consensus) {
    return t.closeFemale && t.fairHasGender && t.fairFemale<.95 &&
        original>=.80 && consensus>=.80 && CGRectEqualToRect(t.face,t.box) &&
        old.vote.confirmed!=-1;
}
// A single speaker can be small in a wide frame even when the head
// occupies much of its height. Require agreement at two distinct scales.
static BOOL speakerMatch(double female,double second,double age,double secondAge) {
    return female>=.70 && second>=.70 && MAX(female,second)>=.90 &&
        age<.45 && secondAge<.45 && MIN(age,secondAge)<.20;
}
// Apply the same 0–9 / 10–19 distinction to both speaker crops as to
// the age vote. Only use it when the two estimates independently agree.
static BOOL speakerAgeAgreement(double female,double second,double age,double teen,
                                double age2,double teen2) {
    return female>=.90 && second>=.90 && MAX(female,second)>=.95 &&
        age-teen<.20 && age2-teen2<.20 && age<.75 && age2<.75;
}

// Do not start a mask from a weaker profile. Keep the existing, time-
// limited confirmation while both the face and the torso still match.
static BOOL sameSpeaker(UBTrack *old,UBTrack *t,double female,double age) {
    return old.vote.confirmed==-1 && !old.child && old.fairHasGender && old.fairFemale>=.55 &&
        female>=.55 && age<.45 && overlap(t.face,old.face)>.40 && overlap(t.box,old.box)>.55;
}

// A turned head can cross the width threshold between FairFace checks.
// Keep a recent agreement only on the same visible profile. Never refresh
// its timestamp from the carried vote.
static BOOL sameFemaleProfile(UBTrack *old, UBTrack *t, double now) {
    if (!old.closeFemale || old.vote.confirmed!=-1 || old.misses || t.misses ||
        old.child || t.child || t.childFirm || !old.fairHasGender || !t.fairHasGender ||
        !(old.fairFemale>=.95 && t.fairFemale>=.95) ||
        now<old.closeFemaleAt || now-old.closeFemaleAt>.85 ||
        now<old.seen || now-old.seen>.30 || now<t.childChecked || now-t.childChecked>.35)
        return NO;
    return MIN(old.face.size.height,t.face.size.height)>=.25 &&
        MIN(fabs(old.yaw),fabs(t.yaw))>=.65 && old.yaw*t.yaw>0 &&
        fabs(old.roll-t.roll)<.45 && overlap(old.face,t.face)>.30;
}

// A profile with a measured torso can be quite narrow in a vertical
// video. Require agreement from a second face crop and the body model
// before overriding the frontal classifier on such a view.
static BOOL profileWithTorso(UBTrack *t, CGSize size) {
    CGRect f=t.face, b=t.box;
    return f.size.width>=.065 && f.size.width<.18 && f.size.width*size.width>=24 &&
        fabs(t.yaw)>=.80 && fabs(t.yaw)<=1.5 && fabs(t.roll)<=.45 && fabs(t.pitch)<=.65 &&
        CGRectGetMinX(f)>.01 && CGRectGetMaxX(f)<.99 &&
        b.size.height>=MAX(.20,2*f.size.height) && b.size.width>=1.6*f.size.width &&
        b.size.width<.78 && CGRectGetMidY(f)>CGRectGetMidY(b) &&
        CGRectContainsPoint(b,CGPointMake(CGRectGetMidX(f),CGRectGetMidY(f)));
}

static BOOL profileAgreement(double female, double young, double other, double otherYoung,
                             double body) {
    return female>=.95 && other>=.90 && young<.15 && otherYoung<.15 && body<.15;
}

// A rapid turn can flip both classifiers for one measurement. Preserve
// the last supported vote only on the same overlapping face and body.
static BOOL turningProfile(UBTrack *old,UBTrack *t,double now) {
    if (old.vote.confirmed!=1 || !old.fairHasGender || old.fairFemale>=.20 ||
        now<old.supported || now-old.supported>=.25 ||
        t.vote.confirmed!=-1 || !t.fairHasGender || t.fairFemale<.75 ||
        t.face.size.width<.30) return NO;
    if (CGRectIsEmpty(old.face))
        return fabs(t.yaw)>.65 && !CGRectEqualToRect(t.face,t.box) && overlap(t.box,old.box)>.75;
    if (fabs(old.yaw)<=.65 || overlap(t.face,old.face)<=.35) return NO;
    if (CGRectEqualToRect(t.face,t.box))
        return CGRectEqualToRect(old.face,old.box) && fabs(t.yaw)>.65 && old.yaw*t.yaw>0;
    return overlap(t.box,old.box)>.70;
}
static inline BOOL ubvClippedSmallFace(CGRect face) {
    return !CGRectIsEmpty(face) && face.size.width<.16 &&
           (face.origin.x<=.01 || CGRectGetMaxX(face)>=.99 ||
            face.origin.y<=.01 || CGRectGetMaxY(face)>=.99);
}
// A crop at the very edge may include only part of the face. Recheck
// the first complete view even when that crop yielded a confident vote.
static BOOL completeAfterEdge(CGRect old,CGRect face) {
    CGRect unit=CGRectMake(0,0,1,1);
    if (CGRectIsEmpty(old) || CGRectIsEmpty(face)) return NO;
    return !CGRectContainsRect(unit,CGRectInset(old,-old.size.width*.10,-old.size.height*.10)) &&
            CGRectContainsRect(unit,CGRectInset(face,-face.size.width*.10,-face.size.height*.10));
}
static inline BOOL ubvVisualFemaleConflict(double fairFemale,BOOL hasGender,
                                           BOOL hasVoice,BOOL maleVoice,double score) {
    if (!hasGender) return NO;
    if (score>.5 && fairFemale<.30) return YES;
    return fairFemale<.20 && (maleVoice || !hasVoice);
}
static inline BOOL ubvProfileRescueRejected(BOOL visual,double score,double primary,
                                            BOOL maleVoice,double voiceFemale) {
    return visual && (score>.70 || primary>.70 || (maleVoice && voiceFemale<.25));
}
static inline BOOL ubvSideFemale(double clsVal,double bodyVal,BOOL raised,BOOL matched,
                                 BOOL upper,BOOL inset) {
    if (clsVal>=.32) return NO;
    return raised || matched || upper || inset || (clsVal<.26 && bodyVal<.35);
}
// The edge search is for an unobserved second person. It must not
// replace or remove either side of an already resolved pair.
static BOOL resolvedPair(NSArray<UBTrack *> *people,BOOL skipped) {
    if (people.count!=2) return NO;
    UBTrack *a=people.firstObject, *b=people.lastObject;
    if (a.vote.confirmed*b.vote.confirmed!=-1 || a.child || b.child ||
        (!skipped && (a.misses || b.misses)) || CGRectIsEmpty(a.face) ||
        CGRectIsEmpty(b.face) || CGRectIntersectsRect(a.face,b.face)) return NO;
    UBTrack *woman=a.vote.confirmed<0 ? a : b;
    return woman.fairHasGender && woman.fairFemale>=.75;
}
// A voice can be off-screen. Reinforce a visible face only in the same
// direction, never create a vote from a neutral crop or reverse its sign.
static double ubvFuseScore(double score,double female) {
    if (!isfinite(female) || (female>.25 && female<.75) || fabs(score-.5)<.08 ||
        (score-.5)*(.5-female)<=0) return score;
    return fmin(1,fmax(0,score+.45*(.5-female)));
}
static BOOL ubvMaleSupport(UBTrack *t) {
    return t.hasVoice && t.voiceFemale<=.25 && t.fairHasGender && t.fairFemale<.25;
}
// Visible video band in top-left normalized coordinates. White margins
// baked into a vertical canvas must not be blurred.
static CGRect videoContent = {{0,0},{1,1}};
// Several photo-like bands can coexist when an article panel sits below the
// clip. Pick the band that actually contains the tracked face.
static CGRect contentBands[8];
static int contentBandCount;
// Every track carries a vote for either filter, even when hidden.
static NSMutableArray *regions(NSArray *valid,Options o,double now) {
    CGRect unit=CGRectMake(0,0,1,1);
    NSMutableArray *selected = [NSMutableArray new];
    NSMutableArray<UBTrack *> *owners = [NSMutableArray new];
    for (UBTrack *t in valid) {
        if (o.mode==Women && t.child) continue;
        if (o.mode==Women && t.fairRescue && t.misses>0 &&
            t.face.size.width<.20 && regionSceneChange>8) continue;
        if (o.mode != Everyone) {
            int label = t.vote.confirmed;
            if (!label && now-t.checked>.44) continue;
            if (!label && t.vote.candidate && !o.uncertain && o.mode!=Unknown) continue;
            if (!label ? !(o.uncertain || o.mode==Unknown) : (o.mode==Unknown || (label>0)!=(o.mode==Men))) continue;
        }
        // A duplicate face detection of a confirmed person can inherit the
        // wrong class from an earlier position. Do not paint a small mask
        // that sits mostly on top of a larger confirmed face of the other
        // class; that is the neighbouring/foreground face.
        BOOL duplicateOpposite=NO;
        if (!o.faces && !CGRectIsEmpty(t.face) && (o.mode==Women || o.mode==Men)) {
            CGFloat ta=t.face.size.width*t.face.size.height;
            for (UBTrack *other in valid) {
                if (other==t || !other.vote.confirmed || other.vote.confirmed!=-t.vote.confirmed ||
                    CGRectIsEmpty(other.face)) continue;
                CGFloat oa=other.face.size.width*other.face.size.height;
                if (oa+1e-9<ta) continue;
                CGRect common=CGRectIntersection(other.face,t.face);
                if (common.size.width*common.size.height>=.25*ta) { duplicateOpposite=YES; break; }
            }
        }
        if (duplicateOpposite) continue;
        // A group box spanning both confirmed people would hide both.
        if (!o.faces && CGRectIsEmpty(t.face) && t.box.size.width>.85 &&
            (o.mode==Women || o.mode==Men)) {
            BOOL opposite=NO, same=NO;
            for (UBTrack *part in valid) {
                if (part==t || !part.vote.confirmed || part.box.size.width>.75 ||
                    !CGRectContainsPoint(t.box,CGPointMake(CGRectGetMidX(part.box),CGRectGetMidY(part.box)))) continue;
                if (part.vote.confirmed==t.vote.confirmed) same=YES;
                else opposite=YES;
            }
            if (opposite && (same || (o.mode==Women && t.box.size.width>.94))) continue;
        }
        // The body detector also returns partial boxes of the same person.
        // A small faceless box almost entirely inside a larger confirmed
        // box of the other class is a duplicate, not a second person.
        BOOL containedBody=NO;
        if (!o.faces && CGRectIsEmpty(t.face) && (o.mode==Women || o.mode==Men)) {
            CGFloat ta=t.box.size.width*t.box.size.height;
            for (UBTrack *other in valid) {
                if (other==t || !other.vote.confirmed || other.vote.confirmed!=-t.vote.confirmed) continue;
                CGFloat oa=other.box.size.width*other.box.size.height;
                if (oa+1e-9<ta*1.2) continue;
                CGRect common=CGRectIntersection(other.box,t.box);
                if (common.size.width*common.size.height>=.55*ta) { containedBody=YES; break; }
            }
        }
        if (containedBody) continue;
        // A missed face track can linger on a different person while the
        // camera pans. Do not keep it as a duplicate mask over the other class.
        BOOL staleOverlap=NO;
        if (!o.faces && (o.mode==Women || o.mode==Men) && t.misses>0) {
            CGFloat ta=t.box.size.width*t.box.size.height;
            for (UBTrack *other in valid) {
                if (other==t || other.misses || other.vote.confirmed!=-t.vote.confirmed) continue;
                CGRect common=CGRectIntersection(other.box,t.box);
                if (common.size.width*common.size.height>=.40*ta) { staleOverlap=YES; break; }
            }
        }
        if (staleOverlap) continue;
        CGFloat margin=CGRectEqualToRect(t.box,t.face) ? .21 : .10;
        CGRect r = CGRectInset(t.box,-margin*t.box.size.width,-margin*t.box.size.height);
        if (UBTooLarge(r.size.width,r.size.height)) r=t.box;
        if (!o.faces && !CGRectIsEmpty(t.face)) {
            if (t.face.size.width>=.42 && t.face.size.height>=.42) {
                // Bound the mask to the subject even when Vision reports
                // a face large enough to need two tiles.
                r=CGRectIntersection(unit,CGRectUnion(portraitRegion(t.face,valid),t.face));
            } else if (CGRectEqualToRect(t.box,t.face)) {
                r=portraitRegion(t.face,valid);
            } else {
                // Keep the measured body, including head and shoulder margins.
                CGRect head=CGRectInset(t.face,-.22*t.face.size.width,-.45*t.face.size.height);
                r=CGRectIntersection(CGRectUnion(r,head),unit);
                if (r.size.width>.91 || r.size.width*r.size.height>.89)
                    r=portraitRegion(t.face,valid);
            }
        }
        // Avoid extending a body mask over an adjacent confirmed face.
        if (!o.faces && !CGRectIsEmpty(t.face) && (o.mode==Women || o.mode==Men)) {
            for (UBTrack *other in valid) {
                if (other==t || !other.vote.confirmed || other.vote.confirmed!=-t.vote.confirmed ||
                    CGRectIsEmpty(other.face) || !CGRectIntersectsRect(r,other.face)) continue;
                CGFloat left=CGRectGetMinX(r), right=CGRectGetMaxX(r);
                if (CGRectGetMaxX(other.face)<CGRectGetMinX(t.face)) left=CGRectGetMaxX(other.face);
                if (CGRectGetMinX(other.face)>CGRectGetMaxX(t.face)) right=CGRectGetMinX(other.face);
                r=CGRectMake(left,r.origin.y,right-left,r.size.height);
            }
        }
        if (t.splitEdge>0) r=CGRectIntersection(r,CGRectMake(t.splitEdge,0,1-t.splitEdge,1));
        if (t.splitEdge<0) r=CGRectIntersection(r,CGRectMake(0,0,-t.splitEdge,1));
        if (CGRectIsEmpty(r)) continue;
        r.origin.y = 1-CGRectGetMaxY(r);
        CGRect limit=videoContent;
        CGRect source=CGRectIsEmpty(t.face) ? t.box : t.face;
        CGRect f=CGRectMake(source.origin.x,1-CGRectGetMaxY(source),source.size.width,source.size.height);
        CGFloat best=0;
        CGRect band=videoContent;
        for (int i=0;i<contentBandCount;i++) {
            CGRect common=CGRectIntersection(contentBands[i],f);
            CGFloat a=common.size.width*common.size.height;
            if (a>best) { best=a; band=contentBands[i]; }
        }
        if (best>0) limit=band;
        else if (!CGRectContainsPoint(limit,CGPointMake(CGRectGetMidX(f),CGRectGetMidY(f))))
            limit=unit;
        r = CGRectIntersection(r,limit);
        if (CGRectIsEmpty(r)) continue;
        if (!CGRectIsEmpty(t.face) && r.size.width>.91 && r.size.height>.80) {
            // Full-frame tiles are skipped by the overlay renderer. Split
            // extreme close-ups into two overlapping bands instead.
            CGRect top=CGRectMake(r.origin.x,r.origin.y,r.size.width,r.size.height*.53);
            CGRect bottom=CGRectMake(r.origin.x,r.origin.y+r.size.height*.47,
                                    r.size.width,r.size.height*.53);
            [selected addObject:[NSValue valueWithCGRect:CGRectIntersection(top,CGRectMake(0,0,1,1))]];
            [owners addObject:t];
            [selected addObject:[NSValue valueWithCGRect:CGRectIntersection(bottom,CGRectMake(0,0,1,1))]];
            [owners addObject:t];
            continue;
        }
        [selected addObject:[NSValue valueWithCGRect:CGRectIntersection(r,CGRectMake(0,0,1,1))]];
        [owners addObject:t];
    }
    // The detector can return several partial boxes for one person. One
    // confirmed mask already covers them; keep the largest box and drop
    // masks that are almost entirely inside another box of the same class.
    if (selected.count<2) return selected;
    NSMutableArray *result = [NSMutableArray new];
    NSMutableArray<UBTrack *> *resultOwners = [NSMutableArray new];
    for (NSUInteger i=0;i<selected.count;i++) {
        CGFloat area_i = 0, area_j = 0;
        CGRect a = CGRectZero, b = CGRectZero;
        [selected[i] getValue:&a size:sizeof(a)];
        area_i = a.size.width*a.size.height;
        int li = owners[i].vote.confirmed;
        BOOL contained = NO;
        if (li) for (NSUInteger j=0;j<selected.count && !contained;j++) {
            if (i==j || owners[j].vote.confirmed!=li) continue;
            [selected[j] getValue:&b size:sizeof(b)];
            area_j = b.size.width*b.size.height;
            if (area_j+1e-9<area_i) continue;
            if (fabs(area_j-area_i)<1e-9 && j>i) continue;
            CGRect common=CGRectIntersection(a,b);
            CGPoint ca=CGPointMake(CGRectGetMidX(a),CGRectGetMidY(a));
            BOOL centerInside=CGRectContainsPoint(b,ca);
            if (common.size.width*common.size.height >=
                (centerInside ? .45 : .80)*area_i) contained=YES;
        }
        if (!contained) {
            [result addObject:selected[i]];
            [resultOwners addObject:owners[i]];
        }
    }
    // Two partial boxes of the same person often meet or overlap without
    // containing one another. Merge them into one mask, but never merge two
    // tracks that carry different detected faces (two different people of
    // the same selected class).
    BOOL merged=YES;
    while (merged && result.count>1) {
        merged=NO;
        for (NSUInteger i=0;i<result.count && !merged;i++) {
            for (NSUInteger j=i+1;j<result.count;j++) {
                UBTrack *oi=resultOwners[i], *oj=resultOwners[j];
                int li=oi.vote.confirmed;
                if (!li || li!=oj.vote.confirmed) continue;
                BOOL distinctFaces=!CGRectIsEmpty(oi.face) && !CGRectIsEmpty(oj.face) &&
                    overlap(oi.face,oj.face)<.25;
                if (distinctFaces) continue;
                CGRect a,b;
                [result[i] getValue:&a size:sizeof(a)];
                [result[j] getValue:&b size:sizeof(b)];
                CGRect common=CGRectIntersection(a,b);
                CGFloat areaA=a.size.width*a.size.height, areaB=b.size.width*b.size.height;
                if (common.size.width*common.size.height < .15*MIN(areaA,areaB)) continue;
                result[i]=[NSValue valueWithCGRect:CGRectUnion(a,b)];
                if (CGRectIsEmpty(oi.face) && !CGRectIsEmpty(oj.face)) resultOwners[i]=oj;
                [result removeObjectAtIndex:j];
                [resultOwners removeObjectAtIndex:j];
                merged=YES;
                break;
            }
        }
    }
    return result;
}

// A box cut by an interior window edge describes only the visible fragment
// of a person, not a person. Full-frame passes still see the whole figure.
static BOOL clippedByWindow(CGRect crop, CGSize size, CGRect r, CGSize window) {
    CGFloat mx=.03*window.width, my=.03*window.height;
    if (crop.origin.x>.5 && r.origin.x<mx) return YES;
    if (crop.origin.x+crop.size.width<size.width-.5 && CGRectGetMaxX(r)>window.width-mx) return YES;
    if (crop.origin.y>.5 && r.origin.y<my) return YES;
    if (crop.origin.y+crop.size.height<size.height-.5 && CGRectGetMaxY(r)>window.height-my) return YES;
    return NO;
}

// A distant face can disappear when the entire portrait frame is
// reduced to 448 pixels. Search overlapping crops of the source frame.
static void addDistantFaces(CIImage *image, NSMutableArray<VNFaceObservation *> *found) {
    CGSize size=image.extent.size;
    BOOL vertical=size.height>size.width;
    CGFloat length=MAX(size.width,size.height);
    for (int i=0;i<3 && found.count<24;i++) {
        CGRect crop=image.extent;
        CGFloat span=ceil(length*.42), start=round((length-span)*i/2);
        if (vertical) { crop.origin.y=start; crop.size.height=span; }
        else { crop.origin.x=start; crop.size.width=span; }
        CGFloat scale=MIN(1.,640/MAX(crop.size.width,crop.size.height));
        CIImage *part=[[image imageByCroppingToRect:crop] imageByApplyingTransform:
            CGAffineTransformMake(scale,0,0,scale,-crop.origin.x*scale,-crop.origin.y*scale)];
        VNDetectFaceRectanglesRequest *request=[VNDetectFaceRectanglesRequest new];
        VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCIImage:part options:@{}];
        if (![handler performRequests:@[request] error:nil]) continue;
        for (VNFaceObservation *f in request.results) {
            CGRect r=VNImageRectForNormalizedRect(f.boundingBox,crop.size.width,crop.size.height);
            if (MIN(r.size.width,r.size.height)<14 || MAX(r.size.width,r.size.height)>length*.15) continue;
            r=CGRectMake((crop.origin.x+r.origin.x)/size.width,(crop.origin.y+r.origin.y)/size.height,
                         r.size.width/size.width,r.size.height/size.height);
            BOOL duplicate=NO;
            for (VNFaceObservation *prior in found)
                if (overlap(r,prior.boundingBox)>.25 || CGRectContainsPoint(prior.boundingBox,
                    CGPointMake(CGRectGetMidX(r),CGRectGetMidY(r)))) { duplicate=YES; break; }
            if (!duplicate) [found addObject:[VNFaceObservation faceObservationWithRequestRevision:request.revision
                boundingBox:r roll:f.roll yaw:f.yaw pitch:f.pitch]];
            if (found.count>=24) break;
        }
    }
}

// Two overlapping windows along the horizon for distant full figures.
// Ignore partial torsos and avoid duplicating a full-frame detection.
static void addDistantBodies(CIImage *image, NSMutableArray<UBTrack *> *tracks) {
    CGSize size=image.extent.size;
    CGFloat side=round(MIN(size.height,.54*size.width));
    CGFloat scale=448/side;
    for (int i=0;i<2;i++) {
        CGRect crop=CGRectMake(i*(size.width-side),round((size.height-side)*.60),side,side);
        CIImage *part=[[image imageByCroppingToRect:crop] imageByApplyingTransform:
            CGAffineTransformMake(scale,0,0,scale,-crop.origin.x*scale,-crop.origin.y*scale)];
        VNDetectHumanRectanglesRequest *request=[VNDetectHumanRectanglesRequest new];
        request.upperBodyOnly=NO;
        VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCIImage:part options:@{}];
        if (![handler performRequests:@[request] error:nil]) continue;
        for (VNHumanObservation *h in request.results) {
            CGRect r=VNImageRectForNormalizedRect(h.boundingBox,side,side);
            if (r.size.width<12 || r.size.height>size.height*.30 || h.confidence<.55) continue;
            if (clippedByWindow(crop,size,r,CGSizeMake(side,side))) continue;
            r=CGRectMake((crop.origin.x+r.origin.x)/size.width,(crop.origin.y+r.origin.y)/size.height,
                         r.size.width/size.width,r.size.height/size.height);
            BOOL duplicate=NO;
            for (UBTrack *other in tracks)
                if (overlap(r,other.box)>.28) { duplicate=YES; break; }
            if (!duplicate) {
                UBTrack *t=[UBTrack new]; t.box=r; [tracks addObject:t];
            }
            if (tracks.count>=16) return;
        }
    }
}

static BOOL separateEdge(CGRect b, CGRect face) {
    BOOL right=CGRectGetMidX(face)<.5;
    return b.size.width>=.10 && b.size.width<=.72 && b.size.height>=.21 && b.size.height<=.92 &&
        (right ? CGRectGetMaxX(b)>=.91 : b.origin.x<=.09) &&
        !CGRectIntersectsRect(b,face) && CGRectGetMaxY(b)>=CGRectGetMaxY(face)+.04;
}

// Look beyond the neighbouring face. A full-frame silhouette can join two
// people when their hands touch, while the outer crop isolates the entrant.
static CGRect outerFigure(CIImage *small, CGRect face) {
    BOOL right=CGRectGetMidX(face)<.5;
    CGFloat gap=MIN(.12,.5*face.size.width);
    CGFloat split=right ? CGRectGetMaxX(face)+gap : face.origin.x-gap;
    CGFloat start=right ? split : 0, width=right ? 1-split : split;
    if (width<.26) return CGRectZero;
    CGRect crop=VNImageRectForNormalizedRect(CGRectMake(start,0,width,1),small.extent.size.width,small.extent.size.height);
    CIImage *part=[[small imageByCroppingToRect:crop] imageByApplyingTransform:CGAffineTransformMakeTranslation(-crop.origin.x,0)];
    CGRect best=CGRectZero;
    for (NSValue *value in figureRegions(part)) {
        CGRect b;
        [value getValue:&b size:sizeof(b)];
        b.origin.x=start+width*b.origin.x;
        b.size.width*=width;
        if (!separateEdge(b,face)) continue;
        if (b.size.height>best.size.height) best=b;
    }
    return best;
}

// A full frame can merge several distant people into one component.
// Sample one smaller window per pass. Alternate thirds and overlapping
// halves so a person at a window boundary can be recovered on the next pass.
static void scanCrowdWindow(CIImage *image, unsigned pass, NSMutableArray<UBTrack *> *tracks,
                            NSMutableArray<VNFaceObservation *> *faces) {
    CGSize size=image.extent.size;
    static const int columns[]={3,2,2,3,3}, indices[]={1,0,1,0,2};
    int pos=pass%5;
    CGFloat side=round(MIN(size.height,size.width/columns[pos]));
    CGFloat x=round((size.width-side)*indices[pos]/(columns[pos]-1.));
    CGFloat y=round((size.height-side)*((pass/5)%2 ? .35 : .60));
    CGFloat scale=448/side;
    CGRect crop=CGRectMake(x,y,side,side);
    CIImage *part=[[image imageByCroppingToRect:crop] imageByApplyingTransform:
        CGAffineTransformMake(scale,0,0,scale,-x*scale,-y*scale)];
    for (NSValue *value in figureRegions(part)) {
        CGRect local;
        [value getValue:&local size:sizeof(local)];
        CGRect localPixels=CGRectMake(local.origin.x*side,local.origin.y*side,local.size.width*side,local.size.height*side);
        if (clippedByWindow(crop,size,localPixels,CGSizeMake(side,side))) continue;
        CGRect r=CGRectMake((x+local.origin.x*side)/size.width,(y+local.origin.y*side)/size.height,
                            local.size.width*side/size.width,local.size.height*side/size.height);
        if (r.size.height>.30 || local.size.width*side<12 ||
            local.size.width>=local.size.height) continue;
        BOOL duplicate=NO;
        for (UBTrack *other in tracks)
            if (overlap(r,other.box)>.4) { duplicate=YES; break; }
        if (!duplicate && tracks.count<24) {
            UBTrack *t=[UBTrack new]; t.box=r; [tracks addObject:t];
        }
    }
    // A small head can be below Vision's minimum size on a full strip.
    VNDetectFaceRectanglesRequest *request=[VNDetectFaceRectanglesRequest new];
    VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCIImage:part options:@{}];
    if (![handler performRequests:@[request] error:nil]) return;
    for (VNFaceObservation *f in request.results) {
        CGRect local=f.boundingBox;
        if (local.size.width*side<12 || local.size.height>.38 || faces.count>=32) continue;
        if (clippedByWindow(crop,size,CGRectMake(local.origin.x*side,local.origin.y*side,local.size.width*side,local.size.height*side),CGSizeMake(side,side))) continue;
        CGRect r=CGRectMake((x+local.origin.x*side)/size.width,(y+local.origin.y*side)/size.height,
                            local.size.width*side/size.width,local.size.height*side/size.height);
        BOOL duplicate=NO;
        for (VNFaceObservation *old in faces)
            if (overlap(r,old.boundingBox)>.25 || CGRectContainsPoint(old.boundingBox,
                CGPointMake(CGRectGetMidX(r),CGRectGetMidY(r)))) { duplicate=YES; break; }
        if (!duplicate) [faces addObject:[VNFaceObservation faceObservationWithRequestRevision:request.revision
            boundingBox:r roll:f.roll yaw:f.yaw pitch:f.pitch]];
    }
}

// Bright thin strokes repeated across a horizontal band can be titles
// rather than facial features. Look for strokes both on and outside the face.
static BOOL titleAcrossFace(CIImage *image, CGRect face) {
    unsigned char rgba[96][192][4];
    CIImage *small=[image imageByApplyingTransform:CGAffineTransformMakeScale(
        192/image.extent.size.width,96/image.extent.size.height)];
    [ci render:small toBitmap:rgba rowBytes:192*4 bounds:CGRectMake(0,0,192,96)
        format:kCIFormatRGBA8 colorSpace:nil];
    int left=MAX(0,floor(face.origin.x*192)),right=MIN(192,ceil(CGRectGetMaxX(face)*192));
    int first=MAX(0,floor((1-CGRectGetMaxY(face))*96)),last=MIN(96,ceil((1-face.origin.y)*96));
    int lines=0;
    for (int y=first;y<last;y++) {
        int inside=0,outside=0,runs=0;
        BOOL prev=NO;
        for (int x=3;x<189;x++) {
            int v=rgba[y][x][1];
            BOOL bright=v>185 && v-MAX(rgba[y][x-3][1],rgba[y][x+3][1])>32;
            if (bright) {
                if (x>=left && x<right) inside++; else outside++;
                if (!prev) runs++;
            }
            prev=bright;
        }
        if (runs>=6 && outside>=8 && inside>=2 && ++lines>=2) return YES;
    }
    return NO;
}

// Compare two bands of the torso in person-relative coordinates. This
// tolerates motion and scale changes without reusing an old screen box.
static BOOL torsoMatches(const UBGrid *a, CGRect old, const UBGrid *b, CGRect box) {
    if (MIN(old.size.width,box.size.width)<.13 || MIN(old.size.height,box.size.height)<.34)
        return NO;
    int hits=0, chromatic=0;
    for (int j=0;j<4;j++) for (int i=0;i<5;i++) {
        double u=.24+.13*i, v=.46+.08*j;
        int x=floor(24*(old.origin.x+u*old.size.width));
        int y=floor(24*(1-old.origin.y-v*old.size.height));
        int xx=floor(24*(box.origin.x+u*box.size.width));
        int yy=floor(24*(1-box.origin.y-v*box.size.height));
        if ((unsigned)x>=24 || (unsigned)y>=24 || (unsigned)xx>=24 || (unsigned)yy>=24) continue;
        const unsigned char *p=a->pixel[y][x], *q=b->pixel[yy][xx];
        int delta=abs(p[0]-q[0])+abs(p[1]-q[1])+abs(p[2]-q[2]);
        if (delta<75) {
            hits++;
            chromatic+=MAX(p[0],MAX(p[1],p[2]))-MIN(p[0],MIN(p[1],p[2]))>38;
        }
    }
    return hits>=12 && chromatic>=9;
}

// A face-only detection still gives a scale and position for the
// shoulders. Use this estimate for matching only, never as a new vote.
static CGRect trackingBody(UBTrack *t) {
    return CGRectEqualToRect(t.face,t.box) ? portraitRegion(t.face,nil) : t.box;
}

static BOOL walkingMatch(UBTrack *old, UBTrack *current, const UBGrid *a,const UBGrid *b) {
    CGRect from=trackingBody(old),to=trackingBody(current);
    if (CGRectIsEmpty(from) || CGRectIsEmpty(to) ||
        fabs(CGRectGetMidX(from)-CGRectGetMidX(to))>.85*MAX(from.size.width,to.size.width) ||
        fabs(CGRectGetMaxY(from)-CGRectGetMaxY(to))>.20 ||
        !torsoMatches(a,from,b,to)) return NO;
    CGPoint expected=CGPointMake(CGRectGetMidX(to)-CGRectGetMidX(from),
        CGRectGetMidY(to)-CGRectGetMidY(from));
    CGRect patch=CGRectInset(from,.22*from.size.width,.30*from.size.height);
    double cost;
    CGPoint d=motionNear(a,b,patch,expected,&cost);
    return cost<22 && overlap(CGRectOffset(from,d.x,d.y),to)>.43;
}

// A small gallery of recent clothing colours, independent of rectangle
// tracking. Keep only distributions, not frames or person identifiers.
typedef struct {
    float bins[64];
    double time;
    int label;
} UBPalette;

static UBPalette wardrobe[24];
static unsigned wardrobeIndex;

static UBPalette palette(const UBGrid *grid, CGRect chest, BOOL requireColour) {
    UBPalette p={0};
    int count=0,colour=0;
    for (int y=0;y<24;y++) for (int x=0;x<24;x++) {
        if (!CGRectContainsPoint(chest,CGPointMake((x+.5)/24,1-(y+.5)/24))) continue;
        const unsigned char *v=grid->pixel[y][x];
        int high=MAX(v[0],MAX(v[1],v[2])),low=MIN(v[0],MIN(v[1],v[2]));
        colour+=high-low>42;
        p.bins[(v[0]>>6)*16+(v[1]>>6)*4+(v[2]>>6)]++;
        count++;
    }
    if (count<12 || (requireColour && colour<count*.55)) return (UBPalette){0};
    for (int i=0;i<64;i++) p.bins[i]/=count;
    p.time=1;
    return p;
}

static UBPalette clothing(const UBGrid *grid, CGRect body) {
    CGRect chest=CGRectMake(body.origin.x+.16*body.size.width,body.origin.y+.28*body.size.height,
                            .68*body.size.width,.39*body.size.height);
    return palette(grid,chest,YES);
}

static double similarity(const UBPalette *a,const UBPalette *b) {
    double sum=0;
    for (int i=0;i<64;i++) sum+=MIN(a->bins[i],b->bins[i]);
    return sum;
}

// On a turn the face and the full-frame silhouette can vanish together.
// Only search around a recently measured, isolated torso. This measurement
// can move the box but cannot extend the lifetime of the original vote.
static BOOL isolatedTurn(CGRect box, NSArray<UBTrack *> *others) {
    for (UBTrack *t in others) {
        CGRect common=CGRectIntersection(box,t.box);
        if (CGRectIsEmpty(common)) continue;
        if (common.size.width*common.size.height>.15*MIN(box.size.width*box.size.height,
                t.box.size.width*t.box.size.height)) return NO;
    }
    return YES;
}

static BOOL canRemeasureTurn(UBTrack *old, double now) {
    CGRect b=old.box;
    return old.vote.confirmed==-1 && old.vote.candidate!=1 && !old.child && !old.childFirm &&
        !old.recovered && (old.fromFace || !CGRectIsEmpty(old.face)) &&
        !CGRectEqualToRect(b,old.face) && old.fairHasGender && old.fairFemale>=.75 &&
        b.size.width>=.26 && b.size.height>=.19 && b.size.width*b.size.height<.52 &&
        now>=old.seen && now-old.seen<.46 && now>=old.supported && now-old.supported<1.6;
}

static CGRect localTurnRegion(CIImage *small, CGRect b, const UBGrid *prior, const UBGrid *grid) {
    CGRect window=CGRectIntersection(CGRectMake(0,0,1,1),
        CGRectInset(b,-.60*b.size.width,-.28*b.size.height));
    if (CGRectIsEmpty(window)) return CGRectZero;
    CGRect crop=VNImageRectForNormalizedRect(window,small.extent.size.width,small.extent.size.height);
    CIImage *part=[[small imageByCroppingToRect:crop] imageByApplyingTransform:
        CGAffineTransformMakeTranslation(-crop.origin.x,-crop.origin.y)];
    CGRect result=CGRectZero;
    for (NSValue *value in figureRegions(part)) {
        CGRect r;
        [value getValue:&r size:sizeof(r)];
        r=CGRectMake(window.origin.x+r.origin.x*window.size.width,window.origin.y+r.origin.y*window.size.height,
                     r.size.width*window.size.width,r.size.height*window.size.height);
        if (overlap(r,b)<.39 || r.size.height<.7*b.size.height || r.size.height>1.4*b.size.height ||
            r.size.width>1.85*b.size.width || r.size.width*r.size.height>.55) continue;
        if (!CGRectIsEmpty(result)) return CGRectZero;
        result=r;
    }
    if (CGRectIsEmpty(result)) return CGRectZero;
    CGRect core=CGRectInset(b,.20*b.size.width,.20*b.size.height);
    CGPoint expected=CGPointMake(CGRectGetMidX(result)-CGRectGetMidX(b),CGRectGetMidY(result)-CGRectGetMidY(b));
    double cost;
    CGPoint delta=motionNear(prior,grid,core,expected,&cost);
    if (cost>23 || overlap(CGRectOffset(b,delta.x,delta.y),result)<.43) return CGRectZero;
    return result;
}

static void recoverAppearance(NSArray<UBTrack *> *people,const UBGrid *grid,double now) {
    UBPalette samples[24]={0};
    NSUInteger n=MIN(people.count,24);
    for (NSUInteger i=0;i<n;i++) {
        UBTrack *t=people[i];
        CGRect r=trackingBody(t);
        if (r.size.height>=.30 && r.size.width>=.13 && r.size.width<.85)
            samples[i]=clothing(grid,r);
    }
    for (NSUInteger i=0;i<n;i++) {
        UBTrack *t=people[i];
        UBPalette *p=&samples[i];
        if (!p->time || t.vote.confirmed) continue;
        double pos=0,neg=0;
        for (int k=0;k<24;k++) {
            UBPalette *old=&wardrobe[k];
            if (!old->label || now-old->time>5 || now<old->time) continue;
            double s=similarity(p,old);
            if (old->label>0) pos=MAX(pos,s); else neg=MAX(neg,s);
        }
        int label=pos>neg ? 1 : -1;
        if (MAX(pos,neg)<.76 || fabs(pos-neg)<.22 || t.vote.candidate==-label) continue;
        BOOL unique=YES;
        for (NSUInteger j=0;j<n;j++)
            if (i!=j && similarity(p,&samples[j])>.65) unique=NO;
        if (!unique) continue;
        // A recovered vote is never evidence for a new gallery entry.
        t.vote=(UBVote){.confirmed=label};
        t.recovered=YES;
        t.supported=0;
    }
    for (NSUInteger i=0;i<n;i++) {
        UBTrack *t=people[i];
        UBPalette p=samples[i];
        if (!p.time || CGRectIsEmpty(t.face) || !t.vote.confirmed ||
            t.vote.candidate!=t.vote.confirmed || t.supported!=now || t.fromFace) continue;
        p.label=t.vote.confirmed;
        p.time=now;
        BOOL repeated=NO;
        for (int k=0;k<24;k++)
            if (wardrobe[k].label==p.label && now-wardrobe[k].time<.45 &&
                similarity(&p,&wardrobe[k])>.75) repeated=YES;
        if (!repeated) wardrobe[wardrobeIndex++%24]=p;
    }
}

// Independent two-frame Vision match. Track only the torso or head,
// avoiding legs, subtitles and overlapping shoulders. No label is inferred
// from motion alone and a prediction never extends the original timeout.
static BOOL trackPatch(CIImage *priorImage, CIImage *current, UBTrack *old, CGPoint *delta) {
    if (!priorImage || !CGRectEqualToRect(priorImage.extent,CGRectIntegral(current.extent))) return NO;
    CGRect patch=old.box;
    if (!CGRectEqualToRect(old.face,old.box)) {
        patch=CGRectInset(patch,.21*patch.size.width,.29*patch.size.height);
        patch.origin.y+=.10*old.box.size.height;
    }
    patch=CGRectIntersection(patch,CGRectMake(0,0,1,1));
    if (patch.size.width*current.extent.size.width<22 ||
        patch.size.height*current.extent.size.height<22 || CGRectIsEmpty(patch)) return NO;
    VNSequenceRequestHandler *sequence=[VNSequenceRequestHandler new];
    VNDetectedObjectObservation *seed=[VNDetectedObjectObservation observationWithBoundingBox:patch];
    VNTrackObjectRequest *request=[[VNTrackObjectRequest alloc] initWithDetectedObjectObservation:seed];
    request.trackingLevel=VNRequestTrackingLevelAccurate;
    if (![sequence performRequests:@[request] onCIImage:priorImage error:nil]) return NO;
    VNDetectedObjectObservation *first=request.results.firstObject;
    if (!first) return NO;
    request.inputObservation=first;
    if (![sequence performRequests:@[request] onCIImage:current error:nil]) return NO;
    VNDetectedObjectObservation *next=request.results.firstObject;
    if (!next || next.confidence<.60) return NO;
    CGRect r=next.boundingBox;
    CGPoint d=CGPointMake(CGRectGetMidX(r)-CGRectGetMidX(patch),CGRectGetMidY(r)-CGRectGetMidY(patch));
    if (hypot(d.x,d.y)>.24 || overlap(CGRectOffset(patch,d.x,d.y),r)<.70) return NO;
    *delta=d;
    return YES;
}

static NSArray *videoTracks; // analysis queue only
static double lastCutTime;
// Older face detector returns a wider face box; used only as a second
// opinion for large frontal faces where the main detector can be confident
// but wrong on appearance.
static NSArray<VNFaceObservation *> *revision2Faces(CIImage *image) {
    VNDetectFaceRectanglesRequest *request=[VNDetectFaceRectanglesRequest new];
    request.revision=2;
    VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCIImage:image options:@{}];
    if (![handler performRequests:@[request] error:nil]) return nil;
    return request.results;
}
static NSArray<VNFaceObservation *> *mirroredFaces(CIImage *image) {
    CGFloat W=image.extent.size.width;
    CIImage *mirror=[[image imageByApplyingTransform:CGAffineTransformMakeScale(-1,1)]
        imageByApplyingTransform:CGAffineTransformMakeTranslation(2*image.extent.origin.x+W,0)];
    VNDetectFaceRectanglesRequest *request=[VNDetectFaceRectanglesRequest new];
    VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCIImage:mirror options:@{}];
    if (![handler performRequests:@[request] error:nil]) return @[];
    NSMutableArray *out=[NSMutableArray new];
    for (VNFaceObservation *f in request.results) {
        CGRect r=f.boundingBox;
        r.origin.x=1-r.origin.x-r.size.width;
        [out addObject:[VNFaceObservation faceObservationWithRequestRevision:request.revision
            boundingBox:r roll:@(-f.roll.doubleValue) yaw:@(-f.yaw.doubleValue) pitch:f.pitch]];
    }
    return out;
}
// A face cropped at the image edges can exceed Vision's detection scale.
// Give the detector space around the image, then classify only real pixels.
static VNFaceObservation *largeCroppedFace(CIImage *image) {
    CGRect src=image.extent;
    if (MIN(src.size.width,src.size.height)<96) return nil;
    CGFloat pad=ceil(.30*MIN(src.size.width,src.size.height));
    CGRect outer=CGRectInset(src,-pad,-pad);
    CIImage *border=[[CIImage imageWithColor:CIColor.grayColor] imageByCroppingToRect:outer];
    CIImage *padded=[image imageByCompositingOverImage:border];
    VNDetectFaceRectanglesRequest *request=[VNDetectFaceRectanglesRequest new];
    if (![[[VNImageRequestHandler alloc] initWithCIImage:padded options:@{}] performRequests:@[request] error:nil]) return nil;
    for (VNFaceObservation *f in request.results) {
        CGAffineTransform unpad=CGAffineTransformMake(outer.size.width/src.size.width,0,
            0,outer.size.height/src.size.height,-pad/src.size.width,-pad/src.size.height);
        CGRect box=CGRectIntersection(CGRectMake(0,0,1,1),CGRectApplyAffineTransform(f.boundingBox,unpad));
        if (CGRectIsEmpty(box)) continue;
        if (MAX(box.size.width,box.size.height)<.60 || MIN(box.size.width,box.size.height)<.20) continue;
        return [VNFaceObservation faceObservationWithRequestRevision:request.revision
            boundingBox:box roll:f.roll yaw:f.yaw pitch:f.pitch];
    }
    return nil;
}
static BOOL holdMask;
static CGRect lastMask;
// A large tilted face may be invisible to the upright detector, especially
// after seeking directly into a shot. Undo the rotation for the box centre
// only: Vision boxes are already sized in the upright face coordinate system.
static void findTiltedFace(CIImage *image, NSMutableArray<VNFaceObservation *> *found, double tilt) {
    CGSize s=image.extent.size;
    CGAffineTransform tr=CGAffineTransformMakeTranslation(s.width/2,s.height/2);
    tr=CGAffineTransformTranslate(CGAffineTransformRotate(tr,-tilt),-s.width/2,-s.height/2);
    CIImage *level=[[[image imageByClampingToExtent] imageByApplyingTransform:tr]
        imageByCroppingToRect:image.extent];
    VNDetectFaceRectanglesRequest *request=[VNDetectFaceRectanglesRequest new];
    [[[VNImageRequestHandler alloc] initWithCIImage:level options:@{}] performRequests:@[request] error:nil];
    for (VNFaceObservation *f in request.results) {
        CGRect r=f.boundingBox;
        if (r.size.width<.18 || r.size.width>.55 || fabs(f.roll.doubleValue)>.58) continue;
        CGPoint c=CGPointMake(CGRectGetMidX(r)*s.width,CGRectGetMidY(r)*s.height);
        c=CGPointApplyAffineTransform(c,CGAffineTransformInvert(tr));
        r.origin=CGPointMake(c.x/s.width-r.size.width/2,c.y/s.height-r.size.height/2);
        if (!CGRectContainsRect(CGRectMake(0,0,1,1),r)) continue;
        BOOL duplicate=NO;
        for (VNFaceObservation *other in found)
            if (overlap(r,other.boundingBox)>.18) { duplicate=YES; break; }
        if (!duplicate) [found addObject:[VNFaceObservation faceObservationWithRequestRevision:request.revision
            boundingBox:r roll:@(f.roll.doubleValue+tilt) yaw:f.yaw pitch:f.pitch]];
    }
}

typedef struct { UBGrid *grid; double voiceFemale; BOOL cut; } UBFrameInfo;

static NSArray *analyzeWithGrid(CIImage *image, Options o, unsigned epoch, BOOL hot, BOOL still, BOOL browser,
                                UBFrameInfo frame) {
    if (!still) needsConfirmation=NO;
    clearAnalysisCaches();
    NSArray *previous=videoTracks;
    static double nextDetail, nextCrowd, nextFallback, nextFaceOnly, lastFaceOnly;
    static unsigned detailEpoch, crowdEpoch, windowIndex, fallbackEpoch, faceOnlyEpoch;
    static double quietStart, motionAt;
    static unsigned calmEpoch;
    static BOOL calmState, wasCalm;
    static unsigned framesEpoch;
    static int framesThisEpoch;
    static UBGrid lastVisionGrid;
    static BOOL lastVisionValid;
    static unsigned emptyEpoch;
    static double emptySince;
    static unsigned oldEpoch;
    static double last;
    double now = CACurrentMediaTime();
#if TARGET_OS_OSX
    if (testTime) now=testTime;
#endif
    NSMutableArray *pool = (!still && epoch == oldEpoch && now-last < .75) ? previous.mutableCopy : [NSMutableArray new];
    if (!still && (browser || epoch!=oldEpoch || now-last>=.75 || now<last))
        memset(wardrobe,0,sizeof(wardrobe));
    if (!still && !browser) {
        if (!faceRefReady || epoch!=faceRefEpoch) {
            faceRefReady=YES; faceRefEpoch=epoch; faceRefCount=0; faceRefNext=0;
        }
        if (!personRefReady || epoch!=personRefEpoch) {
            personRefReady=YES; personRefEpoch=epoch; personRefCount=0; personRefNext=0;
        }
    }
    static CIImage *priorImage;
    static CIImage *lastFrameImage;
    static CGFloat lastFrameScale;
    static UBGrid prior;
    static double priorSceneChange;
#if TARGET_OS_OSX
    BOOL memoryAllowed=!isfinite(testScore);
#else
    BOOL memoryAllowed=YES;
#endif
    UBGrid grid = {0};
    CIImage *tiny = [image imageByApplyingTransform:CGAffineTransformMakeScale(24/image.extent.size.width,24/image.extent.size.height)];
    [ci render:tiny toBitmap:&grid rowBytes:96 bounds:CGRectMake(0,0,24,24) format:kCIFormatRGBA8 colorSpace:nil];
    if (frame.grid) *frame.grid=grid;
    // Dark fraction outside solid letterbox/pillarbox bars. Bars hide most
    // of a vertical-frame grid and would otherwise mask dark background.
    int darkCells=0, contentCells=0;
    for (int y=0;y<24;y++) {
        int rowDark=0, rowCells=0;
        for (int x=0;x<24;x++) {
            const unsigned char *p=grid.pixel[y][x];
            rowDark += p[0]+p[1]+p[2] < 75;
            rowCells++;
        }
        if (rowDark==rowCells) continue;
        darkCells+=rowDark; contentCells+=rowCells;
    }
    double darkFraction=contentCells ? darkCells/(double)contentCells : 1.;
    videoContent = CGRectMake(0,0,1,1);
    contentBandCount=0;
    if (!still && !browser) {
        // Track photo-like runs of rows (white margins have only a few
        // icons or captions). Keep all bands for per-face selection.
        int bestStart=-1,bestLen=0,curStart=-1,curLen=0;
        for (int y=0;y<=24;y++) {
            int colored=0;
            if (y<24) for (int x=0;x<24;x++) {
                const unsigned char *p=grid.pixel[y][x];
                int lo=MIN(p[0],MIN(p[1],p[2])), hi=MAX(p[0],MAX(p[1],p[2]));
                if (lo<228 || hi-lo>26) colored++;
            }
            if (y<24 && colored>15) {
                if (curStart<0) { curStart=y; curLen=0; }
                curLen++;
            } else {
                if (curLen>=4 && curLen<=20) {
                    if (curLen>bestLen) { bestLen=curLen; bestStart=curStart; }
                    if (contentBandCount<8)
                        contentBands[contentBandCount++]=CGRectMake(0,curStart/24.,1,curLen/24.);
                }
                curStart=-1; curLen=0;
            }
        }
        if (bestStart>=2 && 24-(bestStart+bestLen)>=2 && bestLen>=4 && bestLen<=20)
            videoContent = CGRectMake(0,bestStart/24.,1,bestLen/24.);
    }
    CGRect unit = CGRectMake(0,0,1,1);
    static NSArray *recent;
    static double recentTime;
    double sceneChange=difference(&prior,&grid,unit);
    int low[3]={255,255,255},high[3]={0};
    for (int y=0;y<24;y++) for (int x=0;x<24;x++) {
        for (int c=0;c<3;c++) {
            int value=grid.pixel[y][x][c];
            low[c]=MIN(low[c],value); high[c]=MAX(high[c],value);
        }
    }
    if (high[0]-low[0]<5 && high[1]-low[1]<5 && high[2]-low[2]<5) {
        if (!still) { memset(wardrobe,0,sizeof(wardrobe)); videoTracks=nil; priorImage=nil; recent=nil; prior=grid; last=now; }
        return @[];
    }
    // A similar patch in the centre of a different shot can look
    // like a pan. Check how widely the change extends across the frame.
    double rawSceneChange=sceneChange;
    if (rawSceneChange>8) {
        recent=nil;
        for (UBTrack *old in pool)
            if (old.fairRescue) { old.fairRescue=NO; old.fairRun=0; old.vote=(UBVote){0}; }
    }
    BOOL motionChange=priorSceneChange>14 && sceneChange<priorSceneChange*1.9;
    BOOL cut=NO;
    double contentChangedFraction=0, contentSceneChange=0;
    {
        int changed=0, cells=0, sum=0;
        for (int y=0;y<24;y++) {
            int rowDark=0;
            for (int x=0;x<24;x++) {
                const unsigned char *a=prior.pixel[y][x], *b=grid.pixel[y][x];
                if (a[0]+a[1]+a[2]<75 && b[0]+b[1]+b[2]<75) rowDark++;
            }
            if (rowDark==24) continue;
            for (int x=0;x<24;x++) {
                int delta=0;
                for (int k=0;k<3;k++) delta+=abs(grid.pixel[y][x][k]-prior.pixel[y][x][k]);
                changed+=delta>3*24;
                sum+=delta;
                cells++;
            }
        }
        if (cells>0) {
            contentChangedFraction=changed/(double)cells;
            contentSceneChange=sum/(3.*cells);
        }
        if (!still && !browser && pool.count && (sceneChange>18 || contentSceneChange>18) && !motionChange)
            cut=cells>0 && changed>cells*.30;
    }
    // Estimate a common pan away from the screen edges. Accept only
    // shifts that substantially improve the fit across the central image.
    CGPoint pan=CGPointZero;
    if (pool.count && sceneChange>9) {
        CGRect core=CGRectInset(unit,.17,.17);
        double cost;
        CGPoint d=motion(&prior,&grid,core,&cost);
        if (cost<21 && cost<.72*difference(&prior,&grid,core) && (d.x || d.y)) {
            double globalCost;
            motionNear(&prior,&grid,CGRectInset(unit,.15,.15),d,&globalCost);
            // Black bars lower the global pan cost. Do not let them cancel
            // a real cut in a letterboxed clip.
            if (!cut || (globalCost<14 && contentChangedFraction<.55)) {
                pan=d;
                cut=NO;
                sceneChange=MIN(sceneChange,cost);
            }
        }
    }
    // Two consecutive edits can resemble a fast camera move on the
    // analysis grid. A measured boundary between decoded frames wins.
    if (frame.cut) { cut=YES; pan=CGPointZero; sceneChange=rawSceneChange; }
    BOOL moving=pan.x || pan.y;
    static int recentMode;
    if (!still && recentMode!=o.mode) { recent=nil; recentMode=o.mode; }
    if (cut) { lastCutTime=now; holdMask=NO; lastMask=CGRectZero; previous=nil; }
    if (cut || !pool.count) [pool removeAllObjects];
    double frameDt=now-last;
    if (!still) {
        if (cut || epoch!=oldEpoch || now-last>=.75) recent=nil;
        oldEpoch = epoch;
        last = now;
        if (framesEpoch!=epoch) { framesEpoch=epoch; framesThisEpoch=0; }
        framesThisEpoch++;
    }
    // Long, nearly static stretches do not need the rescue scans or a full
    // detector pass on every frame. Motion, cuts and unconfirmed tracks
    // return to the original schedule immediately.
    if (!still) {
        if (cut || calmEpoch!=epoch) {
            calmEpoch=epoch; quietStart=now; motionAt=now; calmState=NO;
        }
        if (rawSceneChange>8 || sceneChange>8) motionAt=now;
        BOOL calmNow=now-quietStart>1.2 && now-motionAt>.6 &&
            rawSceneChange<10 && sceneChange<10;
        if (!calmState && calmNow) calmState=YES;
        else if (calmState && (rawSceneChange>15 || sceneChange>15)) calmState=NO;
    }
    BOOL slowRescue=!still && calmState && !hot;
    if (wasCalm && !slowRescue) {
        nextDetail=0; nextCrowd=0; nextFallback=0; nextFaceOnly=0;
    }
    wasCalm=slowRescue;
    BOOL stableTracks=YES;
    for (UBTrack *old in pool) {
        if (!old.vote.confirmed) {
            if (!old.since || now-old.since<1.1) { stableTracks=NO; break; }
            continue;
        }
        if (old.misses) { stableTracks=NO; break; }
    }
    static double lastDetectTime;
    static int skippedDetection;
    BOOL activeMask=NO;
    if (o.mode==Women || o.mode==Men) {
        for (UBTrack *old in pool) {
            if (o.uncertain && !old.vote.confirmed) { activeMask=YES; break; }
        }
    } else if (o.mode!=Off) activeMask=YES;
    BOOL skipDetect=NO;
    if (!still && !browser && !cut && !activeMask && stableTracks && pool.count && frameDt>.03 && frameDt<.35 &&
        sceneChange<24 && rawSceneChange<24) {
        BOOL mature=YES;
        for (UBTrack *old in pool) if (!old.since || now-old.since<1.1) { mature=NO; break; }
        double detectInterval;
        if (mature)
            detectInterval=(sceneChange<5 && rawSceneChange<5) ? .45 :
                (sceneChange<12 && rawSceneChange<12) ? .35 : .25;
        else
            detectInterval=(sceneChange<5 && rawSceneChange<5) ? .25 :
                (sceneChange<12 && rawSceneChange<12) ? .22 : .18;
        if (now-lastDetectTime < detectInterval) {
            skipDetect=YES;
            for (UBTrack *old in pool) {
                // Do not skip the only measurement that can distinguish a
                // departing subject from a cropped torso during a turn.
                if (old.fromFace && CGRectIsEmpty(old.face) && nearFrameEdge(old.box) &&
                    now-old.seen>.10 && !croppedTorsoPresent(old,&grid,now)) {
                    skipDetect=NO;
                    break;
                }
                CGRect r=CGRectIsEmpty(old.face)?old.box:old.face;
                double cost;
                motionNear(&prior,&grid,r,pan,&cost);
                if (cost>22 || difference(&prior,&grid,r)>15) { skipDetect=NO; break; }
            }
        }
    }
    if (!skipDetect && !still && !browser && !cut && !activeMask && !pool.count && framesThisEpoch>=10 &&
        lastVisionValid && !skippedDetection && rawSceneChange<.5 && sceneChange<.5 &&
        difference(&lastVisionGrid,&grid,unit)<.5 && now-lastDetectTime<.50) skipDetect=YES;
    if (!skipDetect) {
        lastDetectTime=now;
        if (!still) { lastVisionGrid=grid; lastVisionValid=YES; }
    }
    skippedDetection=skipDetect;
    CGFloat scale = MIN(1., (hot ? 448. : 640.)/MAX(image.extent.size.width,image.extent.size.height));
    CIImage *small = [image imageByApplyingTransform:CGAffineTransformMakeScale(scale,scale)];
    NSMutableArray<UBTrack *> *tracks = [NSMutableArray new];
    NSMutableArray<VNFaceObservation *> *found = [NSMutableArray new];
    if (!skipDetect) {
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCIImage:small options:@{}];
        VNDetectHumanRectanglesRequest *humans = [VNDetectHumanRectanglesRequest new];
        humans.upperBodyOnly = NO;
        VNDetectFaceRectanglesRequest *faces = [VNDetectFaceRectanglesRequest new];
#if TARGET_OS_OSX
        if (!simulateMiss)
#endif
        [handler performRequests:o.faces ? @[faces] : @[humans,faces] error:nil];
        for (VNHumanObservation *h in humans.results) {
            UBTrack *t = [UBTrack new]; t.box = h.boundingBox; [tracks addObject:t];
        }
        found=faces.results.mutableCopy ?: [NSMutableArray new];
        // Backlit profiles can disappear while a brighter neighbour remains.
        // Keep the original boxes and add only distinct, large faces.
        if (!still && !browser && !hot && darkFraction>.50 && found.count<2 &&
            (o.mode==Women || o.mode==Men) && memoryAllowed) {
            CIImage *lifted=[small imageByApplyingFilter:@"CIGammaAdjust"
                withInputParameters:@{@"inputPower":@.55}];
            VNDetectFaceRectanglesRequest *extra=[VNDetectFaceRectanglesRequest new];
            [[[VNImageRequestHandler alloc] initWithCIImage:lifted options:@{}]
                performRequests:@[extra] error:nil];
            for (VNFaceObservation *f in extra.results) {
                if (f.boundingBox.size.width<.16) continue;
                BOOL duplicate=NO;
                for (VNFaceObservation *old in found)
                    if (overlap(old.boundingBox,f.boundingBox)>.18) { duplicate=YES; break; }
                if (!duplicate) [found addObject:f];
            }
        }
        static double nextTilt;
        static unsigned tiltPass;
        if (!still && !browser && !hot && memoryAllowed && darkFraction>.52 &&
            (o.mode==Women || o.mode==Men) && found.count<2 &&
            (!found.count || CGRectGetMidX(found.firstObject.boundingBox)<.23 ||
             CGRectGetMidX(found.firstObject.boundingBox)>.77) && (cut || now>=nextTilt)) {
            nextTilt=now+(slowRescue ? .40 : .16);
            findTiltedFace(small,found,(tiltPass++ % 2) ? -.78 : .78);
        }
        if (!found.count && o.mode==Women && !still && !browser && !hot) {
            BOOL closeup=NO;
            for (UBTrack *t in tracks)
                if (t.box.size.width>.72 && t.box.size.height>.72) { closeup=YES; break; }
            if (closeup) [found addObjectsFromArray:mirroredFaces(small)];
        }
    }
    BOOL wide=found.count!=1 || tracks.count>1 || pool.count>1 ||
        found.firstObject.boundingBox.size.height<.16;
#if TARGET_OS_OSX
    if (simulateMiss || !CGRectIsEmpty(testBody)) wide=NO;
#endif
    double rescueScale=1.0;
    if (!still && !browser) {
        if (emptyEpoch!=epoch || found.count || tracks.count || pool.count) {
            emptyEpoch=epoch; emptySince=now;
        }
        double age=now-emptySince;
        if (age>1.0 && !found.count && !tracks.count && !pool.count)
            rescueScale=MIN(4.0,1.0+(age-1.0)*1.5);
    }
    // Retry an empty frame immediately on entry or a cut. Back off on
    // empty scenes, but keep measuring an already tracked close-up.
    static unsigned portraitEpoch;
    static double nextPortrait;
    BOOL retryPortrait=!skipDetect && !found.count && !hot && (o.mode==Women || o.mode==Men) &&
        (still || cut || portraitEpoch!=epoch || now>=nextPortrait);
#if TARGET_OS_OSX
    if (simulateMiss || !CGRectIsEmpty(testBody)) retryPortrait=NO;
#endif
    if (retryPortrait) {
        VNFaceObservation *extra=largeCroppedFace(small);
        if (extra) [found addObject:extra];
        if (!still) {
            portraitEpoch=epoch;
            nextPortrait=extra ? now : now+.35*rescueScale;
        }
    }
    // Publish the first result for a new shot before the tiled search.
    // Always run the extra search if the main detector found nobody.
    BOOL deferTiles=cut && found.count && tracks.count<=found.count;
    if (deferTiles) { nextDetail=0; needsConfirmation=YES; }
    BOOL detailPass=NO;
    if (!skipDetect && !deferTiles && !still && wide && !hot && image.extent.size.width>=400 && (detailEpoch!=epoch || now>=nextDetail)) {
        detailPass=YES;
        detailEpoch=epoch;
        nextDetail=now+(sceneChange>12 ? .35*rescueScale : slowRescue ? 1.0 : .55*rescueScale);
        addDistantFaces(image,found);
        if (!o.faces && tracks.count<12) addDistantBodies(image,tracks);
    }
    // Stagger the extra pass independently of the main detector.
    if (!skipDetect && (!detailPass || !found.count) && !deferTiles && wide && !still && !hot && !o.faces && image.extent.size.width>=400 &&
        (crowdEpoch!=epoch || now>=nextCrowd)) {
        int windows=crowdEpoch!=epoch ? 2 : 1;
        if (crowdEpoch!=epoch) { crowdEpoch=epoch; windowIndex=0; }
        for (int w=0;w<windows;w++)
            scanCrowdWindow(image,windowIndex++,tracks,found);
        nextCrowd=now+(hot ? .45 : sceneChange>=12 ? .16*rescueScale :
            slowRescue ? 1.0 : ((!tracks.count && !found.count) ? .30 : .28)*rescueScale);
    }
    BOOL fallback=!skipDetect && !o.faces && (still || (!browser && !hot && tracks.count<3) || (!tracks.count && !found.count) ||
        (pool.count>tracks.count && pool.count>found.count));
    // On a cut the main face result is enough to start a mask; the extra
    // segmentation pass can wait for the next frame instead of adding delay.
    if (cut && found.count && tracks.count<=found.count) fallback=NO;
    NSArray *figures=nil;
    BOOL figuresDone=NO;
#if TARGET_OS_OSX
    if (simulateMiss) fallback=NO;
    if (!CGRectIsEmpty(testBody)) {
        [tracks removeAllObjects]; [found removeAllObjects]; fallback=NO;
        UBTrack *t=[UBTrack new]; t.box=testBody; t.face=testFace; [tracks addObject:t];
    }
#endif
    if (fallback && (still || epoch!=fallbackEpoch || now>=nextFallback)) {
        if (!still) {
            fallbackEpoch=epoch;
            nextFallback=now+(hot ? .45 : (sceneChange>12 ? .35*rescueScale : slowRescue ? 1.0 : .42*rescueScale));
        }
        figures=figureRegions(small); figuresDone=YES;
        for (NSValue *value in figures) {
            UBTrack *t=[UBTrack new];
#if TARGET_OS_OSX
            t.box=value.rectValue;
#else
            t.box=value.CGRectValue;
#endif
            BOOL duplicate=NO;
            for (UBTrack *existing in tracks) {
                CGRect intersection=CGRectIntersection(existing.box,t.box);
                CGFloat overlapArea=intersection.size.width*intersection.size.height;
                CGFloat existingArea=existing.box.size.width*existing.box.size.height;
                CGFloat newArea=t.box.size.width*t.box.size.height;
                if (overlapArea>.45*MIN(existingArea,newArea) &&
                    !(newArea>1.4*existingArea && overlapArea>.6*existingArea)) {
                    duplicate=YES; break;
                }
            }
            if (!duplicate && (still || browser || !tracks.count || t.box.size.height>.25)) [tracks addObject:t];
        }
    }
    BOOL paired=!hot && !still && !o.faces && !o.uncertain && found.count==1 && tracks.count>=2 &&
        (o.mode==Women || o.mode==Men) && separateLeaningPair(image,tracks,found.firstObject);
    if (!paired) for (VNFaceObservation *f in found) {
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
        match.yaw=f.yaw.doubleValue; match.pitch=f.pitch.doubleValue;
    }
    // A face without a body box used to get a large guessed torso that could
    // cover a letterboxed background or a neighbour. Use the actual visible
    // person from segmentation when it isolates exactly this face. It also
    // gives the body classifier a real crop for corroborating the face.
    if (!skipDetect && !o.faces && !still && !browser) {
        BOOL hasFaceOnly=NO;
        for (UBTrack *t in tracks)
            if (!CGRectIsEmpty(t.face) && CGRectEqualToRect(t.box,t.face)) { hasFaceOnly=YES; break; }
        if (hasFaceOnly) {
            BOOL refresh=faceOnlyEpoch!=epoch || now>=nextFaceOnly;
            if (!refresh) {
                for (UBTrack *t in tracks) {
                    if (CGRectIsEmpty(t.face) || !CGRectEqualToRect(t.box,t.face)) continue;
                    BOOL matched=NO;
                    for (UBTrack *old in previous) {
                        if (CGRectIsEmpty(old.face) || CGRectEqualToRect(old.box,old.face) ||
                            overlap(old.face,t.face)<.45) continue;
                        CGPoint shift=CGPointMake(CGRectGetMidX(t.face)-CGRectGetMidX(old.face),
                                                  CGRectGetMidY(t.face)-CGRectGetMidY(old.face));
                        CGRect body=CGRectOffset(old.box,shift.x,shift.y);
                        if (!CGRectIsEmpty(body)) { t.box=CGRectUnion(t.face,body); matched=YES; break; }
                    }
                    if (!matched && now-lastFaceOnly>=.30) { refresh=YES; break; }
                }
            }
            if (refresh) {
                faceOnlyEpoch=epoch;
                lastFaceOnly=now;
                nextFaceOnly=now+(hot ? .60 : slowRescue ? 1.0 : .35);
                if (!figuresDone) { figures=figureRegions(small); figuresDone=YES; }
                for (NSValue *value in figures) {
#if TARGET_OS_OSX
                    CGRect region=value.rectValue;
#else
                    CGRect region=value.CGRectValue;
#endif
                    if (region.size.width*region.size.height>.78) continue;
                    int facesInside=0;
                    for (VNFaceObservation *f in found) {
                        CGRect r=f.boundingBox;
                        if (CGRectContainsPoint(region,CGPointMake(CGRectGetMidX(r),CGRectGetMidY(r))) ||
                            overlap(region,r)>.45) facesInside++;
                    }
                    if (facesInside!=1) continue;
                    UBTrack *best=nil;
                    CGFloat bestArea=0;
                    for (UBTrack *t in tracks) {
                        if (CGRectIsEmpty(t.face)) continue;
                        if (!CGRectContainsPoint(region,CGPointMake(CGRectGetMidX(t.face),CGRectGetMidY(t.face))) &&
                            overlap(region,t.face)<.45) continue;
                        CGFloat area=t.face.size.width*t.face.size.height;
                        if (area>bestArea) { bestArea=area; best=t; }
                    }
                    if (!best) continue;
                    CGFloat boxArea=best.box.size.width*best.box.size.height;
                    CGFloat regionArea=region.size.width*region.size.height;
                    if (CGRectEqualToRect(best.box,best.face) || boxArea<.70*regionArea)
                        best.box=CGRectUnion(best.box,region);
                }
            }
        }
    }
    UBTrack *turn=nil, *turnSource=nil;
    if (!skipDetect && !hot && !still && !browser && !o.faces && !cut && sceneChange<20 &&
        (o.mode==Women || o.mode==Men)) {
        for (UBTrack *old in pool) {
            if (!canRemeasureTurn(old,now) || !isolatedTurn(old.box,tracks)) continue;
            CGRect body=localTurnRegion(small,old.box,&prior,&grid);
            if (!CGRectIsEmpty(body) && isolatedTurn(body,tracks)) {
                turnSource=old;
                turn=[UBTrack new]; turn.box=body;
                [tracks insertObject:turn atIndex:0];
            }
            break; // At most one extra segmentation per pass.
        }
    }
    NSArray<VNFaceObservation *> *altFaces=nil;
    BOOL altAttempted=NO;
    NSMutableArray *valid = [NSMutableArray new];
    // Remember established people before matching consumes the pool.
    // Detectors often split one walking person into several partial boxes;
    // all of those boxes should keep the same identity. If the pool holds
    // confirmed people of different classes, skip this shortcut entirely.
    NSMutableArray<UBTrack *> *sceneEstablished=[NSMutableArray new];
    int sceneLabel=0;
    BOOL sceneMixed=NO;
    for (UBTrack *old in pool) {
        if (!old.vote.confirmed) continue;
        if (!sceneLabel) sceneLabel=old.vote.confirmed;
        else if (sceneLabel!=old.vote.confirmed) sceneMixed=YES;
        [sceneEstablished addObject:old];
    }
    UBTrack *voiceOwner=nil;
    CGFloat voiceArea=0, secondFaceArea=0;
    for (UBTrack *tt in tracks) {
        if (CGRectIsEmpty(tt.face)) continue;
        CGFloat area=tt.face.size.width*tt.face.size.height;
        if (area>voiceArea) {
            secondFaceArea=voiceArea; voiceArea=area; voiceOwner=tt;
        } else if (area>secondFaceArea) secondFaceArea=area;
    }
    BOOL voiceOwnerDominant=voiceOwner && (secondFaceArea==0 || voiceArea>=secondFaceArea*2.0);
    for (UBTrack *t in tracks) {
        BOOL face = !CGRectIsEmpty(t.face);
        if (!CGRectEqualToRect(t.box,t.face)) {
            int inside = 0;
            for (VNFaceObservation *f in found) {
                CGRect r=f.boundingBox;
                CGPoint mid=CGPointMake(CGRectGetMidX(r),CGRectGetMidY(r));
                if (face && (overlap(t.face,r)>.25 || CGRectContainsPoint(t.face,mid))) continue;
                CGRect common=CGRectIntersection(t.box,r);
                inside += CGRectContainsPoint(t.box,mid) ||
                    (face && common.size.width*common.size.height>.35*r.size.width*r.size.height);
            }
            if ((face && inside>0) || inside>1 || (face && UBTooLarge(t.box.size.width,t.box.size.height))) {
                if (!face) continue;
                t.box = t.face;
            }
        }
        if (!face) {
            t.box=CGRectIntersection(unit,t.box);
            if (CGRectIsEmpty(t.box) || t.box.size.width*t.box.size.height>.70 ||
                (t.box.size.width>.78 && t.box.size.height>.78)) continue;
        }
        CGRect anchor = face ? t.face : t.box;
        BOOL profileFace = face && (fabs(t.yaw)>.8 || fabs(t.pitch)>.7);
        BOOL weakFace = profileFace || (face && MAX(anchor.size.width,anchor.size.height)<.12);
        BOOL clippedSmall = face && !browser && ubvClippedSmallFace(anchor);
        BOOL altLow=NO;
        if (face && !still && !browser && anchor.size.width>=.18 && anchor.size.height>=.10) {
            UBFacePatch curPatch;
            if (facePatch(image,anchor,&curPatch)) { t.patch=curPatch; t.hasPatch=YES; }
        }
        BOOL knownFemale=NO;
        if (face) for (UBTrack *old in pool) {
            if (old.vote.confirmed!=-1 || old.child || CGRectIsEmpty(old.face) ||
                now-old.seen>.35 || overlap(old.face,anchor)<.45) continue;
            knownFemale=YES; break;
        }
        if (!knownFemale && face && !still && !browser && (o.mode==Women || o.mode==Men) &&
            darkFraction<.70 && fabs(t.yaw)<=1.35 && fabs(t.pitch)<=.70 &&
            anchor.size.width>=.18 && anchor.size.height>=.10 &&
            (!t.since || now-t.since<=1.1 || now-t.altChecked>=.30)) {
            t.altChecked=now;
            if (anchor.origin.y>=.02) {
                if (!altAttempted) { altFaces=revision2Faces(small); altAttempted=YES; }
                VNFaceObservation *alt=nil; CGFloat altOverlap=0;
                for (VNFaceObservation *f in altFaces) {
                    CGFloat v=overlap(anchor,f.boundingBox);
                    if (v>altOverlap) { altOverlap=v; alt=f; }
                }
                if (alt && altOverlap>=.3) {
                    CGRect r=alt.boundingBox;
                    double a=faceScore(image,r,alt.roll.doubleValue);
                    double b=a> .75 ? faceScoreMirror(image,r,alt.roll.doubleValue) : a;
                    if (MIN(a,b)<=.75) {
                        // Large frontal faces keep the original second-opinion
                        // rule that worked reliably on device; smaller/profile
                        // faces also require the main model to agree.
                        BOOL legacy=darkFraction<.55 && anchor.size.width>=.35 &&
                            anchor.size.height>=.20 && anchor.origin.y>=.02 &&
                            anchor.origin.y<.55 && fabs(t.yaw)<=.80 && fabs(t.pitch)<=.70;
                        if (legacy) altLow=YES;
                        else {
                            double m1=faceScore(image,anchor,t.roll);
                            double limit=fabs(t.yaw)<=.80 ? .60 : .75;
                            double m2=m1>limit ? faceScoreMirror(image,anchor,t.roll) : m1;
                            altLow=MIN(m1,m2)<=limit;
                        }
                    }
                }
            }
            if (!altLow && faceRefCount && t.hasPatch) {
                UBFacePatch cur=t.patch;
                for (int k=0;k<faceRefCount;k++)
                    if (facePatchSimilarity(&cur,&faceRefs[k])>=.90) { altLow=YES; break; }
            }
        }
#if TARGET_OS_OSX
        if (isfinite(testScore)) altLow=NO;
#endif
        UBTrack *best = nil;
        CGFloat threshold = face ? .12 : .45;
        for (UBTrack *old in pool) {
            if (face != !CGRectIsEmpty(old.face)) continue;
            CGRect r=face ? old.face : old.box;
            CGFloat v=overlap(CGRectOffset(r,pan.x,pan.y),anchor);
            if (moving) v=MAX(v,overlap(r,anchor));
            // A fast turn can move or resize the face box. If the body still
            // overlaps strongly and the face keeps its position relative to
            // the torso, treat it as the same tracked person.
            if (face && !CGRectIsEmpty(old.face)) {
                CGFloat body=overlap(CGRectOffset(old.box,pan.x,pan.y),t.box);
                if (body>.27) {
                    CGPoint oldFaceMid=CGPointMake(CGRectGetMidX(old.face)+pan.x,CGRectGetMidY(old.face)+pan.y);
                    CGPoint newFaceMid=CGPointMake(CGRectGetMidX(anchor),CGRectGetMidY(anchor));
                    CGPoint oldBodyMid=CGPointMake(CGRectGetMidX(old.box)+pan.x,CGRectGetMidY(old.box)+pan.y);
                    CGPoint newBodyMid=CGPointMake(CGRectGetMidX(t.box),CGRectGetMidY(t.box));
                    CGFloat dx=fabs((oldFaceMid.x-oldBodyMid.x)-(newFaceMid.x-newBodyMid.x));
                    CGFloat dy=fabs((oldFaceMid.y-oldBodyMid.y)-(newFaceMid.y-newBodyMid.y));
                    CGFloat ww=MAX(.08,MAX(old.box.size.width,t.box.size.width));
                    CGFloat hh=MAX(.08,MAX(old.box.size.height,t.box.size.height));
                    if (dx<.65*ww && dy<.35*hh) v=MAX(v,body);
                }
            }
            if (v > threshold) { threshold = v; best = old; }
        }
        // In a group a weak torso track can coexist with a briefly
        // visible profile. Prefer the confirmed match on the next turn.
        if (!face && !still && sceneChange<18 && best && !best.vote.confirmed) {
            for (UBTrack *old in pool) {
                if (!CGRectIsEmpty(old.face) && old.vote.confirmed && now-old.seen<.46 &&
                    overlap(old.box,anchor)>.53 && difference(&grid,&prior,anchor)<20) {
                    best=nil;
                    break;
                }
            }
        }
        BOOL followEdge=NO;
        if (browser && !still && !o.faces && tracks.count==1 && previous.count==1 && pool.count==1) {
            UBTrack *old=pool.firstObject;
            if (sameEdgeBody(old,t,&prior,&grid,now,sceneChange)) {
                best=old;
                followEdge=YES;
            }
        }
        // Reconnect a returning profile to a confirmed torso only
        // when there is a unique matching person in this scene.
        if (!best && face && !still && sceneChange<15 && !CGRectEqualToRect(t.box,t.face)) {
            for (UBTrack *old in pool) {
                if (!CGRectIsEmpty(old.face) || !old.vote.confirmed || now-old.seen>.48 ||
                    overlap(old.box,t.box)<.56 || difference(&grid,&prior,t.box)>19) continue;
                if (best) { best=nil; break; }
                best=old;
            }
        }
        // Bridge a turn using the measured body, even when the head
        // changes completely. Reject ambiguous matches and scene cuts.
        if (!best && !face && sceneChange<18 && !still) {
            for (UBTrack *old in pool) {
                if (CGRectIsEmpty(old.face) || !old.vote.confirmed || old.misses>2) continue;
                CGRect priorBox=CGRectEqualToRect(old.box,old.face) ? portraitRegion(old.face,previous) : old.box;
                if (overlap(priorBox,anchor)<.42 ||
                    !CGRectContainsPoint(anchor,CGPointMake(CGRectGetMidX(old.face),CGRectGetMidY(old.face))) ||
                    difference(&grid,&prior,anchor)>32) continue;
                if (best) { best=nil; break; }
                best=old;
            }
        }
        // A walking profile can alternate between face and torso boxes.
        // Match the chest independently of head location and leg motion.
        BOOL followTorso=NO;
        if (!browser && !still && !o.faces && sceneChange<22 &&
            !CGRectEqualToRect(t.box,t.face) && t.box.size.height>.30 &&
            t.box.size.width*image.extent.size.width<.56*t.box.size.height*image.extent.size.height) {
            UBTrack *match=nil;
            for (UBTrack *old in pool) {
                if (!old.vote.confirmed || now-old.seen>.40 || now-old.supported>1.3 ||
                    CGRectEqualToRect(old.box,old.face) || overlap(old.box,t.box)<.34) continue;
                CGPoint d=CGPointMake(CGRectGetMidX(t.box)-CGRectGetMidX(old.box),
                    CGRectGetMaxY(t.box)-CGRectGetMaxY(old.box));
                CGRect chest=CGRectInset(old.box,.24*old.box.size.width,.35*old.box.size.height);
                chest.origin.y+=.10*old.box.size.height;
                double error;
                CGPoint shift=motionNear(&prior,&grid,chest,d,&error);
                if (error>17 || overlap(CGRectOffset(old.box,shift.x,shift.y),t.box)<.58) continue;
                if (match) { match=nil; break; }
                match=old;
            }
            if (match && (!best || match==best || !best.vote.confirmed)) {
                best=match;
                followTorso=YES;
            }
        }
        // A fast turn can change the head and the silhouette at once.
        // Require a unique match in both directions in crowded shots.
        if (!browser && !still && !o.faces && !followTorso && !cut &&
            sceneChange<28 && (!face || !CGRectEqualToRect(t.face,t.box) || !best)) {
            UBTrack *match=nil;
            for (UBTrack *old in pool) {
                if (!old.vote.confirmed || now-old.supported>2.5 || now-old.seen>.48 ||
                    !walkingMatch(old,t,&prior,&grid)) continue;
                if (match) { match=nil; break; }
                match=old;
            }
            if (match && (!best || best==match || !best.vote.confirmed)) {
                for (UBTrack *other in tracks)
                    if (other!=t && walkingMatch(match,other,&prior,&grid)) { match=nil; break; }
                if (match) { best=match; followTorso=YES; }
            }
        }
        // In a group a profile can reappear with little overlap after a
        // brief miss. Recover it from a unique local motion match.
        if (!best && face && !browser && !still && !cut && sceneChange<18 && previous.count>1) {
            for (UBTrack *old in pool) {
                if (!old.vote.confirmed || CGRectIsEmpty(old.face) || now-old.seen>.38) continue;
                double cost;
                CGPoint step=motionNear(&prior,&grid,old.face,pan,&cost);
                if (cost>14 || overlap(CGRectOffset(old.face,step.x,step.y),anchor)<.48) continue;
                if (best) { best=nil; break; }
                best=old;
            }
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
        // The human rectangle detector often alternates between a full
        // figure and several partial boxes on the same walking person.
        // Give every nearby box the established label instead of starting
        // a fresh, noisy classification. Only a scene with one class of
        // established people is eligible, so two differently classified
        // people in the same shot are never merged.
        BOOL followContinuity=NO;
        if (!best && !still && !cut && sceneChange<32 &&
            sceneEstablished.count && !sceneMixed) {
            CGRect newBody=face ? (!CGRectEqualToRect(t.box,t.face) ? trackingBody(t) : t.face)
                                : trackingBody(t);
            UBTrack *nearest=nil;
            CGFloat nearestDistance=CGFLOAT_MAX;
            if (!CGRectIsEmpty(newBody)) {
                CGFloat newArea=newBody.size.width*newBody.size.height;
                CGPoint b=CGPointMake(CGRectGetMidX(newBody),CGRectGetMidY(newBody));
                for (UBTrack *old in sceneEstablished) {
                    CGRect oldBody=old.box;
                    if (CGRectIsEmpty(oldBody)) continue;
                    // Tiny background fragments are not this person.
                    if (CGRectIsEmpty(t.face) &&
                        newArea<.05*oldBody.size.width*oldBody.size.height) continue;
                    // The same established person must bring the same face.
                    // A neighbouring face or body with a different location
                    // is a different person and must not inherit the label.
                    if (!CGRectIsEmpty(old.face)) {
                        if (!CGRectIsEmpty(t.face)) {
                            CGFloat fx=fabs(CGRectGetMidX(old.face)-CGRectGetMidX(t.face));
                            CGFloat fy=fabs(CGRectGetMidY(old.face)-CGRectGetMidY(t.face));
                            CGFloat fw=MIN(old.face.size.width,t.face.size.width);
                            CGFloat fh=MIN(old.face.size.height,t.face.size.height);
                            if (overlap(old.face,t.face)<.05 &&
                                (fx>1.2*fw || fy>1.2*fh)) continue;
                        } else if (!CGRectContainsPoint(newBody,CGPointMake(CGRectGetMidX(old.face),
                                CGRectGetMidY(old.face))) &&
                            overlap(old.face,newBody)<.20) continue;
                    } else if (!CGRectIsEmpty(t.face)) {
                        // A faceless old torso must not label a new face
                        // that appears outside it.
                        if (!CGRectContainsPoint(CGRectInset(oldBody,-.05*oldBody.size.width,
                                -.05*oldBody.size.height),
                            CGPointMake(CGRectGetMidX(t.face),CGRectGetMidY(t.face))) &&
                            overlap(oldBody,t.face)<.25) continue;
                    }
                    CGPoint a=CGPointMake(CGRectGetMidX(oldBody),CGRectGetMidY(oldBody));
                    CGFloat dx=fabs(a.x-b.x)/MAX(.08,oldBody.size.width);
                    CGFloat dy=fabs(a.y-b.y)/MAX(.08,oldBody.size.height);
                    BOOL close=overlap(oldBody,newBody)>.10 ||
                        (dx<1.0 && dy<1.4) ||
                        CGRectContainsPoint(CGRectInset(oldBody,-.12*oldBody.size.width,
                            -.15*oldBody.size.height),b);
                    if (close && dx+dy<nearestDistance) {
                        nearestDistance=dx+dy;
                        nearest=old;
                    }
                }
                if (nearest) { best=nearest; followContinuity=YES; }
            }
        }
        if (t==turn) { best=turnSource; followTorso=YES; }
        // A partial detection (face, torso or one segment of the same person)
        // must not snap an established mask down to a small piece. Keep the
        // confirmed coverage for this frame; the next full pass refines it.
        if (best && best.vote.confirmed && !still && !cut && sceneChange<18 && !CGRectIsEmpty(best.box)) {
            CGFloat oldArea=best.box.size.width*best.box.size.height;
            CGFloat newArea=t.box.size.width*t.box.size.height;
            BOOL sameFace=!face || CGRectIsEmpty(best.face) || overlap(best.face,t.face)>.20;
            CGRect common=CGRectIntersection(best.box,t.box);
            CGFloat commonArea=common.size.width*common.size.height;
            BOOL inside=CGRectContainsPoint(CGRectInset(best.box,-.04*best.box.size.width,
                -.04*best.box.size.height),CGPointMake(CGRectGetMidX(t.box),CGRectGetMidY(t.box))) ||
                commonArea>.55*MIN(oldArea,newArea);
            if (sameFace && inside && newArea<.55*oldArea) t.box=best.box;
        }
        double change=0;
        if (best) {
            [pool removeObject:best];
            change=difference(&grid,&prior,CGRectInset(anchor,-.04,-.04));
            if (moving && !followEdge && (!face || !CGRectIsEmpty(best.face))) {
                double cost;
                CGRect r=face ? best.face : best.box;
                CGPoint shift=motionNear(&prior,&grid,r,pan,&cost);
                if (overlap(CGRectOffset(r,shift.x,shift.y),anchor)>.38)
                    change=MIN(change,cost);
            }
            if (change>48 && !face && !followEdge && !followTorso && !followContinuity) {
                double cost;
                motion(&prior,&grid,face ? best.face : best.box,&cost);
                if (cost>45) {
                    best=nil;
                }
            }
        }
        t.seen = now;
        t.since = best && best.since ? best.since : now;
        if (!still) {
            t.reference=[NSData dataWithBytes:&grid length:sizeof(grid)];
            t.anchor=anchor;
            t.measuredBody=t.box;
        }
        if (o.mode != Everyone) {
            if (best.recovered)
                best=nil;
            if (best) {
                BOOL sameLook=YES;
                if (face && best.hasPatch && t.hasPatch) {
                    UBFacePatch cur=t.patch, old=best.patch;
                    if (facePatchSimilarity(&cur,&old)<.50) sameLook=NO;
                }
                BOOL dropFair=best.fairRescue && rawSceneChange>8;
                t.vote = dropFair ? (UBVote){0} : best.vote;
                t.checked = best.checked;
                t.supported = dropFair ? 0 : best.supported;
                t.altFemale = (!dropFair && sameLook) ? best.altFemale : NO;
                t.altRun = (!dropFair && sameLook) ? best.altRun : 0;
                t.strongFemaleRun = dropFair ? 0 : best.strongFemaleRun;
                t.strongFemaleAt = dropFair ? 0 : best.strongFemaleAt;
                if (face && !dropFair && !cut && best.closeFemale && now-best.closeFemaleAt<.85 &&
                    overlap(best.face,anchor)>.25 && rawSceneChange<20) {
                    t.closeFemaleAt=best.closeFemaleAt;
                    t.closeFemale=YES;
                }
                t.fairFemaleMatch = !dropFair && sameLook && best.fairFemaleMatch;
                t.visualFemale = dropFair ? NO : best.visualFemale;
                t.fairRun = dropFair ? 0 : best.fairRun;
                t.child = best.child;
                t.childFirm = best.childFirm;
                t.fairRescue = (!dropFair && sameLook) ? best.fairRescue : NO;
                t.childChecked = best.childChecked;
                t.childPrev1 = best.childPrev1;
                t.childPrev2 = best.childPrev2;
                t.childChecks = best.childChecks;
                t.altChecked = best.altChecked;
                t.fairHasGender = sameLook ? best.fairHasGender : NO;
                t.fairFemale = sameLook ? best.fairFemale : 0;
                t.wideMale = face && anchor.size.width>=.35 && sameLook && best.wideMale;
                t.personAt = best.personAt;
                if (!dropFair && sameLook && now-best.memoryAt<=PersonMemorySeconds) {
                    t.memoryLabel = best.memoryLabel;
                    t.memoryVoice = best.memoryVoice;
                    t.memoryAt = best.memoryAt;
                } else {
                    t.memoryLabel = 0;
                    t.memoryVoice = NO;
                    t.memoryAt = 0;
                }
            }
            if (memoryAllowed && !still && !browser && face && (o.mode==Women || o.mode==Men) &&
                t.hasPatch && anchor.size.width>=.18 && anchor.size.height>=.10 &&
                fabs(t.yaw)<=.80 && !t.vote.confirmed) {
                double similarity=0;
                UBFacePatch memPatch=t.patch;
                UBPersonRef *mem=personRefBest(&memPatch,now,&similarity);
                if (mem) {
                    t.vote=(UBVote){.confirmed=mem->label,.candidate=mem->label,.count=2};
                    t.supported=now;
                    t.memoryLabel=mem->label;
                    t.memoryVoice=mem->voice ? YES : NO;
                    t.memoryAt=now;
                }
            }
            // Neither a remembered face nor a previous frame is fresh audio.
            t.hasVoice=!still && !browser && !cut && (o.mode==Women || o.mode==Men) &&
                face && voiceOwnerDominant && t==voiceOwner && anchor.size.width>=.12 &&
                isfinite(frame.voiceFemale);
            t.voiceFemale=t.hasVoice ? frame.voiceFemale : NAN;
            BOOL maleVoice=ubvMaleSupport(t);
            if (maleVoice) {
                t.altFemale=NO; t.altRun=0;
                t.fairAdultFemale=NO; t.fairRescue=NO;
            }
            BOOL closeFace=face && anchor.size.width>=.18 && fabs(t.roll)<1.40 &&
                (fabs(t.yaw)>.78 || fabs(t.roll)>.21 || (tracks.count>1 && fabs(t.yaw)>.40));
            BOOL sideFace=!o.faces && !hot && anchor.size.width>=.09 && anchor.size.width<=.35 &&
                fabs(CGRectGetMidX(anchor)-.5)>=.13;
            BOOL largeFront=face && !hot && memoryAllowed && found.count==1 &&
                MAX(anchor.size.width,anchor.size.height)>=.40 && fabs(t.roll)<=.35 && fabs(t.yaw)<=.55;
            BOOL largeTurn=face && !hot && memoryAllowed && found.count==1 &&
                anchor.size.height>=.30 && anchor.size.width>=.14 && fabs(t.roll)<=.85 &&
                fabs(t.yaw)>=.65 && fabs(t.yaw)<=1.4;
            BOOL bodyProfile=face && !o.faces && !hot && memoryAllowed && !still && !browser &&
                !t.child && !t.childFirm && best.vote.confirmed!=1 && profileWithTorso(t,image.extent.size);
            BOOL portrait=face && (anchor.size.width>=.35 || largeFront || largeTurn) && !hot;
            BOOL speaker=face && memoryAllowed && !o.faces && !hot && tracks.count==1 &&
                anchor.size.width<=.20 && anchor.size.height>=.09 &&
                t.box.size.height>=MAX(.36,anchor.size.height*1.6) &&
                fabs(t.roll)<.55 && !ubvClippedSmallFace(anchor);
            BOOL returningFace=face && best && CGRectIsEmpty(best.face) && tracks.count==1 &&
                !o.faces && !hot && !t.misses && now-t.childChecked>=.25;
            BOOL fullView=face && best && !still && !browser && !o.faces && !hot &&
                (o.mode==Women || o.mode==Men) && completeAfterEdge(best.face,anchor);
            BOOL retryAge=speaker && t.child && !t.childFirm && !t.misses;
            BOOL needFair = fullView || (face && !still && !browser &&
                (o.mode==Women || (o.mode==Men && (closeFace || sideFace || portrait || speaker || returningFace || bodyProfile))) &&
                (t.childChecked==0 || now-t.childChecked>=.25 || ((portrait || speaker) && !t.fairHasGender)) &&
                (closeFace || returningFace || retryAge || t.vote.confirmed!=1 || (speaker && t.fairFemale>=.45) ||
                 ((sideFace || altLow || portrait || speaker) && !t.fairHasGender)));
            if (needFair) {
                double teen=0, female=NAN, flippedFemale=NAN, flippedTeen=0;
                // Include hair and shoulders when the face is tiny or fills the screen.
                BOOL soloBody=!o.faces && tracks.count==1 && t.box.size.height>=.36;
                BOOL wideCrop=soloBody && anchor.size.width<.10;
                double rawP=fairFace(image,anchor,wideCrop ? 1.65 : 1.2,NO,&teen,&female);
                BOOL tightMatch=largeFront && !t.childFirm && !maleVoice && best.vote.confirmed!=1 &&
                    tightPortraitMatch(image,anchor,t.roll,rawP,&female);
                if (bodyProfile && !maleVoice && female>=.95 && rawP-teen<.15 && rawP<.60) {
                    double second=NAN, secondTeen=0;
                    double age=fairFace(image,anchor,wideCrop ? 1.2 : 1.45,NO,&secondTeen,&second);
                    if (age<.60 && second>=.90 &&
                        profileAgreement(female,rawP-teen,second,age-secondTeen,predictAttribute(image,t.box,2)))
                        tightMatch=YES;
                }
                // A large profile in a landscape frame can be narrow. The
                // frontal model may confidently misread it in both views.
                if (largeTurn && !t.childFirm && !maleVoice && best.vote.confirmed!=1 &&
                    female>=.95 && rawP-teen<.15 && rawP<.50) {
                    double tight=NAN, tightTeen=0;
                    double age=fairFace(image,anchor,1.0,NO,&tightTeen,&tight);
                    if (tight>=.95 && age-tightTeen<.15 && age<.50) tightMatch=YES;
                }
                t.wideMale=NO;
                if (portrait && female<.50 && (female>=.05 || o.mode==Men)) {
                    double wider=NAN;
                    fairFace(image,anchor,1.48,NO,NULL,&wider);
                    t.wideMale=wideMaleMatch(anchor.size.width,female,wider);
                }
                if (o.mode==Men && isfinite(female)) {
                    t.fairHasGender=YES;
                    t.fairFemale=female;
                }
                BOOL youngAdult=speaker && !t.childFirm && female>=.90 && rawP<.75 &&
                    rawP-teen<.20 && fabs(t.roll)<=.35;
                BOOL continuing=speaker && sameSpeaker(best,t,female,youngAdult ? rawP-teen : rawP);
                if (female<.30 || (!closeFace && !continuing)) t.closeFemale=NO;
                if (tightMatch) {
                    t.closeFemale=YES;
                    t.closeFemaleAt=now;
                }
                if (speaker && !closeFace && female>=.70 && (rawP<.45 || youngAdult)) {
                    double second=NAN, secondTeen=0;
                    double age=fairFace(image,anchor,wideCrop ? 1.2 : 1.65,NO,&secondTeen,&second);
                    if (speakerMatch(female,second,rawP,age) ||
                        (youngAdult && speakerAgeAgreement(female,second,rawP,teen,age,secondTeen)) ||
                        (continuing && female>=.75 && second>=.75 && age<.20)) {
                        t.closeFemale=YES;
                        t.closeFemaleAt=now;
                    }
                }
                if (closeFace && female>=.72 && memoryAllowed) {
                    double second=NAN, secondTeen=0;
                    CIImage *level=alignedFace(image,anchor,t.roll);
                    double age=fairFace(level,anchor,1.45,NO,&secondTeen,&second);
                    BOOL agrees=closeFemaleMatch(female,second,rawP,age);
                    if (!agrees && darkFraction>.50 && !hot && female>=.80) {
                        CIImage *lit=[image imageByApplyingFilter:@"CIGammaAdjust"
                            withInputParameters:@{@"inputPower":@.55}];
                        double bright=NAN, brightTeen=0;
                        double brightAge=fairFace(lit,anchor,1.2,NO,&brightTeen,&bright);
                        agrees=bright>=.90 && MIN(rawP,brightAge)<.40 && brightAge<.60;
                        if (agrees && brightAge<age) {
                            age=brightAge; secondTeen=brightTeen; second=bright;
                        }
                    }
                    if (agrees) {
                        t.closeFemale=YES;
                        t.closeFemaleAt=now;
                    }
                    if (t.closeFemale && second>=.52 && age<rawP) { rawP=age; teen=secondTeen; }
                }
                // Wide profile crops can include a second face. Check a tighter
                // crop and require supporting evidence from the visible torso.
                if (closeFace && memoryAllowed && !t.closeFemale && !hot && darkFraction>.55 &&
                    fabs(t.yaw)>.55 && female>=.32 && rawP-teen<.30) {
                    double tight=NAN, youngTeen=0;
                    double age=fairFace(image,anchor,1.05,NO,&youngTeen,&tight);
                    if (tight>=.48 && age-youngTeen<.20 && (tight>=.80 ||
                        bodyScore(image,portraitRegion(anchor,tracks),YES)<.32)) {
                        t.closeFemale=YES; t.closeFemaleAt=now;
                        rawP=age-youngTeen; teen=0;
                    }
                }
                if (!o.faces && anchor.size.width>=.30 && rawP>=.70 && female>=.95 &&
                    fabs(t.roll)<=.35 && rawP-teen>=.20) {
                    double wideTeen=0, wideFemale=NAN;
                    double wide=fairFace(image,anchor,1.65,NO,&wideTeen,&wideFemale);
                    if (wide<.55 && wideFemale>=.95) {
                        rawP=wide; teen=wideTeen; female=wideFemale;
                    }
                }
                if (o.mode==Women && isfinite(rawP)) {
                    if (isfinite(female)) { t.fairFemale=female; t.fairHasGender=YES; }
                    BOOL upsideDown=fabs(t.roll)>1.5;
                    BOOL upright=fabs(t.roll)<=.35;
                    double flippedP=NAN;
                    BOOL smallFlip=!upsideDown && anchor.size.width>=.11 &&
                        anchor.size.width<.19 && rawP>=.15 && rawP<.95 &&
                        isfinite(female) && female>=.60 && fabs(t.yaw)<=1.20;
                    if (upsideDown || smallFlip)
                        flippedP=fairFace(image,anchor,1.2,YES,&flippedTeen,&flippedFemale);
                    double childP=rawP;
                    if (upsideDown && isfinite(flippedP)) {
                        childP=MIN(rawP,flippedP);
                        teen=flippedTeen;
                    }
                    double p=childP;
                    t.fairFemaleMatch=ubvFairFemaleMatch(female,rawP-teen,t.roll,anchor.size.width);
                    if (t.fairFemaleMatch || (female>=.98 && anchor.size.width>=.22 &&
                        fabs(t.roll)<.5 && rawP-teen<.60)) p=rawP-teen;
                    if (sideFace && memoryAllowed && !upsideDown && p>=.70 && female>=.78 &&
                        shoulderFaceAgreement(female,rawP-teen,teen,faceScore(image,anchor,t.roll)))
                        p=rawP-teen;
                    if (!cut && !upsideDown && !o.faces && p>=.70 &&
                        continuingFemale(best,anchor,female,rawP-teen,teen,now))
                        p=rawP-teen;
                    t.fairAdultFemale = NO;
#if TARGET_OS_OSX
                    BOOL synthetic=isfinite(testScore);
#else
                    BOOL synthetic=NO;
#endif
                    if (synthetic) {
                        // The desktop regression harness overrides the face
                        // classifier directly; keep its deliberate correction.
                    } else {
                        BOOL rescue=NO, profileRescue=NO;
                        if (upright && isfinite(female) && rawP<.06 && fabs(t.yaw)<=.80) {
                            if (female>=.70 && anchor.size.width>=.18)
                                rescue=YES;
                            else if (female>=.92 && anchor.size.width>=.10 && anchor.size.width<=.18) {
                                rescue=YES;
                                profileRescue=YES;
                            }
                        }
                        else if (!upsideDown && fabs(t.roll)<=.35 &&
                                 fabs(t.yaw)>=.80 && fabs(t.yaw)<=1.35 &&
                                 fabs(t.pitch)<=.65 &&
                                 anchor.size.width>=.07 && anchor.size.width<=.20 &&
                                 isfinite(female) && rawP<.35 && female>=.50) {
                            rescue=YES;
                            profileRescue=YES;
                        } else if (!upsideDown && fabs(t.roll)<=.45 &&
                                 fabs(t.yaw)>.80 && fabs(t.yaw)<=1.35 &&
                                 fabs(t.pitch)<=.65 && anchor.size.width>=.08 &&
                                 isfinite(female) && rawP<.12 && female>=.90) {
                            rescue=YES;
                            profileRescue=YES;
                        }
                        else if (upright && isfinite(female) && rawP<.08 &&
                                 anchor.size.width>=.40 && female>=.65)
                            rescue=YES;
                        else if (smallFlip && isfinite(flippedP) && flippedP<.06 &&
                                 flippedFemale>=.25)
                            rescue=YES;
                        else if (!upsideDown && t.roll>=.35 && t.roll<=.85 &&
                                 t.yaw<=-.70 && t.yaw>=-1.15 &&
                                 isfinite(female) && female>=.85 &&
                                 anchor.size.width>=.22 && rawP<.10)
                            rescue=YES;
                        else if (upsideDown && anchor.size.width>=.18 &&
                                 isfinite(female) && isfinite(flippedFemale) &&
                                 childP<.70 && flippedFemale>=.10 &&
                                 (female>=.70 || flippedFemale>=.50))
                            rescue=YES;
                        if (clippedSmall) rescue=NO;
                        if (rescue) {
                            if (anchor.size.width<.18 && !nearFrameEdge(anchor) &&
                                !upsideDown && !smallFlip && !profileRescue) {
                                t.fairRun++;
                                if (t.fairRun<2) rescue=NO;
                            } else t.fairRun=1;
                        } else t.fairRun=0;
                        if (maleVoice && !profileRescue) rescue=NO;
                        if (rescue) {
                            t.fairAdultFemale=YES;
                            if (profileRescue) t.visualFemale=YES;
                        }
                    }
                    if (t.fairAdultFemale && !t.child) {
                        if (upsideDown) t.fairRescue=YES;
                        t.vote=(UBVote){.confirmed=-1,.candidate=-1,.count=2};
                        t.supported=now;
                    }
                    double prev1=t.childPrev1, prev2=t.childPrev2;
                    int checks=t.childChecks;
                    int n=MIN(3,checks+1);
                    double avg=(p+(checks>=1?prev1:0)+(checks>=2?prev2:0))/n;
                    // FairFace is not reliable on heavily overlaid faces; require
                    // three checks or a clean first frame, and keep a child track suppressed
                    // until the rolling average falls below the noise floor. A single
                    // strong false positive on an adult track is cleared on the next check.
                    BOOL strong=p>=.90 || (checks==0 && (p>=.75 || (p>=.70 && teen>=.55)));
                    BOOL sustained=checks>=2 && avg>=.70;
                    if (strong || sustained) {
                        t.child=YES;
                        if (sustained || (p>=.75 && (prev1>=.75 || checks>=2))) t.childFirm=YES;
                    } else if (t.child &&
                               ((!t.childFirm && p<.45) ||
                                (checks>=2 && avg<.35 &&
                                 !(t.childFirm && p<.15 && prev1>=.15)))) {
                        t.child=NO; t.childFirm=NO;
                        if (o.mode==Women) {
                            t.fairAdultFemale=NO;
                            if (t.vote.confirmed==-1) t.vote=(UBVote){0};
                        }
                    }
                    t.childPrev2=checks>=1 ? prev1 : 0;
                    t.childPrev1=p;
                    if (checks<3) t.childChecks=checks+1;
                }
                t.childChecked=now;
                maleVoice=ubvMaleSupport(t);
            }
            if (!cut && !still && !browser && !maleVoice && !t.closeFemale &&
                tracks.count==1 && found.count==1 && sameFemaleProfile(best,t,now)) {
                t.closeFemale=YES;
                t.closeFemaleAt=best.closeFemaleAt;
            }
            // Validate at the time the profile is accepted. A primary
            // classifier refresh can otherwise be several samples away.
            if (face && t.closeFemale && t.fairFemale<.95 && best.vote.confirmed!=-1 &&
                CGRectEqualToRect(t.face,t.box)) {
                double original=.5;
                double consensus=faceScoreConsensusWithOriginal(image,anchor,t.roll,&original);
                if (disputedProfile(best,t,original,consensus)) t.closeFemale=NO;
            }
            if (face && t.closeFemale && !t.child) {
                t.vote=(UBVote){.confirmed=-1,.candidate=-1,.count=2};
                t.supported=now;
            }
            if (best && (followEdge || followContinuity ||
                (followTorso && (!face || now-best.checked<.38)))) t.fromFace=YES;
            // Prefer a confirmed face while the same body is continuously
            // tracked. A new face, a cut or a lost body ends this handoff.
            if (!face && best && best.vote.confirmed && now-best.seen<.5 && sceneChange<14 &&
                change<22 && (!CGRectIsEmpty(best.face) || best.fromFace)) t.fromFace=YES;
            BOOL fairMale=t.fairHasGender && (t.fairFemale<.05 || t.wideMale);
            BOOL contraryFace=portrait && t.vote.confirmed==1 && t.fairHasGender && t.fairFemale<.50;
            if (contraryFace) t.altRun=0;
            if (!maleVoice && !fairMale && !contraryFace && !t.altFemale && !t.child) {
                if (altLow) {
                    if (++t.altRun>=2) { t.altFemale=YES; t.altRun=0; }
                } else t.altRun=0;
            }
            if (t.altFemale && fairMale && fabs(t.roll)<=.65) {
                t.altFemale=NO; t.altRun=0;
                if (t.vote.confirmed==-1) t.vote=(UBVote){0};
            }
            if (t.altFemale && t.vote.confirmed!=-1) {
                t.vote=(UBVote){.confirmed=-1,.candidate=-1,.count=2};
                t.supported=now;
            }
            BOOL altFemale=t.altFemale;
            BOOL matureTrack=t.since && now-t.since>1.1;
            BOOL due=now-t.checked >= (hot ? .85 :
                (matureTrack && t.vote.confirmed && !t.vote.doubts && sceneChange<20 && change<30) ? .85 : .42);
            if (!t.fromFace) {
                BOOL lookChanged=NO;
                if (face && best && best.hasPatch && t.hasPatch) {
                    UBFacePatch cur=t.patch, oldPatch=best.patch;
                    lookChanged=facePatchSimilarity(&cur,&oldPatch)<.50;
                }
                BOOL changedDue=change>16 && (!matureTrack || lookChanged ||
                    now-t.checked>=(sceneChange<10 ? .25 : .45));
                if (sceneChange>25 || due || changedDue ||
                    (!t.vote.confirmed && (!matureTrack || now-t.checked>=.30)) ||
                    (t.vote.doubts && (!matureTrack || now-t.checked>=.30))) {
                t.checked = now;

                // A profile may show only one eye. Compare a wider head
                // crop and the independently detected standing figure.
                BOOL corroborated=NO, uncertainBody=NO, strongProfileBody=NO, mirrorBodyCorroborated=NO;
                CGFloat ratio=t.box.size.width*image.extent.size.width /
                    MAX(1,t.box.size.height*image.extent.size.height);
                CGFloat relativeHeight=t.box.size.height*image.extent.size.height /
                    MIN(image.extent.size.width,image.extent.size.height);
                // 0234 expects a standing pedestrian. Retain the small model
                // for merged seated groups and silhouettes cut by the edge.
                BOOL clipped=!face && (t.box.origin.x<.025 || CGRectGetMaxX(t.box)>.975);
                // A person entering or leaving at the frame edge is still a
                // full figure; the pedestrian model is reliable there until
                // a label is established.
                BOOL resnet=!o.faces && (face || fabs(classify(image,t.box,NO)-.5)<.38) &&
                    (!clipped || !t.vote.confirmed) &&
                    (ratio<.64 || weakFace || (face && ratio<1.0)) &&
                    t.box.size.width*image.extent.size.width>=48 &&
                    (!face || anchor.size.height<t.box.size.height*.32 || weakFace);
                double originalFace=.5;
                double score=face ? faceScoreConsensusWithOriginal(image,anchor,t.roll,&originalFace) : bodyScore(image,anchor,resnet);
                double primaryScore=score;
                BOOL strongVisualFemale=NO;
                if (face && o.mode==Women) {
                    BOOL strongCrop=ubvStrongFemaleCrop(originalFace,score,t.roll,anchor.size.width);
                    BOOL noVisualSupport=t.wideMale || (t.fairHasGender && t.fairFemale<.20 &&
                        (maleVoice || !t.hasVoice));
                    if (strongCrop) {
                        if (t.strongFemaleRun<2) t.strongFemaleRun++;
                        if ((t.strongFemaleRun>=2 || (t.fairHasGender && t.fairFemale>=.80)) &&
                            !noVisualSupport) t.strongFemaleAt=now;
                    } else t.strongFemaleRun=0;
                    strongVisualFemale=t.strongFemaleAt>0 && now-t.strongFemaleAt<=1.0;
                    if (strongVisualFemale &&
                        ubvVisualFemaleConflict(t.fairFemale,t.fairHasGender,t.hasVoice,maleVoice,score)) {
                        strongVisualFemale=NO;
                        t.strongFemaleRun=0;
                        t.strongFemaleAt=0;
                    }
                }
#if TARGET_OS_OSX
                t.strongFemaleRun=0; t.strongFemaleAt=0; strongVisualFemale=NO;
#endif
                if (ubvProfileRescueRejected(t.visualFemale,score,primaryScore,
                                             maleVoice,t.voiceFemale)) {
                    t.visualFemale=NO;
                    t.fairAdultFemale=NO;
                    t.fairRun=0;
                    if (t.vote.confirmed==-1) t.vote=(UBVote){0};
                }
                BOOL reliableFemale=(face && t.closeFemale && !t.child && !maleVoice) ||
                    (o.mode==Women && (strongVisualFemale || (t.visualFemale && !t.child)));
                if (largeFront && (still || browser) && o.mode==Women && !t.child &&
                    !t.vote.confirmed && score<=.35 && (!browser || !titleAcrossFace(image,anchor))) {
                    double female=NAN;
                    double age=fairFace(image,anchor,1.2,NO,NULL,&female);
                    reliableFemale=tightPortraitMatch(image,anchor,t.roll,age,&female);
                    if (reliableFemale) { t.fairHasGender=YES; t.fairFemale=female; }
                }
                BOOL narrowBody=relativeHeight>.32 && ratio<.65;
                BOOL weakBody=weakFace && relativeHeight>.18 && ratio<.80;
                BOOL smallFaceBody=face && ratio<1.0;
                BOOL strongConfirmedFace=face && t.vote.confirmed && !weakFace && !profileFace &&
                    fabs(score-.5)>=.42 && (score-.5)*t.vote.confirmed>0 &&
                    anchor.size.width>=.12 && !t.vote.doubts;
                if (!strongConfirmedFace && !still && !browser && !o.faces && (narrowBody || weakBody || smallFaceBody) &&
                    !CGRectEqualToRect(t.face,t.box)) {
                    CGRect upper=t.box;
                    upper.origin.y+=.20*upper.size.height;
                    upper.size.height*=.80;
                    double body=face ? bodyScore(image,t.box,resnet) : score;
                    double torso=bodyScore(image,upper,resnet);
                    int sign=body>.5 ? 1 : -1;
                    double a=(body-.5)*sign, b=(torso-.5)*sign;
                    BOOL faceAligned=!face || weakFace || (score-.5)*sign>.10;
                    BOOL bodyAgree=faceAligned && (body-.5)*(torso-.5)>0 &&
                        (fabs(body-.5)>.15 || fabs(torso-.5)>.15) &&
                        fabs(body-.5)+fabs(torso-.5)>.30;

                    if (face) {
                        CGRect mid=t.box;
                        mid.origin.y+=.10*mid.size.height;
                        mid.size.height*=.90;
                        double middle=bodyScore(image,mid,resnet);
                        // Ignore a single bad crop (e.g. moving legs).
                        double median=MAX(MIN(body,torso),MIN(MAX(body,torso),middle));
                        BOOL bothModelsAgree=NO;
                        if (resnet) {
                            // Seated people can look like the opposite class
                            // to the standing-pedestrian model. Reconcile it
                            // with the small body model and the face.
                            double sBody=classify(image,t.box,NO);
                            double sTorso=classify(image,upper,NO);
                            double sMedian=(sBody+sTorso)*.5;
                            double sMiddle=sMedian;
                            BOOL resAgree=(body-.5)*(torso-.5)>0;
                            BOOL smallAgree=(sBody-.5)*(sTorso-.5)>0;
                            BOOL modelConflict=smallAgree && resAgree &&
                                (sMedian-.5)*(median-.5)<0;
                            bothModelsAgree=resAgree && smallAgree &&
                                (sMedian-.5)*(median-.5)>0;
                            BOOL faceAgainstSmall=(originalFace-.5)*(sMedian-.5)<-.10;
                            BOOL chooseSmall=smallAgree && !resAgree && !faceAgainstSmall;
                            if (modelConflict && (originalFace-.5)*(sMedian-.5)>0)
                                chooseSmall=YES;
                            if (chooseSmall) {
                                body=sBody; torso=sTorso; middle=sMiddle; median=sMedian;
                            } else if (modelConflict && fabs(score-.5)<.10 &&
                                fabs(originalFace-.5)<.30) {
                                body=torso=middle=median=.5;
                                uncertainBody=YES;
                            }
                        }
                        sign=median>.5 ? 1 : -1;
                        BOOL extremeProfile=fabs(t.yaw)>1.12 || fabs(t.pitch)>1.15;
                        strongProfileBody=weakFace && !extremeProfile && bothModelsAgree &&
                            fabs(score-.5)<=.42 && (median-.5)*sign>.10 &&
                            MAX((body-.5)*sign,(torso-.5)*sign)>.30 &&
                            MIN((body-.5)*sign,(torso-.5)*sign)>.08 &&
                            (ratio<.55 || MIN((body-.5)*sign,(torso-.5)*sign)>.22);
                        faceAligned=profileFace || fabs(score-.5)<=.10 || (score-.5)*sign>.10 ||
                            (originalFace-.5)*sign>.15;
                        bodyAgree=faceAligned && (body-.5)*(torso-.5)>0 &&
                            (fabs(body-.5)>.15 || fabs(torso-.5)>.15) &&
                            fabs(body-.5)+fabs(torso-.5)>.30;
                        BOOL strong=fabs(median-.5)>.39;
                        double context=faceScore(image,CGRectInset(anchor,-.10*anchor.size.width,
                            -.10*anchor.size.height),t.roll);
                        double wider=faceScore(image,CGRectInset(anchor,-.20*anchor.size.width,
                            -.20*anchor.size.height),t.roll);
                        double agree=MIN((context-.5)*sign,(wider-.5)*sign);
                        corroborated=(strong && (anchor.size.height<t.box.size.height*.25 || weakFace)) ||
                            bodyAgree ||
                            (agree>.23 && fabs(median-.5)>.10) ||
                            (agree>.30 && (body-.5)*sign>.35) ||
                            ((score-.5)*sign>.34 && fabs(median-.5)>.21);
                        if (!corroborated && fabs(score-.5)<.02 && (median-.5)*sign>.02 &&
                            ((fabs(originalFace-.5)>.30 && (originalFace-.5)*sign>.30) ||
                             (profileFace && fabs(originalFace-.5)>.18 && (originalFace-.5)*sign>.18))) {
                            corroborated=YES;
                            mirrorBodyCorroborated=YES;
                        }
                        if (!weakFace && !corroborated && (body-.5)*sign>.15 && fabs(median-.5)>.07 &&
                            (score-.5)*sign<.30) {
                            double head=faceScore(image,CGRectInset(anchor,-.30*anchor.size.width,
                                -.30*anchor.size.height),t.roll);
                            double hair=faceScore(image,CGRectInset(anchor,-.40*anchor.size.width,
                                -.40*anchor.size.height),t.roll);
                            corroborated=MIN((head-.5)*sign,(hair-.5)*sign)>.27 ||
                                (agree>.16 && (body-.5)*sign>.24);
                        }
                        // A confident face must not be overruled by a body
                        // model that reads the same crop differently. This
                        // protects clear male faces in group shots; profile
                        // women keep their established label through the
                        // temporal guards instead.
                        if (ubvFaceBodyBlocked(face,strongProfileBody,weakFace,score,originalFace,sign))
                            corroborated=NO;
                        if (!corroborated && best && best.vote.confirmed==sign &&
                            sceneChange<18 && overlap(best.box,t.box)>.48 &&
                            fabs(median-.5)>.12 && difference(&grid,&prior,t.box)<26)
                            score=.5;
                    } else if (!face && ratio<.47 && a>.39 && b>.36) {
                        CGRect mid=t.box;
                        mid.origin.y+=.10*mid.size.height;
                        mid.size.height*=.90;
                        corroborated=(bodyScore(image,mid,resnet)-.5)*sign>.36;
                    } else if (!face && tracks.count>1 && relativeHeight>.65 && ratio<.48 &&
                               (t.box.origin.x<.025 || CGRectGetMaxX(t.box)>.975)) {
                        // Only accept a partial silhouette if a third crop and
                        // the independent small body model agree.
                        CGRect middle=t.box;
                        middle.origin.y+=.1*middle.size.height;
                        middle.size.height*=.9;
                        double mid=bodyScore(image,middle,resnet);
                        corroborated=MIN(a,b)>.30 && MAX(a,b)>.38 && (mid-.5)*sign>.10;
                        if (!corroborated && relativeHeight>.60 && fabs(torso-.5)>.22 &&
                            found.count && ratio<.48) {
                            // The lower edge can include subtitles or a table.
                            // Require agreement across three upper crops.
                            CGRect chest=t.box;
                            chest.origin.y+=.30*chest.size.height;
                            chest.size.height*=.70;
                            sign=torso>.5 ? 1 : -1;
                            corroborated=(body-.5)*sign>-.09 && (mid-.5)*sign>.025 &&
                                (bodyScore(image,chest,resnet)-.5)*sign>.19;
                        }
                        if (corroborated) {
                            double sBody=classify(image,t.box,NO);
                            double sTorso=classify(image,upper,NO);
                            double sMid=classify(image,middle,NO);
                            double sMedian=MAX(MIN(sBody,sTorso),MIN(MAX(sBody,sTorso),sMid));
                            if ((sMedian-.5)*sign<=0) corroborated=NO;
                        }
                    } else if (!face && ratio<.65 && (body-.5)*(torso-.5)>0 &&
                               MIN((body-.5)*sign,(torso-.5)*sign)>.34) {
                        // An interior body-only detection (often a background
                        // person behind a table) needs both models and a third
                        // crop to agree before it can start a mask.
                        double sBody=classify(image,t.box,NO);
                        double sTorso=classify(image,upper,NO);
                        CGRect mid=t.box;
                        mid.origin.y+=.10*mid.size.height;
                        mid.size.height*=.90;
                        double sMid=classify(image,mid,NO);
                        corroborated=(sBody-.5)*sign>.18 && (sTorso-.5)*sign>.12 &&
                            (sMid-.5)*sign>.18;
                    }
                    if (corroborated) score=.5+sign*.46;
                }
                // On a downward gaze the tight crop can exclude the
                // forehead. Require both larger crops to agree strongly.
                if (face && !browser && !still && !corroborated && fabs(score-.5)<.40 &&
                    anchor.size.width>.12 &&
                    anchor.size.width*image.extent.size.width>=24) {
                    double outer=faceScore(image,CGRectInset(anchor,-.15*anchor.size.width,
                        -.15*anchor.size.height),t.roll);
                    if (fabs(outer-.5)>.40) {
                        double check=faceScore(image,CGRectInset(anchor,-.25*anchor.size.width,
                            -.25*anchor.size.height),t.roll);
                        if ((outer-.5)*(check-.5)>.17 && (score-.5)*(outer-.5)>-.11) {
                            score=(outer+check)*.5;
                            corroborated=YES;
                        }
                    }
                }
                // Do not seed or flip a label from a face covered in titles.
                if (browser && face && anchor.size.width>.08 &&
                    (!t.vote.confirmed || (score-.5)*t.vote.confirmed<0) &&
                    titleAcrossFace(image,anchor)) score=.5;
                // Wide seated groups can produce a single, confidently
                // wrong body vote. Check the upper portion independently.
                if (!corroborated && !face && !still && tracks.count>1 && fabs(score-.5)>=.38) {
                    CGRect upper=anchor;
                    upper.origin.y+=.16*upper.size.height;
                    upper.size.height*=.84;
                    upper=CGRectInset(upper,.06*upper.size.width,0);
                    double check=bodyScore(image,upper,resnet);
                    if ((check-.5)*(score-.5)<=0 ||
                        (anchor.size.width*image.extent.size.width>.70*anchor.size.height*image.extent.size.height &&
                         fabs(check-.5)<.40)) score=.5;
                }
                // Wide overlapping seated bodies are not an independent
                // observation, even if the same merged crop repeats.
                if (!face && !still && !browser && tracks.count>=2 && found.count &&
                    ratio>.70 && anchor.size.width>.30 && !best.vote.confirmed)
                    score=.5;
                if (face && !browser && !still && !corroborated && !t.vote.confirmed &&
                    fabs(score-.5)>.39 && anchor.size.width<.12) {
                    // A tiny profile can be confidently wrong. Discard a
                    // prediction contradicted by a slightly wider crop.
                    double check=faceScore(image,CGRectInset(anchor,-.18*anchor.size.width,
                        -.18*anchor.size.height),t.roll);
                    if ((check-.5)*(score-.5)<-.08) score=.5;
                }
                // A partial body from a tiled pass can duplicate a
                // stronger face track. Do not start a second mask there.
                if (!face && !still && !browser && !best.vote.confirmed) {
                    for (UBTrack *other in tracks) {
                        if (CGRectIsEmpty(other.face)) continue;
                        CGRect common=CGRectIntersection(anchor,other.box);
                        if (common.size.width*common.size.height>.65*anchor.size.width*anchor.size.height) {
                            score=.5;
                            break;
                        }
                    }
                }
                // A body crop can include background along the edges. Accept
                // borderline votes only if both neighbouring crops agree.
                if (!face && fabs(score-.5)>=.38 && fabs(score-.5)<.43) {
                    int sign=score>.5 ? 1 : -1;
                    CGFloat dx=.025*anchor.size.width,dy=.025*anchor.size.height;
                    double inner=bodyScore(image,CGRectInset(anchor,dx,dy),resnet);
                    double outer=bodyScore(image,CGRectInset(anchor,-dx,-dy),resnet);
                    if (sign*(inner-.5)>=.38 && sign*(outer-.5)>=.38)
                        score=.5+sign*.43;
                }
#if TARGET_OS_OSX
                if (!still && face && isfinite(testScore)) { score=testScore; primaryScore=testScore; }
                if (!still && !face && isfinite(testBodyScore)) score=testBodyScore;
#endif
                // On a distant full figure a tilted face can be only a few pixels wide.
                if (o.mode==Women && !browser && !still && !o.faces && tracks.count==1 &&
                    !t.child && t.box.size.height>=.36 && ratio<.65 &&
                    (!face || (anchor.size.width<.20 && primaryScore<=.70)) &&
                    t.fairHasGender && t.fairFemale>=.15 &&
                    bodyScore(image,t.box,YES)<.045)
                    reliableFemale=YES;
                if (uncertainBody) score=.5;
                if (o.mode==Women && face && t.fairFemaleMatch && !t.child && primaryScore<.5)
                    reliableFemale=YES;
                if (t.hasVoice && !t.child && !(reliableFemale && t.voiceFemale<=.25)) {
                    score=ubvFuseScore(score,t.voiceFemale);
                    primaryScore=ubvFuseScore(primaryScore,t.voiceFemale);
                }
                UBVote vote = t.vote;
                if (nearby && (score-.5)*nearby.vote.confirmed>.35) {
                    vote=nearby.vote;
                    [pool removeObject:nearby];
                }
                // A few contradictory samples at display rate can span just
                // milliseconds. Debounce only while the same patch is present.
                BOOL stable=sceneChange<14 && change<16;
                if (!stable && face && best && vote.confirmed && !browser &&
                    sceneChange<27 && change<46 && now-best.seen<.35 &&
                    overlap(anchor,best.face)>.36 && (score-.5)*vote.confirmed<.30) {
                    CGPoint expected=CGPointMake(CGRectGetMidX(anchor)-CGRectGetMidX(best.face),
                                                 CGRectGetMidY(anchor)-CGRectGetMidY(best.face));
                    CGPoint shift;
                    if (lowerFaceMotion(&prior,&grid,best.face,expected,&shift) &&
                        overlap(CGRectOffset(best.face,shift.x,shift.y),anchor)>.50) {
                        stable=YES;
                        change=MIN(change,15.);
                    }
                }
                if (best && vote.confirmed && stable &&
                    (score-.5)*vote.confirmed <= -(face ? .30 : .43)) {
                    t.conflictSince=best.conflictSince ?: now;
                    if (now-t.conflictSince<.32) score=.5;
                }
                // Judge a reset by the final class score. For a face the raw
                // face score must also disagree; a body crop that briefly
                // overrides a neutral face is not a new person.
                BOOL resetContrary=(score-.5)*vote.confirmed < -.35;
                if (face) resetContrary=resetContrary &&
                    (primaryScore-.5)*vote.confirmed < -.20;
                if ((cut || change>16) && !(face && weakFace) &&
                    (face || !best || sceneChange>18) &&
                    resetContrary && !(t.memoryLabel && now-t.memoryAt<1.2)) vote=(UBVote){0};
                // Small profile faces are the least reliable input. A burst
                // of such predictions must not flip an established label;
                // keep the decision ambiguous unless the body agrees.
                double observed=score;
                if (face && vote.confirmed && !corroborated &&
                    weakFace &&
                    (observed-.5)*vote.confirmed < -.30) observed=.5;
                UBVote result = UBObserve(vote,observed,face);
                // An ambiguous face in a moving scene (or a small profile)
                // is still the same tracked person. Do not let those
                // observations erode an established label; a deliberate
                // correction on a stable large face keeps its old timing.
                double margin=face ? .30 : .43;
                BOOL ambiguous=observed>.5-margin && observed<.5+margin;
                BOOL smallFace=weakFace;
                if (vote.confirmed && ambiguous && (!stable || (face && smallFace))) {
                    result.confirmed=vote.confirmed;
                    result.doubts=0;
                }
                // A decisive face can start a mask immediately. For weaker
                // votes corroborate with a second crop before waiting for video.
                if (!still && face && !profileFace && !vote.confirmed && !vote.candidate &&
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
                if (!still && face && !result.confirmed &&
                    anchor.size.width>=.06 && anchor.size.width<=.15 &&
                    fabs(t.yaw)>=.80 && fabs(t.yaw)<=1.40 && fabs(t.roll)<=.35 &&
                    ((result.candidate==-1 && score<=.24) || originalFace<=.20)) {
                    result.confirmed=-1;
                }
                BOOL directFaceConfirm=face && (!weakFace || mirrorBodyCorroborated || strongProfileBody);
                if (corroborated && !vote.confirmed && result.candidate &&
                    (directFaceConfirm || (!face && (result.count>=2 || fabs(primaryScore-.5)>.44))))
                    result.confirmed=result.candidate;
                if (!still && !result.confirmed && result.candidate) needsConfirmation=YES;
                // Ambiguous angles can generate several weak predictions in
                // quick succession. Bound the grace period by wall time.
                if (result.confirmed && (score-.5)*result.confirmed>.26)
                    t.supported=now;
                if (!face && best && vote.confirmed && !result.candidate && change<16 && sceneChange<14)
                    result.confirmed=vote.confirmed;
                if (best && vote.confirmed && !result.candidate && sceneChange<16 &&
                    now-t.supported<2.5 && overlap(best.box,t.box)>.58 &&
                    difference(&grid,&prior,t.box)<18) result.confirmed=vote.confirmed;
                if (best && !result.confirmed && vote.confirmed &&
                    (face || (change<16 && sceneChange<14)) &&
                    now-t.supported<(change<19 && sceneChange<15 ? 2.0 : 1.1) && fabs(score-.5)<.30 && change<38)
                    result.confirmed=vote.confirmed;
                if (still) result.confirmed=result.candidate;
                if (maleVoice && !reliableFemale && result.confirmed==-1 && score<=.5) result=(UBVote){0};
                if (reliableFemale) {
                    result=(UBVote){.confirmed=-1,.candidate=-1,.count=2,.doubts=0};
                    t.supported=now;
                }
                if (altFemale && !maleVoice) {
                    result=(UBVote){.confirmed=-1,.candidate=-1,.count=2,.doubts=0};
                    t.supported=now;
                }
                if (o.mode==Women && t.fairAdultFemale && !t.child && !maleVoice) {
                    result=(UBVote){.confirmed=-1,.candidate=-1,.count=2};
                    t.supported=now;
                }
                if (memoryAllowed && t.memoryVoice && t.memoryLabel &&
                    !(maleVoice && !reliableFemale && t.memoryLabel==-1) &&
                    !(reliableFemale && t.memoryLabel==1) &&
                    result.confirmed!=t.memoryLabel) {
                    result=(UBVote){.confirmed=t.memoryLabel,.candidate=t.memoryLabel,.count=2,.doubts=0};
                    t.supported=now;
                }
                // Thumbnails have no subsequent frames to correct a false
                // positive. Only recheck faces that would actually be blurred.
                if (still && o.mode==Women && face && !reliableFemale && result.confirmed==-1 &&
                    anchor.size.width>=.12 && !hot) {
                    double female=NAN;
                    fairFace(image,anchor,1.2,NO,NULL,&female);
                    if (isfinite(female)) {
                        t.fairHasGender=YES;
                        t.fairFemale=female;
                    }
                }
                if (ubvFairMaleVeto(o.mode,face,t.fairHasGender,t.fairFemale,
                                    t.child,t.childFirm,reliableFemale) && result.confirmed==-1)
                    result=(UBVote){0};
                if (o.mode==Women && clippedSmall && !reliableFemale && result.confirmed==-1)
                    result=(UBVote){0};
                t.vote=result;
            }
            }
            if (face && t.wideMale && !t.child && !t.visualFemale && !t.closeFemale &&
                !t.fairFemaleMatch && now-t.strongFemaleAt>1.0) {
                if (o.mode==Men && t.fairFemale<.20) {
                    t.vote=(UBVote){.confirmed=1,.candidate=1,.count=2};
                    t.supported=now;
                } else if (t.vote.confirmed==-1) {
                    t.vote=(UBVote){0};
                }
            }
            if (!cut && !still && !browser && !hot && !o.faces && !maleVoice && !t.memoryVoice &&
                (o.mode==Women || o.mode==Men) && disputedBack(t,image.extent.size,now)) {
                BOOL separate=YES;
                for (UBTrack *other in tracks)
                    if (other!=t && CGRectIntersectsRect(other.box,t.box)) { separate=NO; break; }
                if (separate && classify(image,t.box,NO)<.10 && predictAttribute(image,t.box,2)<.025) {
                    CGRect upper=t.box;
                    upper.origin.y+=.28*upper.size.height;
                    upper.size.height*=.72;
                    if (predictAttribute(image,upper,2)<.05) {
                        t.vote=(UBVote){.confirmed=-1,.candidate=-1,.count=2};
                        t.supported=t.checked=now;
                    }
                }
            }
            if (!cut && tracks.count==1 && turningProfile(best,t,now)) {
                t.vote=best.vote;
                t.supported=best.supported;
                t.closeFemale=t.altFemale=t.visualFemale=NO;
            }
        }
        if (t.splitEdge && !t.child && !t.childFirm) {
            int label=face ? 1 : -1;
            t.vote=(UBVote){.confirmed=label,.candidate=label,.count=2};
            t.supported=now;
        }
        if (memoryAllowed && !still && !browser && (o.mode==Women || o.mode==Men) && t.vote.confirmed &&
            !CGRectIsEmpty(t.face) && t.hasPatch && t.face.size.width>=.18 &&
            t.face.size.height>=.10 && fabs(t.yaw)<=.80 && now-t.personAt>=.5) {
            BOOL voiceMatch=t.hasVoice && t.fairHasGender && !t.child &&
                !t.altFemale && !t.fairAdultFemale &&
                ((t.vote.confirmed==-1 && t.voiceFemale>=.75 && t.fairFemale>=.75) ||
                 (t.vote.confirmed==1 && ubvMaleSupport(t)));
            if (voiceMatch) {
                UBFacePatch voicePatch=t.patch;
                personRefRemember(&voicePatch,t.vote.confirmed,YES,now);
                t.memoryLabel=t.vote.confirmed;
                t.memoryVoice=YES;
                t.memoryAt=now;
            }
            t.personAt=now;
        }
        if (!still && !browser && (o.mode==Women || o.mode==Men) &&
            t.vote.confirmed==-1 && !CGRectIsEmpty(t.face) && t.hasPatch &&
            t.face.size.width>=.18 && t.face.size.height>=.10 && fabs(t.yaw)<=.80 &&
            now-t.refAt>=.5) {
            faceRefs[faceRefNext % MaxFaceRefs]=t.patch;
            faceRefNext++;
            if (faceRefCount<MaxFaceRefs) faceRefCount++;
            t.refAt=now;
        }
        [valid addObject:t];
    }
    if (!still && !browser && !o.faces && (o.mode==Women || o.mode==Men))
        recoverAppearance(valid,&grid,now);
    int remainingMatches=4;
    // Bridge brief detector gaps only on a matching patch. Never overlay
    // an unmatched old box on a newly detected person.
    for (UBTrack *old in pool) {
        if (old.recovered) continue;
        BOOL keepUnknown=(o.uncertain || o.mode==Unknown) && now-old.seen<.44;
        if (now-old.seen>2.0 || (!old.vote.confirmed && !old.vote.candidate && o.mode!=Everyone && !keepUnknown)) continue;
        // A departure through the side or top usually leaves background.
        // Keep the normal motion and neighbour checks for a cropped torso.
        if (old.fromFace && CGRectIsEmpty(old.face) && nearFrameEdge(old.box) &&
            now-old.seen>.10 && (browser || o.faces || cut || valid.count ||
                !croppedTorsoPresent(old,&grid,now))) continue;
        if (CGRectIsEmpty(CGRectIntersection(old.box,unit))) continue;
        if (!CGRectIsEmpty(old.face)) {
            CGPoint fc=CGPointMake(CGRectGetMidX(old.face),CGRectGetMidY(old.face));
            if (fc.x<.01 || fc.x>.99 || fc.y<.01 || fc.y>.99) continue;
        }
        double cost;
        CGPoint delta=motionNear(&prior,&grid,CGRectIsEmpty(old.face)?old.box:old.face,pan,&cost);
        if (!browser && cost>23 && old.vote.confirmed && sceneChange<22 &&
            now-old.seen<.35 && old.misses<2 && !CGRectIsEmpty(old.face)) {
            CGPoint shift;
            if (lowerFaceMotion(&prior,&grid,old.face,pan,&shift) &&
                overlap(CGRectOffset(old.face,shift.x,shift.y),old.face)>.45) {
                delta=shift;
                cost=23;
            }
        }
        // Head motion and closed eyes can invalidate the face patch
        // while the measured torso still occupies the same place.
        if (cost>23 && !still && old.vote.confirmed && sceneChange<17 &&
            now-old.seen<.48 && !CGRectIsEmpty(old.face) &&
            !CGRectEqualToRect(old.box,old.face) && old.box.size.height>.18) {
            CGRect torso=CGRectInset(old.box,.18*old.box.size.width,.22*old.box.size.height);
            double bodyCost;
            CGPoint shift=motionNear(&prior,&grid,torso,pan,&bodyCost);
            if (bodyCost<15 && overlap(old.box,CGRectOffset(old.box,shift.x,shift.y))>.52) {
                cost=bodyCost;
                delta=shift;
            }
        }
        // Locate the original patch near its predicted *current* position.
        // Searching around the old detection loses a moving face after two
        // grid cells, even when every intermediate frame matches.
        // When the head disappears, compare the moving torso against the
        // original detection too. A chain of similar frames alone can drift.
        BOOL bodyBridge=NO;
        if (!browser && !o.faces && old.vote.confirmed && old.reference &&
            !CGRectIsEmpty(old.measuredBody) && (!CGRectIsEmpty(old.face) || old.fromFace) &&
            now-old.seen<.82 && sceneChange<20 && !cut) {
            CGRect patch=CGRectInset(old.box,.22*old.box.size.width,.30*old.box.size.height);
            double local;
            CGPoint step=motionNear(&prior,&grid,patch,pan,&local);
            CGRect predicted=CGRectOffset(old.box,step.x,step.y);
            if (local<17 && torsoMatches(old.reference.bytes,old.measuredBody,&grid,predicted)) {
                bodyBridge=YES;
                cost=local;
                delta=step;
            }
        }
        if (!bodyBridge && !browser && !still && !cut && !o.faces && !skipDetect &&
            old.vote.confirmed && now-old.seen<.68 && sceneChange<24 &&
            remainingMatches>0 && (cost>17 || old.misses>=1 || valid.count>1)) {
            CGPoint step;
            remainingMatches--;
            if (!priorImage && lastFrameImage && fabs(lastFrameScale-scale)<1e-6) {
                CIImage *lastSmall=[lastFrameImage imageByApplyingTransform:CGAffineTransformMakeScale(lastFrameScale,lastFrameScale)];
                CGImageRef copy=[ci createCGImage:lastSmall fromRect:CGRectIntegral(lastSmall.extent)];
                if (copy) {
                    priorImage=[CIImage imageWithCGImage:copy];
                    CGImageRelease(copy);
                }
            }
            if (trackPatch(priorImage,small,old,&step)) {
                CGRect predicted=CGRectOffset(old.box,step.x,step.y);
                UBTrack *match=nil;
                BOOL ambiguous=NO;
                for (UBTrack *candidate in valid) {
                    if (overlap(predicted,candidate.box)<.45) continue;
                    if (match || candidate.vote.confirmed || candidate.vote.candidate==-old.vote.confirmed) {
                        ambiguous=YES;
                        break;
                    }
                    match=candidate;
                }
                if (!ambiguous && match) {
                    match.vote=old.vote;
                    match.supported=old.supported;
                    match.checked=old.checked;
                    continue;
                }
                if (!ambiguous) {
                    delta=step;
                    cost=MIN(cost,16.);
                    bodyBridge=YES;
                }
            }
        }
        if (!bodyBridge && (old.misses>=2 || now-old.seen>.46)) {
            if ((sceneChange>13 && !(moving && cost<15)) || !old.reference) continue;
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
            // a confirmed body track through the turn even when the whole
            // frame changes; the torso position is still measured.
            BOOL allowBody=old.vote.confirmed && now-old.seen<.22 && sceneChange<20;
            if (old.misses || cost>49 ||
                ((CGRectIsEmpty(old.face) || difference(&grid,&prior,unit)>14) && !allowBody)) continue;
        }
        // Tiled detections are intermittent. A candidate can still receive
        // independent votes from new pixels while the same patch is visible.
        if (!hot && !browser && !old.vote.confirmed && old.vote.candidate && old.box.size.height<.30 &&
            now-old.checked>=.04 && now-old.seen<.32 && cost<14 && sceneChange<16) {
            BOOL head=!CGRectIsEmpty(old.face);
            CGRect r=CGRectOffset(head ? old.face : old.box,delta.x,delta.y);
            double score=head ? faceScore(image,r,old.roll) : classify(image,r,NO);
            old.vote=UBObserve(old.vote,score,head);
            old.checked=now;
            if (old.vote.confirmed) old.supported=now;
        }
        old.box=CGRectOffset(old.box,delta.x,delta.y);
        if (!CGRectIsEmpty(old.face)) old.face=CGRectOffset(old.face,delta.x,delta.y);
        BOOL occupied = NO;
        for (UBTrack *t in valid) {
            if (!CGRectIntersectsRect(t.box,old.box)) continue;
            if (valid.count>1 && old.vote.confirmed && !t.vote.confirmed &&
                now-old.seen<.5 && cost<17 && sceneChange<16 &&
                t.vote.candidate!=-old.vote.confirmed && overlap(t.box,old.box)>.4) continue;
            // Shoulder overlap is common. Only a detection covering the
            // tracked head can displace it during a short detector gap.
            if ((old.vote.confirmed || old.vote.candidate || keepUnknown || o.mode==Everyone) &&
                now-old.seen<.6 && cost<20 && sceneChange<21) {
                CGRect a=CGRectIsEmpty(old.face)?old.box:old.face;
                CGRect b=CGRectIsEmpty(t.face)?t.box:t.face;
                if (overlap(a,b)<.16 &&
                    !CGRectContainsPoint(b,CGPointMake(CGRectGetMidX(a),CGRectGetMidY(a))) &&
                    !CGRectContainsPoint(a,CGPointMake(CGRectGetMidX(b),CGRectGetMidY(b)))) continue;
            }
            // Adjacent people often overlap at the shoulders. Compare
            // centres in units of the smaller box before dropping a track.
            if (old.box.size.height<.3 && t.box.size.height<.3 && sceneChange<16 && cost<18 &&
                fabs(CGRectGetMidX(old.box)-CGRectGetMidX(t.box)) >
                    .62*MIN(old.box.size.width,t.box.size.width) && overlap(old.box,t.box)<.23) continue;
            // Keep a confirmed face through a brief switch to a body-only
            // detection, without assigning its label to the larger box.
            BOOL briefBodyConflict=now-old.seen<.20 && sceneChange<14 && cost<16 &&
                old.vote.confirmed && (t.vote.confirmed ?: t.vote.candidate)==-old.vote.confirmed;
            BOOL fallback = !CGRectIsEmpty(old.face) && CGRectIsEmpty(t.face) &&
                (briefBodyConflict || (!t.vote.confirmed && t.vote.candidate*old.vote.confirmed>=0)) &&
                CGRectContainsPoint(t.box,CGPointMake(CGRectGetMidX(old.face),CGRectGetMidY(old.face)));
            if (!fallback) occupied=YES;
        }
        if (!occupied) { old.misses++; if (skipDetect) old.seen=now; [valid addObject:old]; }
    }
    if (o.mode==Women && !still && previous.count) {
        for (UBTrack *t in valid) {
            if (t.child || !CGRectIsEmpty(t.face) || t.vote.confirmed!=-1) continue;
            for (UBTrack *old in previous) {
                if (!old.child || now-old.seen>.70) continue;
                CGRect ob=CGRectIsEmpty(old.box) ? old.face : old.box;
                if (CGRectIsEmpty(ob)) continue;
                CGPoint oc=CGPointMake(CGRectGetMidX(ob),CGRectGetMidY(ob));
                if (overlap(t.box,ob)>.20 || CGRectContainsPoint(t.box,oc)) {
                    t.child=YES; t.childFirm=old.childFirm; break;
                }
            }
        }
    }
    // A turn in low light can split one track into several short tracks.
    // Keep an independently confirmed face position, never a body-only vote.
    static CGRect dimFace;
    static double dimAt;
    static unsigned dimEpoch;
    BOOL dimVideo=!still && !browser && !o.faces && darkFraction>.50 &&
        (o.mode==Women || o.mode==Men);
    if (!still && (!dimVideo || cut || epoch!=dimEpoch || now<dimAt || now-dimAt>1.55 ||
                   rawSceneChange>18)) dimFace=CGRectZero;
    if (dimVideo) {
        dimEpoch=epoch;
        for (UBTrack *t in valid) {
            if (t.misses) continue;
            if (CGRectIsEmpty(t.face)) {
                if (o.mode==Men && !CGRectIsEmpty(dimFace) && now-dimAt<1.1 &&
                    CGRectContainsPoint(t.box,CGPointMake(CGRectGetMidX(dimFace),CGRectGetMidY(dimFace))) &&
                    difference(&prior,&grid,dimFace)<32 && t.box.size.width<.75)
                    t.vote=(UBVote){0};
                continue;
            }
            if (t.closeFemale && !t.child && t.closeFemaleAt==now &&
                (fabs(t.roll)>.20 || fabs(t.yaw)>.65)) {
                dimFace=t.face; dimAt=now;
            } else if (overlap(t.face,dimFace)>.22) {
                if (t.childFirm || (t.fairHasGender && t.fairFemale<.18)) dimFace=CGRectZero;
                else if (t.fairHasGender && t.fairFemale>.35 && !t.child) {
                    t.vote=(UBVote){.confirmed=-1,.candidate=-1,.count=2};
                    dimFace=t.face;
                }
            }
        }
    }
    // Track a side entrant only while segmentation supports a separate body.
    // The reference is in memory and expires across players and long gaps.
    static UBGrid edgeReference;
    static CGRect edgeBox;
    static unsigned edgeEpoch;
    static double edgeAt;
    if (cut || edgeEpoch!=epoch || now<edgeAt || now-edgeAt>5) edgeBox=CGRectZero;
    BOOL inspectSide=NO, sideGone=NO, strongMale=NO;
    CGRect side=CGRectZero;
    UBTrack *anchorTrack=nil;
    if (!still && !browser && !hot && !o.faces && memoryAllowed && (o.mode==Women || o.mode==Men) &&
        !resolvedPair(valid,skipDetect)) {
        for (UBTrack *t in valid) {
            if ((t.misses && !skipDetect) || t.face.size.width<.09 || t.face.size.width>.35 ||
                fabs(CGRectGetMidX(t.face)-.5)<.13) continue;
            if (!anchorTrack || anchorTrack.face.size.width<t.face.size.width) anchorTrack=t;
        }
        static UBTrack *lastAnchor;
        static unsigned anchorEpoch;
        static double anchorAt;
        static CGRect maleFace;
        static double maleAt;
        if (cut || epoch!=anchorEpoch || now<maleAt || now-maleAt>.8) maleFace=CGRectZero;
        if (cut || epoch!=anchorEpoch || now<anchorAt || now-anchorAt>.45) lastAnchor=nil;
        if (!anchorTrack && lastAnchor && difference(&prior,&grid,lastAnchor.face)<20)
            anchorTrack=lastAnchor;
        else if (anchorTrack && !anchorTrack.misses) {
            lastAnchor=anchorTrack; anchorEpoch=epoch; anchorAt=now;
        }
        if (anchorTrack) {
            CGRect f=anchorTrack.face;
            BOOL right=CGRectGetMidX(f)<.5;
            BOOL otherFace=NO, raised=NO;
            for (UBTrack *t in valid) {
                if (t.face.size.width<=.07 || fabs(CGRectGetMidX(t.face)-CGRectGetMidX(f))<=.26) continue;
                otherFace=YES;
                if (!t.misses && !t.child && separateEdge(t.box,f) &&
                    t.fairHasGender && t.fairFemale>=.80) raised=YES;
            }
            if (!otherFace || raised || (!CGRectIsEmpty(edgeBox) && now-edgeAt<3)) {
                strongMale=anchorTrack.fairHasGender && anchorTrack.fairFemale<.15 &&
                    !anchorTrack.visualFemale && !anchorTrack.closeFemale;
                if (strongMale && !anchorTrack.misses) {
                    maleFace=f; maleAt=now;
                } else if (!CGRectIsEmpty(maleFace) && overlap(f,maleFace)>.45 &&
                           (!anchorTrack.fairHasGender || anchorTrack.fairFemale<.4)) strongMale=YES;
                inspectSide=YES;
                // Prefer a fresh independent person detection on entry.
                // Segmentation is still required on tracking-only frames.
                CGRect b=CGRectZero;
                if (!skipDetect) for (UBTrack *t in valid) {
                    if (t.misses || t.child || !separateEdge(t.box,f) || t.box.size.height<=b.size.height) continue;
                    b=t.box;
                }
                if (CGRectIsEmpty(b)) b=outerFigure(small,f);
                BOOL sameSide=!CGRectIsEmpty(edgeBox) && (CGRectGetMidX(edgeBox)>.5)==right;
                sideGone=sameSide && CGRectIsEmpty(b);
                if (!CGRectIsEmpty(b)) {
                    CGRect patch=CGRectInset(b,.24*b.size.width,.24*b.size.height);
                    BOOL matched=sameSide && overlap(b,edgeBox)>.14 &&
                        difference(&edgeReference,&grid,patch)<36;
                    BOOL upper=sideUpperFemale(image,b);
                    BOOL inset=b.size.height>.30 &&
                        sideUpperFemale(image,CGRectInset(b,.035*b.size.width,0));
                    double clsVal=classify(image,b,NO);
                    double bodyVal=bodyScore(image,CGRectInset(b,.04*b.size.width,0),NO);
                    BOOL female=ubvSideFemale(clsVal,bodyVal,raised,matched,upper,inset);
                    for (UBTrack *t in valid) {
                        if (t.misses || t.child || !CGRectIsEmpty(t.face) || t.box.size.width>.74 ||
                            CGRectIntersectsRect(t.box,f) || overlap(t.box,b)<.30) continue;
                        if (!female) female=t.vote.confirmed<0 || sideUpperFemale(image,t.box);
                    }
                    if (female) {
                        if (!matched || now-edgeAt>.7) { edgeReference=grid; edgeEpoch=epoch; edgeAt=now; edgeBox=b; }
                        side=CGRectIntersection(unit,CGRectInset(b,-.08*b.size.width,-.07*b.size.height));
                        side.origin.y=1-CGRectGetMaxY(side);
                    }
                }
            }
        }
    }
    regionSceneChange=rawSceneChange;
    NSMutableArray *selected=regions(valid,o,now);
    if (still) return selected;
    if (dimVideo && o.mode==Women && !selected.count && !CGRectIsEmpty(dimFace) &&
        rawSceneChange<14 && difference(&prior,&grid,dimFace)<45) {
        CGRect r=portraitRegion(dimFace,valid);
        r.origin.y=1-CGRectGetMaxY(r);
        r=CGRectIntersection(r,videoContent);
        if (!CGRectIsEmpty(r)) [selected addObject:[NSValue valueWithCGRect:r]];
        needsConfirmation=YES;
    }
    // A track may be rebuilt when Vision switches detectors or loses a
    // profile. Re-render a recent single region with CURRENT pixels only.
    // Never bridge a cut, an empty patch or a contrary prediction.
    BOOL fairTinySelected=NO;
    if (selected.count==1 && (o.mode==Women || o.mode==Men)) {
        for (UBTrack *t in valid) {
            if (t.fairRescue && !CGRectIsEmpty(t.face) && t.face.size.width<.20) {
                fairTinySelected=YES;
                break;
            }
        }
    }
    if (selected.count==1 && !fairTinySelected) {
        recent=[selected copy];
        recentTime=now;
    } else if (!selected.count && recent.count && now-recentTime<.55 &&
               regionSceneChange<8 && (o.mode==Women || o.mode==Men)) {
        CGRect patch;
        [recent.firstObject getValue:&patch size:sizeof(patch)];
        patch.origin.y=1-CGRectGetMaxY(patch);
        BOOL clipped=patch.origin.x<.02 || CGRectGetMaxX(patch)>.98 ||
            patch.origin.y<.02 || CGRectGetMaxY(patch)>.98;
        double cost;
        CGPoint d=motionNear(&prior,&grid,patch,pan,&cost);
        BOOL conflict=NO;
        int target=o.mode==Women ? -1 : 1;
        CGPoint center=CGPointMake(CGRectGetMidX(patch),CGRectGetMidY(patch));
        for (UBTrack *t in valid) {
            if (((t.vote.candidate==-target || t.vote.confirmed==-target) ||
                 (o.mode==Women && t.child)) &&
                (CGRectContainsPoint(t.box,center) || overlap(t.box,patch)>.55)) conflict=YES;
        }
        if (!clipped && !conflict && cost<48) {
            patch=CGRectOffset(patch,d.x,d.y);
            patch.origin.y=1-CGRectGetMaxY(patch);
            [selected addObject:[NSValue valueWithCGRect:CGRectIntersection(patch,unit)]];
            recent=[selected copy];
        } else recent=nil;
    } else if (selected.count>1) recent=nil;
    // A single figure can split into a torso and a narrow fragment. Bridge
    // short gaps with current pixels, without refreshing the evidence timer.
    static CGRect soloMask;
    static double soloAt;
    static unsigned soloEpoch;
    static BOOL nearTop;
    BOOL approaching=nearTop && soloMask.size.height>.84 && soloMask.size.width>.48 &&
        soloMask.origin.y<.10 && now-soloAt<.60 && !selected.count &&
        valid.count<=1 && rawSceneChange>2 && rawSceneChange<32 && difference(&prior,&grid,CGRectMake(.4,.42,.2,.16))<24;
    if (browser || o.mode!=Women || o.faces || epoch!=soloEpoch ||
        ((cut || rawSceneChange>24) && !approaching) || now<soloAt || now-soloAt>1.25 || selected.count>1)
        soloMask=CGRectZero;
    soloEpoch=epoch;
    if (!browser && o.mode==Women && !o.faces) {
        CGRect current=CGRectZero;
        if (selected.count==1) [selected.firstObject getValue:&current size:sizeof(current)];
        BOOL fragment=!CGRectIsEmpty(current) && (current.size.width<soloMask.size.width*.67 ||
            current.size.height<soloMask.size.height*.80 || current.origin.y>soloMask.origin.y+.10) &&
            CGRectIntersectsRect(current,soloMask);
        BOOL nearby=NO, conflict=NO;
        for (UBTrack *t in valid) {
            if (t.misses) continue;
            CGRect top=CGRectMake(t.box.origin.x,1-CGRectGetMaxY(t.box),t.box.size.width,t.box.size.height);
            if (!CGRectIntersectsRect(top,soloMask)) continue;
            if (t.face.size.width>=.12 && t.fairHasGender && t.fairFemale<.30) conflict=YES;
            if (t.childFirm && (!t.fairHasGender || t.fairFemale<.95)) conflict=YES;
            if (t.fairHasGender && t.fairFemale>=.95 && t.face.size.width>=.12 &&
                t.vote.confirmed!=1 && overlap(top,soloMask)>.25) nearby=YES;
        }
        // During a fast approach the head may leave the top edge before
        // Vision produces a new body box. Require continuity at the torso.
        if (!conflict && approaching && !CGRectIsEmpty(soloMask)) {
            CGRect expanded=CGRectIntersection(CGRectInset(soloMask,-.12,-.12),unit);
            [selected addObject:[NSValue valueWithCGRect:expanded]];
        }
        if ((nearTop || soloMask.size.width<.60) && !conflict && !selected.count && soloMask.size.height>.45 &&
            now-soloAt<.45 && valid.count<=1 && rawSceneChange>2 && rawSceneChange<18) {
            CGRect torso=CGRectMake(CGRectGetMidX(soloMask)-.08,
                1-CGRectGetMidY(soloMask)-.09,.16,.18);
            if (difference(&prior,&grid,torso)<28) {
                CGRect expanded=CGRectInset(soloMask,-.12,-.22);
                expanded=CGRectIntersection(expanded,unit);
                [selected addObject:[NSValue valueWithCGRect:expanded]];
            }
        }
        if (conflict) soloMask=CGRectZero;
        if (!CGRectIsEmpty(soloMask) && !selected.count && nearby)
            [selected addObject:[NSValue valueWithCGRect:soloMask]];
        else if (!CGRectIsEmpty(soloMask) && fragment && now-soloAt<.35 && rawSceneChange<12)
            selected[0]=[NSValue valueWithCGRect:CGRectUnion(current,soloMask)];
        else if (!CGRectIsEmpty(current) && current.size.height>.40 && valid.count==1 &&
                 !((UBTrack *)valid.firstObject).misses) {
            soloMask=current;
            UBTrack *subject=valid.firstObject;
            nearTop=CGRectGetMaxY(subject.face)>.85 || (CGRectIsEmpty(subject.face) && nearTop && now-soloAt<.35);
            soloAt=now;
        }
        if (selected.count==1 && current.size.height>.40 && current.size.width>.12) {
            CGRect mask;
            [selected.firstObject getValue:&mask size:sizeof(mask)];
            CGFloat pad=MIN(mask.origin.y,.12*mask.size.height);
            mask.origin.y-=pad;
            mask.size.height+=pad;
            selected[0]=[NSValue valueWithCGRect:mask];
        }
    }
    if (inspectSide) {
        CGRect f=anchorTrack.face;
        CGPoint center=CGPointMake(CGRectGetMidX(f),1-CGRectGetMidY(f));
        BOOL right=center.x<.5;
        int label=strongMale ? 1 : anchorTrack.vote.confirmed;
        BOOL opposite=label==(o.mode==Women ? 1 : -1);
        BOOL hasAnchor=NO;
        for (NSInteger i=(NSInteger)selected.count-1;i>=0;i--) {
            CGRect r; [selected[i] getValue:&r size:sizeof(r)];
            BOOL onSide=(CGRectGetMidX(r)>.5)==right;
            if ((opposite && CGRectContainsPoint(r,center)) ||
                (onSide && (sideGone || !CGRectIsEmpty(side)) && !CGRectContainsPoint(r,center)))
                [selected removeObjectAtIndex:i];
            else if (CGRectContainsPoint(r,center)) hasAnchor=YES;
        }
        if (o.mode==Men && label==1 && !hasAnchor && !anchorTrack.child) {
            CGRect body=anchorTrack.box;
            if (body.size.width>.75 || CGRectEqualToRect(body,f)) body=portraitRegion(f,valid);
            body=CGRectIntersection(unit,CGRectInset(body,-.04,-.03));
            body.origin.y=1-CGRectGetMaxY(body);
            [selected addObject:[NSValue valueWithCGRect:body]];
        }
        if (o.mode==Men && !CGRectIsEmpty(side)) {
            for (NSInteger i=selected.count;i>0;i--) {
                CGRect r; [selected[i-1] getValue:&r size:sizeof(r)];
                if (!CGRectContainsPoint(r,center)) continue;
                CGFloat boundary=right ? MAX(CGRectGetMaxX(f),side.origin.x) : MIN(f.origin.x,CGRectGetMaxX(side));
                CGRect limit=right ? CGRectMake(0,0,boundary,1) : CGRectMake(boundary,0,1-boundary,1);
                selected[i-1]=[NSValue valueWithCGRect:CGRectIntersection(r,limit)];
            }
        }
        if (o.mode==Women && !CGRectIsEmpty(side)) [selected addObject:[NSValue valueWithCGRect:side]];
        if (sideGone) { recent=nil; soloMask=CGRectZero; }
        if (rawSceneChange>2 || sideGone || !CGRectIsEmpty(side)) needsConfirmation=YES;
    }
    // Recheck fast motion and transient gaps before the normal playback interval.
    if (!browser && o.mode==Women && !o.faces && !CGRectIsEmpty(soloMask) &&
        (rawSceneChange>10 || (!selected.count && now-soloAt<.45))) needsConfirmation=YES;
    if (!still) priorSceneChange=rawSceneChange;
    prior=grid;
    // Materialize the previous frame lazily only if recovery tracking needs it.
    priorImage=nil;
    if (!still && !browser && !o.faces) {
        lastFrameImage=image;
        lastFrameScale=scale;
    }
    if (!still && !browser && (o.mode==Women || o.mode==Men)) {
        if (selected.count) {
            CGRect u=CGRectZero;
            for (NSValue *v in selected) { CGRect r; [v getValue:&r size:sizeof(r)]; u=CGRectUnion(u,r); }
            lastMask=u; holdMask=YES;
        } else if (!cut && rawSceneChange<10 && !CGRectIsEmpty(lastMask)) {
            BOOL near=NO;
            int want=o.mode==Women ? -1 : 1;
            for (UBTrack *t in valid) {
                if (t.misses || (o.mode==Women && t.child)) continue;
                if (t.vote.confirmed && t.vote.confirmed!=want) continue;
                if (!t.vote.confirmed && t.vote.candidate && t.vote.candidate!=want) continue;
                CGRect top=CGRectMake(t.box.origin.x,1-CGRectGetMaxY(t.box),t.box.size.width,t.box.size.height);
                if (CGRectIntersectsRect(top,lastMask)) { near=YES; break; }
            }
            holdMask=near;
        } else holdMask=NO;
    }
    if (sideGone) holdMask=NO;
    videoTracks = valid;
    return selected;
}

static NSArray *analyzeFrame(CIImage *image, Options o, unsigned epoch, BOOL hot, BOOL still, BOOL browser) {
    return analyzeWithGrid(image,o,epoch,hot,still,browser,(UBFrameInfo){.voiceFemale=NAN});
}

static NSArray *analyze(CIImage *image, Options o, unsigned epoch, BOOL hot, BOOL still) {
    return analyzeFrame(image,o,epoch,hot,still,NO);
}
#if TARGET_OS_OSX
static NSArray *detect(CIImage *image, Options o, unsigned epoch, BOOL hot) {
    return analyze(image,o,epoch,hot,NO);
}
#endif

#import "Timeline.h"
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
    CIImage *effect = o.style==Solid ? [CIImage imageWithColor:[CIColor colorWithRed:.05 green:.05 blue:.05 alpha:1]] :
        o.style==Mosaic ? nil : [[small imageByClampingToExtent] imageByApplyingGaussianBlurWithSigma:14];
    NSMutableArray *tiles = [NSMutableArray new];
    for (NSValue *box in boxes) {
        CGRect r = box.CGRectValue;
        r.origin.y = 1-CGRectGetMaxY(r);
        CGRect crop = CGRectIntegral(VNImageRectForNormalizedRect(r,small.extent.size.width,small.extent.size.height));
        CIImage *tile = effect;
        if (o.style==Mosaic) {
            CGFloat block=MAX(12*scale,MIN(crop.size.width,crop.size.height)/8);
            tile=[[[small imageByCroppingToRect:crop] imageByClampingToExtent] imageByApplyingFilter:@"CIPixellate"
                withInputParameters:@{kCIInputScaleKey:@(block),kCIInputCenterKey:[CIVector vectorWithX:crop.origin.x Y:crop.origin.y]}];
        }
        CGImageRef pic = [ci createCGImage:tile fromRect:crop];
        if (!pic) return @[];
        [tiles addObject:CFBridgingRelease(pic)];
    }
    return tiles;
}

// Main queue only. A close-up can briefly lose both the face and body
// when the subject passes the lens. Never extend the deadline on a miss.
static double closeUntil;
static NSArray *alternate;
static void show(CALayer *layer, CGSize size, NSArray *boxes, UIImage *shape, NSArray *tiles) {
    // A render failure is not a negative detection. Replace the previous
    // overlay and install its successor within one Core Animation transaction.
    static double lastPaint;
    if (boxes.count && !tiles.count && CACurrentMediaTime()-lastPaint<.20) return;
    if (!tiles.count || !layer.superlayer) {
        // Keep the last painted region through a brief detector/classifier
        // gap, but never across an active scene cut or an idle player.
        if (!boxes.count && CACurrentMediaTime()-lastCutTime>.25 && cover.superlayer==layer && layer==active && opt.mode==Women &&
            !alternate.count && CACurrentMediaTime()<closeUntil) return;
        if (!boxes.count && holdMask && cover && cover.superlayer && layer==active &&
            CACurrentMediaTime()-lastPaint<.65 && CACurrentMediaTime()-lastCutTime>.22) return;
        [cover removeFromSuperlayer]; cover=nil;
        return;
    }
    closeUntil=0;
    if (activeRenderer && layer==active && opt.mode==Women && !opt.faces && boxes.count==1) {
        CGRect r=[boxes.firstObject CGRectValue];
        if (r.origin.y<.36 && r.size.height>.52 && r.size.width>.24 && fabs(CGRectGetMidX(r)-.5)<.17)
            closeUntil=CACurrentMediaTime()+.65;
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
        CGRect contents;
        CGRect frame=fittedTile(r,video,cover.bounds,&contents);
        if (CGRectIsEmpty(frame)) continue;
        CALayer *tile = [CALayer layer];
        tile.frame=frame;
        tile.contentsRect=contents;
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

@interface UBController : NSObject
+ (void)capture:(CADisplayLink *)link;
+ (void)tick;
@end

#import "Preview.h"
#import "Pictures.h"

// Only retain normalized boxes on the main queue. A switch can reuse
// the displayed sample buffer without another Vision pass.
static double alternateTime;
static int alternateMode, previewMode;
static unsigned alternateEpoch;

// While the controls are open, prepare both selections from a single
// native video analysis. Never publish a mask until a selection is made.
static double prepareUntil, preparedAt;
static NSArray *preparedBoxes, *preparedTiles;
static CGSize preparedSize;
static void presentPrepared(int mode) {
    if (!active || !preparedBoxes || (mode!=Women && mode!=Men) ||
        CACurrentMediaTime()-preparedAt>.20) return;
    show(active,preparedSize,preparedBoxes[mode-Women],nil,preparedTiles[mode-Women]);
}
static void discardPrepared(void) {
    preparedBoxes=nil;
    preparedTiles=nil;
    preparedAt=0;
}

// Compare sparse luma samples from the displayed and submitted buffers.
// No image conversion on the UI thread. Unsupported layouts use Vision.
static BOOL displayedCut(CVPixelBufferRef a,CVPixelBufferRef b) {
    if (!a || !b || a==b) return NO;
    OSType fmt=CVPixelBufferGetPixelFormatType(a);
    if ((fmt!=kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange &&
         fmt!=kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) ||
        CVPixelBufferGetPixelFormatType(b)!=fmt) return NO;
    size_t w=CVPixelBufferGetWidth(a),h=CVPixelBufferGetHeight(a);
    if (w!=CVPixelBufferGetWidth(b) || h!=CVPixelBufferGetHeight(b)) return YES;
    UBLuma first=sampleLuma(a), second=sampleLuma(b);
    if (!first.valid || !second.valid) return NO;
    int changed=0, total=lumaDistance(first,second,&changed);
    return changed>155 && total>256*44;
}

static void submit(CALayer *layer, CVPixelBufferRef buffer, NSData *jpeg) {
    double now = CACurrentMediaTime();
    if ((!buffer && !jpeg) || layer != active || now < due || atomic_exchange(&busy,true)) return;
    unsigned epoch = generation;
    if (buffer) CVPixelBufferRetain(buffer);
    // Capture callbacks already run on the main queue.
    Options o = opt;
    BOOL preparing=o.mode==Off && buffer && !jpeg;
    if (preparing) o.mode=Women;
    BOOL useDOM = jpeg && !fullscreen;
    if (useDOM && previewMode) o.mode=previewMode;
    BOOL hot = NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateCritical;
    CMTimebaseRef clock=buffer ? activeRenderer.timebase : NULL;
    double voice=clock ? UBVoiceForFrame(clock,CMTimeGetSeconds(CMTimebaseGetTime(clock))) : NAN;
    // Keep the main detector responsive even when extra passes are limited.
    due = 0;
    lastFrame = now;
    dispatch_async(worker, ^{ @autoreleasepool {
        os_signpost_interval_begin(logHandle,OS_SIGNPOST_ID_EXCLUSIVE,"Vision");
        if (!ci) ci = [CIContext contextWithOptions:@{kCIContextCacheIntermediates:@NO}];
        CIImage *image = jpeg ? [CIImage imageWithData:jpeg] : [CIImage imageWithCVPixelBuffer:buffer];
        if (!image || CGRectIsEmpty(image.extent)) {
            if (buffer) CVPixelBufferRelease(buffer);
            os_signpost_interval_end(logHandle,OS_SIGNPOST_ID_EXCLUSIVE,"Vision");
            due=CACurrentMediaTime()+.20;
            busy=false; return;
        }
        CGSize size = image.extent.size;
        NSArray *boxes=analyzeWithGrid(image,o,epoch,hot,NO,jpeg!=nil,(UBFrameInfo){.voiceFemale=voice});
        Options other=o;
        other.mode=o.mode==Women ? Men : Women;
        NSArray *nextBoxes=(o.mode==Men || o.mode==Women) ? regions(videoTracks,other,now) : nil;
        BOOL retrySoon=needsConfirmation && !hot;
        BOOL refine = !preparing && !useDOM && o.silhouette && !hot && !o.faces && boxes.count;
        NSArray *tiles = useDOM ? nil : render(image,boxes,o);
        NSArray *otherTiles=preparing ? render(image,nextBoxes,other) : nil;
        BOOL emptyScene = boxes.count==0 && nextBoxes.count==0 && videoTracks.count==0;
        // New silhouettes start with the body rectangle. Refine in place
        // once Vision has the instance mask, without holding up first paint.
        if (refine && tiles.count) dispatch_async(dispatch_get_main_queue(), ^{
            if (epoch==generation && opt.mode==o.mode && layer==active && !cover && CACurrentMediaTime()-now<.9)
                show(layer,size,boxes,nil,tiles);
        });
        UIImage *shape=refine ? silhouette(image,boxes) : nil;
        if (buffer) CVPixelBufferRelease(buffer);
        os_signpost_interval_end(logHandle,OS_SIGNPOST_ID_EXCLUSIVE,"Vision");
        dispatch_async(dispatch_get_main_queue(), ^{
            if (preparing) {
                if (epoch==generation && layer==active && CACurrentMediaTime()-now<.20) {
                    preparedAt=now; preparedSize=size;
                    preparedBoxes=@[boxes,nextBoxes]; preparedTiles=@[tiles,otherTiles];
                    presentPrepared(opt.mode ?: previewMode);
                    if (opt.mode) discardPrepared();
                }
                due=MAX(CACurrentMediaTime(),now+.085);
                busy=false;
                return;
            }
            if (epoch == generation && (useDOM && previewMode ? previewMode : opt.mode)==o.mode && layer == active && CACurrentMediaTime()-now < .9)
            {
                alternate=nextBoxes; alternateTime=now; alternateMode=other.mode; alternateEpoch=epoch;
                retryFrame=retrySoon;
                if (useDOM) paintWeb(@"video",videoID,boxes,0,0);
                else show(layer,size,boxes,shape,tiles);
            }
            // A displayed cut invalidated this analysis. Do not throttle the replacement frame.
            if (epoch!=generation) { due=0; busy=false; return; }
            double interval=retrySoon ? .04 :
                NSProcessInfo.processInfo.thermalState>=NSProcessInfoThermalStateSerious ? .30 :
                (boxes.count || nextBoxes.count) ? .14 : emptyScene ? .25 : .20;
            due=MAX(CACurrentMediaTime(),now+interval);
            busy = false;
        });
    }});
}

static void resetVideo(void) {
    discardPrepared();
    closeUntil=0;
    generation++; previewMode=Off; due = 0; lastFrame=0;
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
    "const s=Math.min(1,640/Math.max(v.videoWidth,v.videoHeight)),w=Math.round(v.videoWidth*s),h=Math.round(v.videoHeight*s);"
    "if(c.width!==w||c.height!==h){c.width=w;c.height=h}"
    "const ctx=c.getContext('2d');ctx.drawImage(v,0,0,w,h);"
    "globalThis.ubMedia?.checkScene(c);"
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
    UBVoiceSetActive(opt.mode==Women || opt.mode==Men || previewMode==Women || previewMode==Men);
}
// UIKit fades the standard indicator as soon as scrolling stops.
@interface UBHelpTextView : UITextView
@end
@implementation UBHelpTextView {
    UIView *_rail;
    UIView *_thumb;
}
- (instancetype)initWithFrame:(CGRect)frame textContainer:(NSTextContainer *)container {
    if ((self=[super initWithFrame:frame textContainer:container])) {
        self.showsVerticalScrollIndicator=NO;
        self.contentInsetAdjustmentBehavior=UIScrollViewContentInsetAdjustmentNever;
        self.textContainerInset=UIEdgeInsetsMake(8,0,8,12);
        _rail=[[UIView alloc] init];
        _rail.userInteractionEnabled=NO;
        _rail.backgroundColor=[UIColor colorWithWhite:1 alpha:.18];
        _rail.layer.cornerRadius=2;
        _thumb=[[UIView alloc] init];
        _thumb.backgroundColor=[UIColor colorWithWhite:1 alpha:.85];
        _thumb.layer.cornerRadius=2;
        [_rail addSubview:_thumb];
        [self addSubview:_rail];
    }
    return self;
}
- (void)layoutSubviews {
    [super layoutSubviews];
    CGRect view=self.bounds;
    CGFloat range=self.contentSize.height-view.size.height;
    _rail.hidden=range<=0;
    if (range<=0 || !_rail) return;
    CGFloat length=view.size.height-12;
    CGFloat height=MIN(length,MAX(24,round(length*view.size.height/self.contentSize.height)));
    CGFloat progress=MIN(1,MAX(0,self.contentOffset.y/range));
    _rail.frame=CGRectMake(CGRectGetMaxX(view)-6,view.origin.y+6,4,length);
    _thumb.frame=CGRectMake(0,round(progress*(length-height)),4,height);
}
@end

static void showHelp(void) {
    if (!panel) return;
    UIView *sheet=[[UIView alloc] initWithFrame:panel.bounds];
    sheet.backgroundColor=[UIColor colorWithWhite:.08 alpha:1];
    sheet.layer.cornerRadius=22;
    UILabel *title=[[UILabel alloc] initWithFrame:CGRectMake(16,12,276,30)];
    title.text=@"Справка по фильтрам";
    title.textColor=UIColor.whiteColor;
    title.font=[UIFont boldSystemFontOfSize:18];
    [sheet addSubview:title];
    UITextView *details=[[UBHelpTextView alloc] initWithFrame:CGRectMake(12,48,284,sheet.bounds.size.height-104) textContainer:nil];
    details.editable=NO;
    details.selectable=NO;
    details.backgroundColor=UIColor.clearColor;
    details.textColor=UIColor.whiteColor;
    details.font=[UIFont systemFontOfSize:15];
    details.text=@"Удаление музыки — включает или выключает подавление фоновой музыки.\n\n"
        @"Выкл. — отключает размытие.\nЖенщин — закрывает женщин.\nМужчин — закрывает мужчин.\nВсех — закрывает всех обнаруженных людей.\n\n"
        @"Тело — закрывает фигуру целиком.\nЛицо — закрывает лицо.\nСилуэт — старается закрыть контур фигуры.\n\n"
        @"Заливка — тёмная непрозрачная маска.\nМозаика — крупные пиксели.\nРазмытие — сглаживает детали, чтобы лицо или фигуру было трудно различить.\n\n"
        @"Размывать при сомнении — добавляет людей с неопределённой категорией.\nЗакрыть — скрывает меню.\nСправка — открывает это описание.\n\nФильтры могут ошибаться.";
    [sheet addSubview:details];
    UIButton *back=[UIButton buttonWithType:UIButtonTypeCustom];
    back.frame=CGRectMake(16,sheet.bounds.size.height-54,276,44);
    back.layer.cornerRadius=12;
    back.backgroundColor=[UIColor colorWithWhite:.22 alpha:1];
    [back setTitle:@"Назад" forState:UIControlStateNormal];
    __weak UIView *weakSheet=sheet;
    [back addAction:[UIAction actionWithHandler:^(UIAction *a){ [weakSheet removeFromSuperview]; }] forControlEvents:UIControlEventTouchUpInside];
    [sheet addSubview:back];
    [panel addSubview:sheet];
}
static void togglePanel(void) {
    if (panel) {
        previewMode=Off; prepareUntil=0;
        [panel removeFromSuperview]; panel=nil;
        if (!opt.mode && activeRenderer) resetVideo();
        return;
    }
    UIWindow *w = button.window;
    CGFloat height=music?372:322;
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
    NSArray *rows = @[@[@"Выкл.",@"Женщин",@"Мужчин"],@[@"Всех"],@[@"Тело",@"Лицо",@"Силуэт"],@[@"Заливка",@"Мозаика",@"Размытие"],@[@"Размывать при сомнении",@"Справка"]];
    int current[] = {opt.mode,opt.mode-3,opt.faces?1:opt.silhouette?2:0,opt.style,opt.uncertain?0:-1};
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
            if (opt.mode==Off && i==0 && (j==Women || j==Men)) {
                [b addAction:[UIAction actionWithHandler:^(UIAction *action){
                    if (opt.mode || !panel) return;
                    previewMode=j;
                    prepareUntil=CACurrentMediaTime()+.5;
                    [UBController tick];
                    presentPrepared(j);
                }] forControlEvents:UIControlEventTouchDown];
                [b addAction:[UIAction actionWithHandler:^(UIAction *action){
                    if (!opt.mode) {
                        previewMode=Off;
                        [cover removeFromSuperlayer]; cover=nil;
                    }
                }] forControlEvents:UIControlEventTouchUpOutside|UIControlEventTouchCancel];
            }
            // WebKit commits DOM masks asynchronously. Start the new
            // video selection on touch-down, then commit on release.
            if (web && !fullscreen && i==0 && j!=opt.mode && (j==Women || j==Men) &&
                (opt.mode==Women || opt.mode==Men)) {
                int original=opt.mode;
                [b addAction:[UIAction actionWithHandler:^(UIAction *action){
                    if (web && !fullscreen && opt.mode==original) {
                        previewMode=j;
                        if (alternateEpoch==generation && alternateMode==j &&
                            CACurrentMediaTime()-alternateTime<.25)
                            paintWeb(@"video",videoID,alternate,0,0);
                    }
                }] forControlEvents:UIControlEventTouchDown];
                [b addAction:[UIAction actionWithHandler:^(UIAction *action){
                    previewMode=Off;
                    due=0;
                }] forControlEvents:UIControlEventTouchUpOutside|UIControlEventTouchCancel];
            }
            [b addAction:[UIAction actionWithHandler:^(UIAction *action){
                if (i==4 && j) { showHelp(); return; }
                int before=opt.mode;
                if (i<2) opt.mode=i*3+j;
                togglePanel();
                if (i==2) { opt.faces=j==1; opt.silhouette=j==2; }
                if (i==3) opt.style=j;
                if (i==4) opt.uncertain=!opt.uncertain;
                if (before==Off && activeRenderer && active && (opt.mode==Women || opt.mode==Men)) {
                    presentPrepared(opt.mode);
                    discardPrepared();
                    due=0; retryFrame=YES;
                } else if (i==0 && active && (before==Women || before==Men) && (opt.mode==Women || opt.mode==Men)) {
                    if (before!=opt.mode) {
                        clearPhotos();
                        due=0; retryFrame=YES;
                        BOOL fresh=alternateEpoch==generation && alternateMode==opt.mode &&
                            CACurrentMediaTime()-alternateTime<.25;
                        if (web && !fullscreen) {
                            if (fresh) paintWeb(@"video",videoID,alternate,0,0);
                        }
                        else if (fresh && alternate.count && lastBuffer) {
                            CIImage *sample=[CIImage imageWithCVPixelBuffer:lastBuffer];
                            show(active,sample.extent.size,alternate,nil,render(sample,alternate,opt));
                        } else { [cover removeFromSuperlayer]; cover=nil; }
                        alternate=nil;
                        [UBController capture:frameLink];
                    }
                } else reset();
                [NSUserDefaults.standardUserDefaults setObject:@[@(opt.mode),@(Strong),@(opt.faces),@(opt.uncertain),@(opt.silhouette)] forKey:@"UniversalBlur.v1"];
                [NSUserDefaults.standardUserDefaults setInteger:opt.style forKey:@"UniversalBlur.maskStyle"];
                refresh();
                frameLink.paused=!opt.mode;
                if (opt.mode) {
                    [UBController tick];
                    if (before==Off) [UBController capture:frameLink];
                }
                if (i>=2) togglePanel();
            }] forControlEvents:UIControlEventTouchUpInside];
            [panel addSubview:b];
        }
    }
    UIButton *close=[UIButton buttonWithType:UIButtonTypeCustom];
    close.frame=CGRectMake(16,263+(music?50:0),276,44);
    close.layer.cornerRadius=12;
    close.backgroundColor=[UIColor colorWithWhite:.22 alpha:1];
    close.titleLabel.font=[UIFont systemFontOfSize:15 weight:UIFontWeightMedium];
    [close setTitle:@"Закрыть" forState:UIControlStateNormal];
    [close addAction:[UIAction actionWithHandler:^(UIAction *action){ togglePanel(); }] forControlEvents:UIControlEventTouchUpInside];
    [panel addSubview:close];
    [w addSubview:panel];
    if (!opt.mode) {
        prepareUntil=CACurrentMediaTime()+1.5;
        [UBController tick];
    }
}
@implementation UBController
+ (void)drag:(UIPanGestureRecognizer *)pan {
    CGPoint d = [pan translationInView:button.window];
    button.center = CGPointMake(button.center.x+d.x,button.center.y+d.y);
    [pan setTranslation:CGPointZero inView:button.window];
}
+ (void)capture:(CADisplayLink *)link {
    if (!active || !opt.mode ||
        UIApplication.sharedApplication.applicationState!=UIApplicationStateActive) return;
    if (activeRenderer && previewTick()) return;
    if (CACurrentMediaTime()<due) return;
    if (busy) {
        if (activeRenderer && lastBuffer && cover && CACurrentMediaTime()-lastFrame>.045) {
            CVPixelBufferRef current=[activeRenderer copyDisplayedPixelBuffer];
            if (displayedCut(lastBuffer,current)) {
                generation++;
                alternate=nil;
                if (opt.mode!=Women || CACurrentMediaTime()>=closeUntil) {
                    [cover removeFromSuperlayer]; cover=nil;
                }
                retryFrame=YES;
            }
            if (current) CVPixelBufferRelease(current);
        }
        return;
    }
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
    if (!opt.mode && (!panel || browser || full || CACurrentMediaTime()>=prepareUntil)) {
        if (active && !previewMode) resetVideo();
        return;
    }
    CALayer *layer = nil; CGFloat area = 4096;
    findVideo(w.layer,w,&layer,&area);
    if (!opt.mode) {
        if (![layer isKindOfClass:AVSampleBufferDisplayLayer.class]) {
            if (active) resetVideo();
            return;
        }
        if (active!=layer) {
            resetVideo();
            active=layer;
            activeRenderer=((AVSampleBufferDisplayLayer *)layer).sampleBufferRenderer;
        }
        if (!busy && CACurrentMediaTime()>=due) {
            CVPixelBufferRef frame=[activeRenderer copyDisplayedPixelBuffer];
            if (frame) { submit(layer,frame,nil); CVPixelBufferRelease(frame); }
        }
        return;
    }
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
        UBVoiceInstall();
        installPreview();

        names = @[@"Выкл.",@"Женщин",@"Мужчин",@"Всех",@"Только неопределённых"];
        NSArray *a = [NSUserDefaults.standardUserDefaults arrayForKey:@"UniversalBlur.v1"];
        opt = (Options){Off,Strong};
        if (a.count==5 && [a[0] unsignedIntegerValue]<5 && [a[1] unsignedIntegerValue]<3)
            opt=(Options){[a[0] intValue]==Unknown ? Off : [a[0] intValue],Strong,[a[2] boolValue],[a[3] boolValue],[a[4] boolValue]};
        NSNumber *style=[NSUserDefaults.standardUserDefaults objectForKey:@"UniversalBlur.maskStyle"];
        if (style && style.unsignedIntegerValue<=Strong) opt.style=style.intValue;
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
