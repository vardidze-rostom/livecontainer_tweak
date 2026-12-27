#pragma once
typedef struct { uint8_t pixels[256]; BOOL valid; } UBLuma;

// Read the same 16x16 locations in decoded and displayed frames, without
// retaining full-resolution video buffers or converting them on the UI thread.
static UBLuma sampleLuma(CVPixelBufferRef frame) {
    UBLuma result={0};
    if (!frame) return result;
    OSType fmt=CVPixelBufferGetPixelFormatType(frame);
    if (fmt!=kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange &&
        fmt!=kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) return result;
    if (CVPixelBufferLockBaseAddress(frame,kCVPixelBufferLock_ReadOnly)) return result;
    const uint8_t *p=CVPixelBufferGetBaseAddressOfPlane(frame,0);
    size_t stride=CVPixelBufferGetBytesPerRowOfPlane(frame,0);
    size_t w=CVPixelBufferGetWidthOfPlane(frame,0), h=CVPixelBufferGetHeightOfPlane(frame,0);
    if (p && w && h) {
        for (int j=0;j<16;j++) for (int i=0;i<16;i++)
            result.pixels[j*16+i]=p[h*(2*j+1)/32*stride+w*(2*i+1)/32];
        result.valid=YES;
    }
    CVPixelBufferUnlockBaseAddress(frame,kCVPixelBufferLock_ReadOnly);
    return result;
}

static int lumaDistance(UBLuma a,UBLuma b,int *changed) {
    int total=0, count=0;
    for (int i=0;i<256;i++) {
        int d=abs(a.pixels[i]-b.pixels[i]);
        total+=d; count+=d>32;
    }
    *changed=count;
    return total;
}

@interface UBPrediction : NSObject
@property double pts;
@property CGSize size;
@property(nonatomic,strong) NSArray *boxes, *tiles;
@property UBPalette scene, subject;
@property CGRect portrait;
@property double confirmedAt;
@property NSUInteger shot;
@property double cutAt, leadIn;
@property BOOL weakGroupFace;
@property CGRect body;
@property UBPalette torso;
@property double bodyAt;
@property CGRect pairedWoman, pairedMan;
@property double pairedAt;
@property BOOL bothSeen;
@property(nonatomic,strong) UBPrediction *pendingPair;
@property CGRect entryFace, entryBody;
@property BOOL entryConfirmed;
@property(nonatomic,strong) UBPrediction *pendingEntry;
@property(nonatomic,strong) NSArray<NSValue *> *otherFaces;
@property(nonatomic,strong) UBPrediction *pendingBody;
@end
@implementation UBPrediction
@end

// Coordinates in the analysis grid are bottom-up. Keep an independent
// reference to the last confirmed portrait, never to the recovered pixels.
static void checkPortrait(UBPrediction *r,UBPrediction *previous,const UBGrid *grid,
                          NSArray<UBTrack *> *people,int mode) {
    CGRect unit=CGRectMake(0,0,1,1);
    UBPalette scene=palette(grid,unit,NO), last=previous.scene;
    r.scene=scene;
    BOOL continuous=previous && r.cutAt<=previous.pts && r.pts>previous.pts && r.pts-previous.pts<=.36 &&
        CGSizeEqualToSize(r.size,previous.size) && similarity(&scene,&last)>.76;
    r.shot=previous.shot+!continuous;
    if (mode!=Women) return;
    if (r.boxes.count==1) {
        CGRect box=[r.boxes.firstObject CGRectValue];
        box.origin.y=1-CGRectGetMaxY(box);
        for (UBTrack *t in people) {
            if (t.child || t.misses || t.vote.confirmed!=-1 || CGRectIsEmpty(t.face) ||
                !t.fairHasGender || !CGRectContainsRect(box,t.face)) continue;
            if (continuous && !previous.boxes.count && people.count>=3 &&
                t.face.size.width<.14 && t.fairFemale<.60)
                r.weakGroupFace=YES;
            if (t.face.size.width<.18 || t.fairFemale<.80) continue;
            r.weakGroupFace=NO;
            r.portrait=box;
            r.confirmedAt=r.pts;
            r.subject=palette(grid,box,NO);
            return;
        }
    }
    if (!continuous || CGRectIsEmpty(previous.portrait) || r.pts-previous.confirmedAt>1.05 ||
        r.boxes.count>1) return;
    CGRect box=previous.portrait;
    if (r.boxes.count) {
        CGRect current=[r.boxes.firstObject CGRectValue];
        current.origin.y=1-CGRectGetMaxY(current);
        if (overlap(current,box)<.25) return;
    }
    BOOL bodyFound=NO;
    CGFloat left=0,right=1;
    for (UBTrack *t in people) {
        if (t.misses || !CGRectIntersectsRect(previous.portrait,t.box)) continue;
        if (t.child || t.vote.confirmed==1 || t.vote.candidate==1) {
            if (CGRectGetMaxX(t.box)<CGRectGetMidX(previous.portrait)) left=MAX(left,CGRectGetMaxX(t.box));
            else if (t.box.origin.x>CGRectGetMidX(previous.portrait)) right=MIN(right,t.box.origin.x);
            else return;
            continue;
        }
        if (!CGRectIsEmpty(t.face) && (t.fairHasGender ? t.fairFemale<.25 : t.vote.confirmed!=-1)) return;
        if (CGRectIsEmpty(t.face) && overlap(previous.portrait,t.box)>.38 && t.box.size.width>=.4) {
            if (bodyFound) return;
            bodyFound=YES;
            box.size.width=MIN(box.size.width,t.box.size.width+.12);
            box.origin.x=MAX(0,MIN(1-box.size.width,CGRectGetMidX(t.box)-box.size.width/2));
        }
    }
    CGRect tracked=box;
    box=CGRectIntersection(box,CGRectMake(left,0,right-left,1));
    if (CGRectIsEmpty(box)) return;
    UBPalette sample=palette(grid,box,NO), anchor=previous.subject;
    if (similarity(&sample,&anchor)<.58) return;
    r.subject=anchor;
    r.portrait=tracked;
    r.confirmedAt=previous.confirmedAt;
    if (!r.boxes.count) {
        box.origin.y=1-CGRectGetMaxY(box);
        r.boxes=@[[NSValue valueWithCGRect:box]];
    }
}

// Only suppress an isolated, weak group detection when both neighbouring
// samples in this shot are already available. No delay on live playback.
static void checkIsolatedFace(UBPrediction *previous, UBPrediction *next) {
    if (previous.weakGroupFace && previous.shot==next.shot && !next.boxes.count) {
        previous.boxes=@[];
        previous.tiles=@[];
    }
}

static BOOL sameFacePosition(CGRect a,CGRect b) {
    CGFloat w=MAX(a.size.width,b.size.width), h=MAX(a.size.height,b.size.height);
    return MIN(a.size.width,b.size.width)>=.55*w && MIN(a.size.height,b.size.height)>=.55*h &&
        fabs(CGRectGetMidX(a)-CGRectGetMidX(b))<w &&
        fabs(CGRectGetMidY(a)-CGRectGetMidY(b))<h*.75;
}

// A fast turn can reset the tracker even though both faces are still
// visible. Check both positions and their independent face estimates.
// Rebuild only this sample, without teaching the tracker its own recovery.
static NSArray<UBTrack *> *checkPair(UBPrediction *r,UBPrediction *previous,
                                      NSArray<UBTrack *> *people,CIImage *image,Options o) {
    if (people.count<2 || people.count>3 || o.uncertain) return people;
    UBTrack *a=nil,*b=nil,*body=nil;
    for (UBTrack *t in people) {
        if (t.child || t.childFirm) return people;
        if (CGRectIsEmpty(t.face)) {
            if (body) return people;
            body=t;
        } else if (!a) a=t;
        else if (!b) b=t;
        else return people;
    }
    if (!b || CGRectIntersectsRect(a.face,b.face)) return people;
    if (b.vote.confirmed==-1) { UBTrack *tmp=a; a=b; b=tmp; }
    // At entry or after occlusion a small face may have just one vote.
    // Require two independent estimates of each face. After a gap, also
    // check the two locations against the preceding pair.
    UBPrediction *gap=previous.pendingPair;
    BOOL reappeared=gap && previous.shot==r.shot && r.pts-gap.pairedAt<=.90 &&
        sameFacePosition(gap.pairedWoman,a.face) && sameFacePosition(gap.pairedMan,b.face);
    if ((reappeared || (!previous && o.mode==Men)) && !body && !a.misses && !b.misses &&
        a.vote.confirmed==-1 && a.fairHasGender && a.fairFemale>=.90 &&
        !b.vote.confirmed && b.vote.candidate==1 && b.face.size.width>=.08) {
        double estimate=b.fairHasGender ? b.fairFemale : NAN;
        if (!isfinite(estimate) && image) fairFace(image,b.face,1.2,NO,NULL,&estimate);
        if (estimate<=.10) {
            UBTrack *man=[UBTrack new]; man.face=b.face; man.box=b.box;
            man.vote=(UBVote){.confirmed=1}; man.fairHasGender=YES; man.fairFemale=estimate;
            NSArray *pair=@[a,man];
            NSArray *boxes=regions(pair,o,0);
            if (boxes.count==1) {
                r.boxes=boxes;
                people=pair;
                b=man;
            }
        }
    }
    if (!a.misses && b.misses<=3 && a.vote.confirmed==-1 && b.vote.confirmed==1 &&
        a.fairHasGender && a.fairFemale>=.80 && b.fairHasGender && b.fairFemale<=.20) {
        r.pairedWoman=a.face; r.pairedMan=b.face; r.pairedAt=r.pts;
        r.bothSeen=!b.misses;
        return people;
    }
    if (a.misses || b.misses || CGRectIsEmpty(previous.pairedWoman) || r.shot!=previous.shot ||
        r.pts<=previous.pts || r.pts-previous.pairedAt>1.05) return people;
    BOOL left=CGRectGetMidX(previous.pairedWoman)<CGRectGetMidX(previous.pairedMan);
    if ((CGRectGetMidX(a.face)<CGRectGetMidX(b.face))!=left) { UBTrack *tmp=a; a=b; b=tmp; }
    if (!sameFacePosition(a.face,previous.pairedWoman) || !sameFacePosition(b.face,previous.pairedMan) ||
        !b.fairHasGender || b.fairFemale>.20 || b.vote.confirmed==-1 ||
        (b.vote.confirmed!=1 && b.vote.candidate!=1)) return people;
    if (body) {
        if (!CGRectContainsPoint(body.box,CGPointMake(CGRectGetMidX(a.face),CGRectGetMidY(a.face))) ||
            CGRectIntersectsRect(body.box,b.face)) return people;
        // A body-only box may duplicate the entire current detection.
        // A third confirmed person must keep their own mask.
        BOOL split=body.vote.confirmed==-1 && CGRectEqualToRect(a.box,a.face) &&
            CGRectContainsRect(body.box,a.face) &&
            CGRectGetMidY(a.face)>CGRectGetMidY(body.box);
        if (body.vote.confirmed && !split && overlap(body.box,a.box)<.75) return people;
    }
    double female=a.fairHasGender ? a.fairFemale : NAN;
    if (!isfinite(female) && image) fairFace(image,a.face,1.2,NO,NULL,&female);
    if (female>=.70 && female<.90 && !a.vote.confirmed && !a.vote.candidate && image) {
        double wider=NAN;
        double age=fairFace(image,a.face,1.65,NO,NULL,&wider);
        if (age<.45 && wider>=.90) female=wider;
    }
    if (!isfinite(female) || female<.90) return people;
    UBTrack *woman=[UBTrack new], *man=[UBTrack new];
    woman.face=a.face; woman.box=body ? body.box : a.box;
    man.face=b.face; man.box=b.box;
    woman.vote=(UBVote){.confirmed=-1};
    man.vote=(UBVote){.confirmed=1};
    NSArray *pair=@[woman,man];
    NSArray *boxes=regions(pair,o,0);
    if (boxes.count!=1) return people;
    r.pairedWoman=a.face; r.pairedMan=b.face; r.pairedAt=previous.pairedAt;
    r.bothSeen=YES;
    r.boxes=boxes;
    return pair;
}

// A foreground box may include a smaller person who is still visible.
// Prepare separate regions using the last measured neighbour, but keep the
// original result until the missing face is seen again on the same side.
static void preparePairGap(UBPrediction *r,UBPrediction *previous,
                           NSArray<UBTrack *> *people,Options o) {
    if (people.count!=1 || o.uncertain || !previous || previous.shot!=r.shot ||
        previous.pts>=r.pts || r.pts-previous.pts>.35) return;
    UBPrediction *prior=previous.pendingPair ?: previous;
    if (!previous.pendingPair && !previous.bothSeen) return;
    double start=previous.pendingPair ? prior.pairedAt : previous.pts;
    if (r.pts-start>.90) return;
    UBTrack *t=people.firstObject;
    if (!t.vote.confirmed || t.misses || t.child || !t.fairHasGender ||
        CGRectIsEmpty(t.face)) return;
    BOOL woman=t.vote.confirmed==-1;
    CGRect old=woman ? prior.pairedWoman : prior.pairedMan;
    CGRect missing=woman ? prior.pairedMan : prior.pairedWoman;
    if ((woman ? t.fairFemale<.80 : t.fairFemale>.20) || !sameFacePosition(old,t.face) ||
        CGRectIntersectsRect(t.face,missing) ||
        (CGRectGetMidX(t.face)<CGRectGetMidX(missing))!=(CGRectGetMidX(old)<CGRectGetMidX(missing))) return;
    UBTrack *other=[UBTrack new];
    other.face=other.box=missing;
    other.vote=(UBVote){.confirmed=-t.vote.confirmed};
    NSArray *boxes=regions(@[t,other],o,0);
    if (boxes.count!=1) return;
    UBPrediction *p=[UBPrediction new];
    p.pairedWoman=woman ? t.face : missing;
    p.pairedMan=woman ? missing : t.face;
    p.pairedAt=start;
    p.boxes=boxes;
    r.pendingPair=p;
}

static void closePairGap(NSArray<UBPrediction *> *results,UBPrediction *next,double position,int mode) {
    if (!next.bothSeen || next.pairedAt!=next.pts) return;
    UBPrediction *last=next;
    for (UBPrediction *r in results.reverseObjectEnumerator) {
        UBPrediction *p=r.pendingPair;
        if (!p || p.tiles.count!=1 || r.shot!=next.shot || r.pts<=position ||
            next.pts-p.pairedAt>.90 || !sameFacePosition(p.pairedWoman,last.pairedWoman) ||
            !sameFacePosition(p.pairedMan,last.pairedMan) ||
            (CGRectGetMidX(p.pairedWoman)<CGRectGetMidX(p.pairedMan))!=
            (CGRectGetMidX(last.pairedWoman)<CGRectGetMidX(last.pairedMan))) break;
        r.boxes=p.boxes; r.tiles=p.tiles;
        CGRect f=mode==Women ? p.pairedMan : p.pairedWoman;
        f.origin.y=1-CGRectGetMaxY(f);
        r.otherFaces=@[[NSValue valueWithCGRect:f]];
        r.pendingPair=nil;
        last=p;
    }
}

// A cropped face can give the opposite answer to the first complete view.
// Only prepare the actual incoming body. A second visible person vetoes it.
static void prepareEntry(UBPrediction *r,NSArray<UBTrack *> *people,Options o) {
    UBTrack *subject=nil;
    for (UBTrack *t in people) {
        if (t.misses && CGRectIsEmpty(t.face)) continue;
        if (subject || t.misses || t.childFirm || t.face.size.width<.08 ||
            t.box.size.height<.35 || CGRectEqualToRect(t.box,t.face)) return;
        subject=t;
    }
    if (!subject || !subject.fairHasGender) return;
    CGRect unit=CGRectMake(0,0,1,1), f=subject.face;
    r.entryFace=f;
    r.entryBody=CGRectIntersection(unit,subject.box);
    if (CGRectContainsRect(unit,CGRectInset(f,-.1*f.size.width,-.1*f.size.height))) {
        r.entryConfirmed=!subject.child && subject.vote.confirmed==-1 && subject.fairFemale>=.90;
        return;
    }
    if ((o.mode==Women && r.boxes.count) || (o.mode==Men && r.boxes.count!=1)) return;
    CGRect box=CGRectIntersection(unit,CGRectUnion(r.entryBody,CGRectInset(f,-.24*f.size.width,-.45*f.size.height)));
    if (CGRectIsEmpty(box) || box.size.width>.91 || box.size.width*box.size.height>.87) return;
    box.origin.y=1-CGRectGetMaxY(box);
    if (o.mode==Men && !CGRectContainsPoint([r.boxes.firstObject CGRectValue],
                                            CGPointMake(CGRectGetMidX(f),1-CGRectGetMidY(f)))) return;
    UBPrediction *pending=[UBPrediction new];
    pending.boxes=o.mode==Women ? @[[NSValue valueWithCGRect:box]] : @[];
    pending.tiles=@[];
    r.pendingEntry=pending;
}

static void confirmEntry(NSArray<UBPrediction *> *results,UBPrediction *next,double position) {
    if (!next.entryConfirmed) return;
    UBPrediction *last=next;
    for (UBPrediction *r in results.reverseObjectEnumerator) {
        UBPrediction *p=r.pendingEntry;
        if (!p || p.boxes.count!=p.tiles.count || r.shot!=next.shot || r.pts<=position ||
            r.pts>=last.pts || next.pts-r.pts>.60 || overlap(r.entryBody,last.entryBody)<.55 ||
            !sameFacePosition(r.entryFace,last.entryFace)) break;
        r.boxes=p.boxes; r.tiles=p.tiles;
        r.pendingEntry=nil;
        if (!p.boxes.count) {
            CGRect f=r.entryFace;
            f.origin.y=1-CGRectGetMaxY(f);
            r.otherFaces=@[[NSValue valueWithCGRect:f]];
        }
        last=r;
    }
}

// Keep only the dominant measured torso and its colours, never the source
// frame. A missing sample gets a private tile made from its own pixels.
// It stays invisible until a later detection in this shot confirms it.
static void prepareBodyGap(UBPrediction *r,UBPrediction *previous,const UBGrid *grid,
                           NSArray<UBTrack *> *people,int mode) {
    int target=mode==Women ? -1 : 1;
    NSMutableArray *otherFaces=nil;
    for (UBTrack *t in people) {
        if (CGRectIsEmpty(t.face) || t.misses>1 || (t.vote.confirmed!=-target && !t.child)) continue;
        CGRect f=t.face;
        f.origin.y=1-CGRectGetMaxY(f);
        if (!otherFaces) otherFaces=[NSMutableArray array];
        [otherFaces addObject:[NSValue valueWithCGRect:f]];
    }
    r.otherFaces=otherFaces;
    UBTrack *main=nil;
    for (UBTrack *t in people) {
        if (t.box.size.height<.45 || t.box.size.width<.18 || CGRectEqualToRect(t.face,t.box)) continue;
        if (main || t.child) return;
        main=t;
    }
    BOOL measured=main && !main.misses && main.vote.confirmed==target && r.boxes.count;
    BOOL follows=previous && r.shot==previous.shot && !CGRectIsEmpty(previous.body) &&
        r.pts>previous.pts && r.pts-previous.bodyAt<=1.05;
    if (!measured && !follows) return;
    CGRect b=main ? main.box : previous.body;
    for (UBTrack *other in people) {
        if (other==main) continue;
        if (!CGRectIsEmpty(other.face)) return;
        if (!CGRectIntersectsRect(b,other.box)) continue;
        // A small unclassified fragment at the edge of a fresh detection
        // must not invalidate that detection. Never fill through a neighbour.
        if (!measured || other.child || other.vote.confirmed || other.vote.candidate ||
            other.box.size.width*other.box.size.height>b.size.width*b.size.height*.15) return;
    }
    CGRect chest=CGRectInset(b,b.size.width*.20,b.size.height*.27);
    UBPalette torso=palette(grid,chest,NO);
    if (!torso.time) return;
    if (!measured) {
        UBPalette old=previous.torso;
        BOOL contrary=main.vote.confirmed==-target || main.vote.candidate==-target;
        if (contrary && (mode!=Women || main.face.size.width>=.18 || ubvMaleSupport(main))) return;
        if (overlap(b,previous.body)<.55 || similarity(&torso,&old)<(contrary ? .75 : .58)) return;
    }
    // A skipped detection may still have a valid visible mask. Keep
    // the reference through it without extending the original deadline.
    if (!measured && !r.boxes.count) {
        CGRect region=CGRectIntersection(CGRectInset(b,-.08*b.size.width,-.08*b.size.height),
                                         CGRectMake(0,0,1,1));
        if (region.size.width>.91 || region.size.width*region.size.height>.87) region=b;
        if (region.size.width>.91 || region.size.width*region.size.height>.87) return;
        region.origin.y=1-CGRectGetMaxY(region);
        UBPrediction *gap=[UBPrediction new];
        gap.pts=r.pts; gap.size=r.size;
        gap.boxes=@[[NSValue valueWithCGRect:region]];
        r.pendingBody=gap;
    }
    r.body=b;
    r.bodyAt=measured ? r.pts : previous.bodyAt;
    r.torso=torso;
}

// Work backwards through the existing look-ahead queue. No waiting and
// no chaining of interpolations. The deadline is set by a real detection.
static void closeBodyGap(NSArray<UBPrediction *> *results,UBPrediction *next,double position) {
    if (!next.boxes.count || CGRectIsEmpty(next.body) || next.bodyAt!=next.pts) return;
    UBPrediction *last=next;
    for (UBPrediction *r in results.reverseObjectEnumerator) {
        UBPrediction *gap=r.pendingBody;
        if (!gap || gap.tiles.count!=1 || r.shot!=next.shot || r.pts<=position ||
            next.pts-r.bodyAt>1.05 || overlap(r.body,last.body)<.55) break;
        UBPalette a=r.torso,b=last.torso;
        if (similarity(&a,&b)<.58) break;
        r.boxes=gap.boxes;
        r.tiles=gap.tiles;
        r.pendingBody=nil;
        last=r;
    }
}

// Treat each region independently. An occupied frame can still be missing
// a second person. Only bridge longer gaps with evidence on both sides.
static BOOL matchesRegion(NSArray<NSValue *> *boxes, CGRect region) {
    for (NSValue *box in boxes)
        if (overlap(box.CGRectValue,region)>.32) return YES;
    return NO;
}

static UBPrediction *predictionAt(NSArray<UBPrediction *> *results,double position) {
    UBPrediction *nearest=nil,*before=nil,*after=nil;
    UBPrediction *first=results.firstObject;
    // The renderer clock can run slightly below zero during preroll.
    // Install a ready mask only if this packet actually includes frame zero.
    if (first && position<0 && position>=-.12 && first.pts>=0 && first.cutAt<=0 &&
        first.pts-first.leadIn<=.001) position=0;
    // Avoid feeding an older displayed frame back into the tracker between
    // two successful look-ahead samples. Keep one-sided expiry unchanged.
    BOOL bracketed=results.firstObject.pts<=position && results.lastObject.pts>=position;
    double tolerance=bracketed ? .18 : .12;
    for (UBPrediction *r in results) {
        double distance=fabs(r.pts-position);
        if (r.pts<=position && distance<=tolerance) before=r;
        if (r.pts>position && distance<=tolerance && !after) after=r;
        if (distance<=tolerance && (!nearest || distance<fabs(nearest.pts-position))) nearest=r;
    }
    // A cut can be inside a packet, between the two Vision samples.
    if (before && after && after.cutAt>before.pts && after.cutAt<=after.pts)
        nearest=position<after.cutAt ? before : after;
    // At startup a multi-frame packet can place its selected sample more
    // than .12 s ahead. Only extend to a frame actually decoded in the packet.
    if (!nearest && first.leadIn>0 && position>=first.pts-first.leadIn && position<first.pts)
        nearest=first;
    if (nearest.cutAt>position && nearest.cutAt<=nearest.pts) return nil;
    if (!nearest || nearest.boxes.count!=nearest.tiles.count) return nil;
    NSMutableArray *boxes=nil,*tiles=nil;
    for (UBPrediction *r in results) {
        double lead=r.pts-position;
        if (lead<=0 || lead>.25 || r==nearest || r.shot!=nearest.shot ||
            r.boxes.count!=r.tiles.count || !CGSizeEqualToSize(r.size,nearest.size)) continue;
        for (NSUInteger i=0;i<r.tiles.count;i++) {
            CGRect region=[r.boxes[i] CGRectValue];
            if (matchesRegion(boxes ?: nearest.boxes,region)) continue;
            BOOL blocked=NO;
            for (NSValue *value in nearest.otherFaces) {
                CGRect f=value.CGRectValue;
                if (CGRectContainsPoint(region,CGPointMake(CGRectGetMidX(f),CGRectGetMidY(f)))) {
                    blocked=YES; break;
                }
            }
            if (blocked) continue;
            BOOL supported=lead<=.125;
            if (!supported) {
                for (UBPrediction *other in results) {
                    double delta=other.pts-position;
                    if (other.shot!=nearest.shot) continue;
                    if ((delta<0 && delta>=-.25) || (lead<=.19 && delta>lead && delta<=.35)) {
                        if (matchesRegion(other.boxes,region)) { supported=YES; break; }
                    }
                }
            }
            if (!supported) continue;
            if (!boxes) {
                boxes=nearest.boxes.mutableCopy;
                tiles=nearest.tiles.mutableCopy;
            }
            [boxes addObject:r.boxes[i]];
            [tiles addObject:r.tiles[i]];
        }
    }
    if (!boxes) return nearest;
    UBPrediction *combined=[UBPrediction new];
    combined.pts=nearest.pts; combined.size=nearest.size;
    combined.boxes=boxes; combined.tiles=tiles;
    return combined;
}
