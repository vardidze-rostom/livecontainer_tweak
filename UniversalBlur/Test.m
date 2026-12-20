#import <AppKit/AppKit.h>
#define CGRectValue rectValue
#define valueWithCGRect valueWithRect
#import "Blur.m"
#include <assert.h>

static CIImage *fixture(NSString *file, int offset) {
    CIImage *background = [[CIImage imageWithColor:CIColor.grayColor] imageByCroppingToRect:CGRectMake(0,0,448,448)];
    if (!file) return background;
    CIImage *face = [CIImage imageWithContentsOfURL:[NSURL fileURLWithPath:file]];
    assert(face);
    return [[face imageByApplyingTransform:CGAffineTransformMake(190/face.extent.size.width,0,0,190/face.extent.size.height,120+offset,130)] imageByCompositingOverImage:background];
}
static UBPrediction *prediction(double pts,NSArray *boxes) {
    UBPrediction *r=[UBPrediction new];
    r.pts=pts; r.boxes=boxes; r.tiles=boxes;
    return r;
}

static void testTimeline(void) {
    NSValue *a=[NSValue valueWithCGRect:CGRectMake(.1,.2,.3,.6)];
    NSValue *b=[NSValue valueWithCGRect:CGRectMake(.6,.2,.3,.6)];
    UBPrediction *one=prediction(1,@[a]), *two=prediction(1.1,@[a,b]);
    assert(predictionAt(@[one,two],1).boxes.count==2);
    assert(predictionAt(@[two,prediction(1.2,@[a])],1.2).boxes.count==1);
    assert(predictionAt(@[prediction(.8,@[b]),one,prediction(1.22,@[b])],1).boxes.count==2);
    assert(predictionAt(@[prediction(.8,@[a]),one,prediction(1.22,@[b])],1)==one);
    assert(predictionAt(@[one,prediction(1.17,@[b]),prediction(1.3,@[b])],1).boxes.count==2);
    assert(!predictionAt(@[one,two],2));
}
int main(void) {
    @autoreleasepool { testTimeline(); }
    @autoreleasepool {
        // Mirrored edge entries, merged detections, and a departing hand.
        CGRect neighbour=CGRectMake(.12,.49,.15,.13);
        assert(separateEdge(CGRectMake(.56,.28,.44,.55),neighbour));
        assert(separateEdge(CGRectMake(0,.28,.44,.55),CGRectMake(.73,.49,.15,.13)));
        assert(!separateEdge(CGRectMake(.24,.28,.72,.55),neighbour));
        assert(!separateEdge(CGRectMake(.81,.37,.19,.15),neighbour));
        assert(!separateEdge(CGRectZero,neighbour));
        assert(shoulderFaceAgreement(.88,.21,.73,.12));
        assert(!shoulderFaceAgreement(.94,.78,.20,.10));
        assert(!shoulderFaceAgreement(.88,.21,.73,.70));
        assert(ubvFaceBodyBlocked(YES,NO,NO,.5,.82,-1));
        assert(!ubvFaceBodyBlocked(YES,NO,YES,.5,.82,-1));
        assert(!ubvFaceBodyBlocked(YES,YES,NO,.5,.82,-1));
        assert(!ubvFaceBodyBlocked(YES,NO,NO,.5,.5,-1));
        assert(ubvFairMaleVeto(Women,YES,YES,.0,NO,NO,NO));
        assert(!ubvFairMaleVeto(Women,YES,YES,.08,NO,NO,NO));
        assert(!ubvFairMaleVeto(Men,YES,YES,.0,NO,NO,NO));
        assert(!ubvFairMaleVeto(Women,YES,YES,.0,NO,NO,YES));
        assert(ubvClippedSmallFace(CGRectMake(0,.571,.086,.049)));
        assert(!ubvClippedSmallFace(CGRectMake(.3,.5,.2,.15)));
        assert(!ubvClippedSmallFace(CGRectMake(.08,.5,.1,.1)));
        assert(ubvVisualFemaleConflict(.16,YES,YES,YES,.07));
        assert(!ubvVisualFemaleConflict(.96,YES,YES,YES,.01));
        assert(!ubvVisualFemaleConflict(.24,YES,YES,NO,.01));
        assert(ubvVisualFemaleConflict(.16,YES,NO,NO,.01));
        assert(!ubvVisualFemaleConflict(.24,YES,YES,YES,.01));
        assert(ubvProfileRescueRejected(YES,.885,.885,NO,0));
        assert(ubvProfileRescueRejected(YES,.5,.5,YES,.21));
        assert(!ubvProfileRescueRejected(YES,.01,.48,YES,.32));
        assert(!ubvProfileRescueRejected(NO,.99,.99,YES,.05));
        assert(ubvSideFemale(.10,.22,NO,YES,YES,YES));
        assert(!ubvSideFemale(.47,.45,NO,YES,NO,NO));
        assert(!ubvSideFemale(.64,.62,NO,NO,YES,YES));
        assert(!ubvSideFemale(.48,.35,YES,NO,YES,YES));
        UBVote v = UBObserve((UBVote){0},.02,1);
        assert(!v.confirmed);
        v = UBObserve(v,.05,1);
        assert(v.confirmed==-1);
        v = UBObserve(v,.98,1);
        assert(v.confirmed==-1);
        v = UBObserve(v,.49,1);
        assert(v.confirmed==-1);
        v = UBObserve(v,.02,1);
        assert(v.confirmed==-1);
        assert(UBTooLarge(.97,.95));
        // A fragment cut by an interior crop edge is rejected; the same
        // fragment at the real frame edge is not.
        CGSize frameSize=CGSizeMake(360,640), window=CGSizeMake(120,120);
        assert(clippedByWindow(CGRectMake(40,40,120,120),frameSize,CGRectMake(0,20,30,50),window));
        assert(!clippedByWindow(CGRectMake(40,40,120,120),frameSize,CGRectMake(30,20,40,50),window));
        assert(!clippedByWindow(CGRectMake(0,40,120,120),frameSize,CGRectMake(0,20,30,50),window));
        ci = [CIContext contextWithOptions:nil];
        Options o = {Women,2};
        int errors=0;
        CGRect portrait=CGRectMake(.40,.37,.31,.29);
        CGRect region=portraitRegion(portrait,@[]);
        assert(CGRectContainsRect(region,portrait));
        assert(CGRectGetMinY(region)==0 && CGRectGetMaxY(region)>.78);
        assert(region.size.width>.70 && region.size.width<.96);
        UBTrack *neighbor=[UBTrack new];
        neighbor.face=CGRectMake(.04,.44,.25,.25);
        assert(!CGRectIntersectsRect(portraitRegion(portrait,@[neighbor]),neighbor.face));
        UBGrid red={0},blue={0};
        for (int y=0;y<24;y++) for (int x=0;x<24;x++) {
            red.pixel[y][x][0]=200;
            blue.pixel[y][x][2]=200;
        }
        CGRect beforeTurn=CGRectMake(.1,.1,.3,.8), afterTurn=CGRectMake(.2,.15,.25,.7);
        assert(torsoMatches(&red,beforeTurn,&red,afterTurn));
        assert(!torsoMatches(&red,beforeTurn,&blue,afterTurn));
        // The torso moves more than half its width during a turn.
        // Old and new boxes no longer meet the regular IoU threshold.
        UBTrack *walker=[UBTrack new], *turned=[UBTrack new];
        walker.box=beforeTurn;
        walker.face=CGRectMake(.19,.74,.1,.12);
        turned.box=CGRectOffset(beforeTurn,.20,0);
        assert(overlap(walker.box,turned.box)<.22);
        assert(walkingMatch(walker,turned,&red,&red));
        assert(!walkingMatch(walker,turned,&red,&blue));
        turned.box=CGRectOffset(beforeTurn,.48,0);
        assert(!walkingMatch(walker,turned,&red,&red));
        walker.vote=(UBVote){.confirmed=1,.candidate=1};
        walker.supported=10;
        recoverAppearance(@[walker],&red,10);
        recoverAppearance(@[turned],&blue,11);
        assert(!turned.vote.confirmed);
        UBTrack *similar=[UBTrack new]; similar.box=beforeTurn;
        recoverAppearance(@[turned,similar],&red,12);
        assert(!turned.vote.confirmed && !similar.vote.confirmed);
        recoverAppearance(@[turned],&red,14);
        assert(turned.recovered && turned.vote.confirmed==1);
        recoverAppearance(@[similar],&red,16);
        assert(!similar.vote.confirmed);
        memset(wardrobe,0,sizeof(wardrobe));
        UBTrack *leftPerson=[UBTrack new], *rightPerson=[UBTrack new];
        leftPerson.box=CGRectMake(.1,.1,.52,.8);
        leftPerson.face=CGRectMake(.32,.68,.12,.14);
        leftPerson.vote=(UBVote){.confirmed=-1};
        rightPerson.box=CGRectMake(.38,.1,.52,.8);
        rightPerson.face=CGRectMake(.56,.68,.12,.14);
        rightPerson.vote=(UBVote){.confirmed=1};
        for (int pass=0;pass<2;pass++) {
            Options mode=o;
            mode.mode=pass ? Men : Women;
            NSArray *pair=regions(@[leftPerson,rightPerson],mode,0);
            assert(pair.count==1);
            CGRect mask=[pair.firstObject rectValue];
            assert(CGRectContainsPoint(mask,CGPointMake(pass ? .62 : .38,.25)));
            assert(!CGRectContainsPoint(mask,CGPointMake(pass ? .43 : .57,.25)));
        }
        CIImage *sample=fixture(@"face.jpg",0);
        NSArray *body=analyze(sample,o,0,NO,YES);
        Options onlyFace=o; onlyFace.faces=YES;
        NSArray *head=analyze(sample,onlyFace,0,NO,YES);
        assert(body.count==1 && head.count==1);
        assert([body.firstObject rectValue].size.height>[head.firstObject rectValue].size.height);

        detect(fixture(@"face.jpg",0),o,0,NO);
        for (int i=0;i<32;i++) {
            NSString *file = i<12 || i>=24 ? @"face.jpg" : i<20 ? @"face2.png" : nil;
            CIImage *im = fixture(file,i==4 ? 108 : i%4*3);
            simulateMiss = (i==6 || i==7 || i==28);
            NSArray *boxes = detect(im,o,1,NO);
            printf("%lu",(unsigned long)boxes.count);
            if (!simulateMiss) {
                // A still is classified in one pass, without advancing video state.
                if (analyze(fixture(@"face.jpg",0),o,0,NO,YES).count!=1) errors++;
                if (analyze(fixture(@"face2.png",0),o,0,NO,YES).count!=0) errors++;
            }
            if (boxes.count != (i<12 || i>=24)) errors++;
        }
        o.mode=Men;
        for (int i=0;i<16;i++) {
            NSArray *boxes=detect(fixture(i<8 ? @"face2.png" : @"face.jpg",0),o,2,NO);
            printf("%lu",(unsigned long)boxes.count);
            if (boxes.count != (i<8)) errors++;
        }
        if (analyze(fixture(@"face2.png",0),o,0,NO,YES).count!=1) errors++;
        if (analyze(fixture(@"face.jpg",0),o,0,NO,YES).count!=0) errors++;
        o.mode=Women;
        for (int i=0;i<19;i++) {
            testTime=100+i*.125;
            simulateMiss=i>=2;
            NSArray *boxes=detect(sample,o,3,NO);
            assert(boxes.count==(i<=17));
        }
        for (int i=0;i<6;i++) {
            testTime=110+i*.125;
            simulateMiss=i>=2;
            NSArray *boxes=detect(i<5 ? sample : fixture(nil,0),o,4,NO);
            assert(boxes.count==(i<5));
        }
        // Hard cuts at the same coordinates, including a direct switch
        // from the opposite class without an intervening empty frame.
        simulateMiss=NO;
        CIImage *other=fixture(@"face2.png",0);
        for (int i=0;i<8;i++) {
            testTime=120+i*.4;
            assert(!detect(other,o,5,NO).count);
            testTime+=.1;
            assert(!detect(other,o,5,NO).count);
            testTime+=.1;
            assert(detect(sample,o,5,NO).count==1);
            testTime+=.1;
            assert(detect(sample,o,5,NO).count==1);
        }
        // The same subject rectangle on a completely different backdrop
        // must not inherit the previous vote, even at display cadence.
        for (int pass=0; pass<2; pass++) {
            o.mode=pass ? Men : Women;
            testBody=CGRectMake(.30,.08,.40,.84);
            testFace=CGRectMake(.42,.64,.15,.18);
            for (int j=0;j<6;j++) {
                testTime=130+pass+j*.04;
                CIImage *frame=j%2 ? [sample imageByApplyingFilter:@"CIColorControls" withInputParameters:@{@"inputBrightness":@.35}] : sample;
                testScore=(pass^(j%2)) ? .99 : .01;
                assert(detect(frame,o,600+pass,NO).count==(j%2==0));
            }
        }
        testBody=testFace=CGRectZero;
        testScore=NAN;
        // A short burst of contrary predictions on identical pixels, then
        // a real replacement at exactly the same position.
        int flicker=0, lostMotion=0;
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            for (int i=0;i<30;i++) {
                testTime=150+pass*5+i/60.;
                testScore=i>=25 && i<29 ? (pass ? .01 : .99) : NAN;
                if (detect(pass ? other : sample,o,10+pass,NO).count!=1) flicker++;
            }
            testScore=NAN;
            testTime+=.02;
            assert(!detect(pass ? sample : other,o,10+pass,NO).count);
        }
        o.mode=Women;
        CGFloat startX=0;
        for (int i=0;i<17;i++) {
            testTime=170+i/30.;
            simulateMiss=i>0;
            CIImage *moving=fixture(@"face.jpg",-100+(int)round(i*448./72));
            NSArray *boxes=detect(moving,onlyFace,12,NO);
            if (boxes.count!=1) { lostMotion++; continue; }
            CGFloat x=CGRectGetMidX([boxes.firstObject rectValue]);
            if (!i) startX=x;
            if (fabs(x-startX-i/72.)>.06) lostMotion++;
        }
        simulateMiss=NO;
        // A close-up moves horizontally as the eye line changes. Inject
        // a contrary classification on that frame, then cut to a new face.
        int blinkDrops=0;
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            NSString *file=pass ? @"face2.png" : @"face.jpg";
            for (int i=0;i<6;i++) {
                testTime=175+pass+i*.1;
                CIImage *im=fixture(file,i>=3 ? 37 : 0);
                testScore=i==3 ? (pass ? .01 : .99) : NAN;
                simulateMiss=i==4;
                if (detect(im,o,120+pass,NO).count!=1) blinkDrops++;
            }
            testTime+=.1;
            assert(!detect(pass ? sample : other,o,120+pass,NO).count);
        }
        printf(" blink_drops=%d",blinkDrops);
        errors+=blinkDrops;
        o.mode=Women;
        // A persistent correction must eventually supersede the first
        // prediction even if the underlying image is completely stable.
        for (int i=0;i<30;i++) {
            testTime=180+i/30.;
            testScore=i ? .99 : NAN;
            NSArray *boxes=detect(sample,o,13,NO);
            if (i<17) assert(boxes.count==1);
            if (i>=26) assert(!boxes.count);
        }
        testScore=NAN;
        for (int i=0;i<20;i++) {
            testTime=190+i*.1;
            testScore=i ? .5 : .01;
            assert(detect(sample,o,99,NO).count==1);
        }
        testScore=NAN;
        // Browser: the face crosses the top or side edge, leaving only
        // the torso. A different video ID must immediately drop the label.
        int edgeDrops=0;
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            CIImage *frame=pass ? other : sample;
            testBody=pass ? CGRectMake(0,.1,.42,.8) : CGRectMake(.2,.04,.45,.96);
            testScore=pass ? .99 : .01;
            testBodyScore=.5;
            for (int i=0;i<25;i++) {
                testTime=195+pass*2+i*.06;
                testFace=i<2 ? (pass ? CGRectMake(-.08,.7,.13,.14) : CGRectMake(.34,.95,.1,.16)) : CGRectZero;
                NSArray *boxes=analyzeFrame(frame,o,150+pass,NO,NO,YES);
                if (boxes.count!=1 || !CGRectContainsPoint([boxes.firstObject rectValue],
                        CGPointMake(CGRectGetMidX(testBody),1-CGRectGetMidY(testBody)))) edgeDrops++;
                Options opposite=o; opposite.mode=pass ? Women : Men;
                if (regions(videoTracks,opposite,testTime).count) edgeDrops++;
            }
            testTime+=.06;
            assert(!analyzeFrame(frame,o,160+pass,NO,NO,YES).count);
            testBody=CGRectZero;
            testScore=testBodyScore=NAN;
        }
        // Zoom with a stable torso and background, then a different
        // scene with identical box geometry and average change.
        UBGrid before={0}, zoom={0}, cut={0};
        memset(&cut,36,sizeof(cut));
        for (int y=0;y<24;y+=2) memset(zoom.pixel[y],72,sizeof(zoom.pixel[y]));
        UBTrack *priorBody=[UBTrack new], *cropped=[UBTrack new];
        priorBody.box=CGRectMake(.23,.01,.35,.99);
        priorBody.face=CGRectMake(.32,.81,.11,.16);
        priorBody.vote=(UBVote){.confirmed=-1};
        priorBody.seen=1;
        priorBody.fromFace=YES;
        cropped.box=CGRectMake(.17,.01,.42,.99);
        assert(sameEdgeBody(priorBody,cropped,&before,&zoom,1.32,36));
        assert(!sameEdgeBody(priorBody,cropped,&before,&cut,1.32,36));
        assert(!sameEdgeBody(priorBody,cropped,&before,&zoom,1.60,36));
        printf(" edge_drops=%d",edgeDrops);
        errors+=edgeDrops;
        // A confirmed portrait turns away. The detector now supplies only
        // a body, with no useful attribute score for several seconds.
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            for (int i=0;i<36;i++) {
                testTime=200+pass*10+i*.1;
                testBody=i<2 ? CGRectZero : CGRectMake(.16,.02,.66,.82);
                testBodyScore=i<15 ? .5 : (pass ? .01 : .99);
                NSArray *boxes=detect(pass ? other : sample,o,20+pass,NO);
                if (boxes.count!=1) errors++;
            }
            testBody=CGRectZero;
            testBodyScore=NAN;
            testTime+=.1;
            assert(!detect(fixture(nil,0),o,20+pass,NO).count);
        }
        for (int pass=0;pass<2;pass++) {
            NSString *file=pass ? @"portrait.jpg" : @"back.jpg";
            if (![NSFileManager.defaultManager fileExistsAtPath:file]) continue;
            CIImage *art=[CIImage imageWithContentsOfURL:[NSURL fileURLWithPath:file]];
            CGFloat scale=448/MAX(art.extent.size.width,art.extent.size.height);
            art=[art imageByApplyingTransform:CGAffineTransformMakeScale(scale,scale)];
            o.mode=pass ? Women : Men;
            NSArray *boxes=analyze(art,o,0,NO,YES);
            printf(" art%d=%lu",pass,boxes.count);
            if (!boxes.count) errors++;
            for (int i=0;i<16;i++) {
                testTime=240+pass*10+i*.05;
                if (!detect(art,o,30+pass,NO).count && i>=7) errors++;
            }
        }
        // Two faces pan together. Switch filters during a detector gap.
        o.mode=Women;
        for (int i=0;i<7;i++) {
            testTime=280+i*.05;
            CIImage *left=fixture(@"face.jpg",-115);
            CIImage *right=[fixture(@"face2.png",90) imageByCroppingToRect:CGRectMake(220,0,228,448)];
            CIImage *pair=[[right imageByCompositingOverImage:left] imageByApplyingTransform:CGAffineTransformMakeTranslation(MAX(i-2,0)*18,0)];
            pair=[pair imageByCompositingOverImage:fixture(nil,0)];
            pair=[pair imageByCroppingToRect:CGRectMake(0,0,448,448)];
            simulateMiss=i>=3;
            o.mode=(i%2)?Men:Women;
            NSArray *boxes=detect(pair,o,50,NO);
            if (i>=2) {
                assert(boxes.count==1);
                assert((CGRectGetMidX([boxes.firstObject rectValue])>.55)==(o.mode==Men));
            }
        }
        simulateMiss=NO;
        testTime+=.05;
        assert(!detect(fixture(nil,0),o,50,NO).count);
        // Eight small faces on a full-height phone frame, split across
        // overlapping search strips. Require correct positions in both modes.
        CIImage *crowd=[[CIImage imageWithColor:CIColor.grayColor] imageByCroppingToRect:CGRectMake(0,0,1080,1920)];
        for (int i=0;i<8;i++) {
            CIImage *head=[CIImage imageWithContentsOfURL:[NSURL fileURLWithPath:i%2 ? @"face2.png" : @"face.jpg"]];
            CGFloat side=78;
            CGAffineTransform tr=CGAffineTransformMake(side/head.extent.size.width,0,0,side/head.extent.size.height,
                90+245*(i%4),530+760*(i/4));
            crowd=[[head imageByApplyingTransform:tr] imageByCompositingOverImage:crowd];
        }
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            testTime=290+pass;
            NSArray *boxes=detect(crowd,o,60+pass,NO);
            printf(" group%d=%lu",pass,boxes.count);
            if (boxes.count!=4) errors++;
            for (int i=pass;i<8;i+=2) {
                BOOL covered=NO;
                for (NSValue *box in boxes) covered |= CGRectContainsPoint(box.rectValue,
                    CGPointMake((129+245*(i%4))/1080.,1-(569+760*(i/4))/1920.));
                if (!covered) errors++;
            }
        }
        // Eight adjacent portraits. Check each group independently on
        // repeated frames, including a detector miss while shoulders overlap.
        CIImage *row=[[CIImage imageWithColor:CIColor.grayColor] imageByCroppingToRect:CGRectMake(0,0,1080,1920)];
        for (int i=0;i<8;i++) {
            CIImage *head=[CIImage imageWithContentsOfURL:[NSURL fileURLWithPath:i%2 ? @"face2.png" : @"face.jpg"]];
            CGAffineTransform tr=CGAffineTransformMake(78/head.extent.size.width,0,0,78/head.extent.size.height,
                220+80*i,1060);
            row=[[head imageByApplyingTransform:tr] imageByCompositingOverImage:row];
        }
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            int missing=0, extra=0;
            for (int j=0;j<7;j++) {
                testTime=310+pass+j*.05;
                simulateMiss=j==3 || j==4;
                NSArray *boxes=detect(row,o,80+pass,NO);
                if (!j) continue;
                for (int i=0;i<8;i++) {
                    BOOL covered=NO;
                    for (NSValue *box in boxes) covered |= CGRectContainsPoint(box.rectValue,
                        CGPointMake((259+i*80)/1080.,1-1099./1920.));
                    if (i%2==pass && !covered) missing++;
                    if (i%2!=pass && covered) extra++;
                }
            }
            printf(" row%d=%d/%d",pass,missing,extra);
            errors+=missing+extra;
        }
        printf(" opposite_drops=%d moving_drops=%d",flicker,lostMotion);
        errors+=flicker+lostMotion;
        // Optional user-provided square frames, in playback order.
        // Keep private media out of the source and distribution archives.
        NSString *dir=NSProcessInfo.processInfo.environment[@"UB_PROFILE_FRAMES"];
        if (dir) {
            CGFloat target[]={.12,.78,.14}, other[]={.61,.26,.85};
            for (int i=0;i<3;i++) {
                NSString *file=[dir stringByAppendingPathComponent:[NSString stringWithFormat:@"bug%d.png",i]];
                CIImage *frame=[CIImage imageWithContentsOfURL:[NSURL fileURLWithPath:file]];
                assert(frame);
                if (i==1) {
                    UBTrack *person=[UBTrack new];
                    person.box=CGRectMake(.70,.30,.17,.58);
                    for (int step=0;step<=4;step++) {
                        double dx=-step*frame.extent.size.width/48;
                        CIImage *moved=[[[frame imageByClampingToExtent] imageByApplyingTransform:
                            CGAffineTransformMakeTranslation(dx,0)] imageByCroppingToRect:frame.extent];
                        CGPoint delta=CGPointZero;
                        assert(trackPatch(frame,moved,person,&delta));
                        assert(fabs(delta.x*frame.extent.size.width-dx)<4);
                    }
                }
                for (int pass=0;pass<2;pass++) {
                    o.mode=pass ? Men : Women;
                    for (int j=0;j<6;j++) {
                        testTime=400+i*5+pass*2+j*.12;
                        NSArray *boxes=detect(frame,o,400+i*2+pass,NO);
                        if (!j) continue;
                        BOOL hit=NO,wrong=NO;
                        for (NSValue *box in boxes) {
                            CGRect r=box.rectValue;
                            hit |= CGRectContainsPoint(r,CGPointMake(pass ? other[i] : target[i],.45));
                            wrong |= CGRectContainsPoint(r,CGPointMake(pass ? target[i] : other[i],.45));
                        }
                        if (!hit || wrong) {
                            printf(" profile%d_mode%d_frame%d=%d/%d",i,pass,j,hit,wrong);
                            errors++;
                        }
                    }
                }
            }
        }
        // Voice fusion and person-memory helpers.
        UBFacePatch sp;
        for (int i=0;i<256;i++) sp.v[i]=1.0f;
        assert(ubvFuseScore(.45,YES,.90,100,101)<.30);
        assert(ubvFuseScore(.95,YES,.90,100,101)>.70);
        assert(ubvFuseScore(.04,YES,.05,100,101)>.20);
        assert(ubvFuseScore(.04,YES,.35,100,101)==.5);
        assert(ubvFuseScore(.04,YES,.49,100,101)==.5);
        assert(ubvFuseScore(.04,YES,.05,101.02,101)==.5);
        assert(closeFemaleMatch(.886,.658,.206,.017));
        assert(closeFemaleMatch(.803,.983,.588,.077));
        assert(!closeFemaleMatch(.676,.239,.118,.112));
        assert(!closeFemaleMatch(.993,.99,.9,.8));
        assert(!closeFemaleMatch(.99,NAN,.01,.01));
        assert(ubvFairFemaleMatch(.999,.164,.07,.51));
        assert(ubvFairFemaleMatch(.999,.001,.01,.09));
        assert(!ubvFairFemaleMatch(.999,.55,.07,.51));
        assert(!ubvFairFemaleMatch(.80,.01,.07,.51));
        assert(!ubvFairFemaleMatch(.99,.01,.50,.51));
        assert(!ubvFairFemaleMatch(.99,.01,.07,.05));
        assert(ubvStrongFemaleCrop(.01,.02,0,.30));
        assert(ubvStrongFemaleCrop(.065,.05,0,.30));
        assert(!ubvStrongFemaleCrop(.08,.05,0,.30));
        assert(!ubvStrongFemaleCrop(.02,.20,0,.30));
        assert(!ubvStrongFemaleCrop(.02,.02,.60,.30));
        assert(!ubvStrongFemaleCrop(.02,.02,0,.10));
        assert(fabs(ubvFuseScore(.50,NO,.90,100,101)-.50)<1e-9);
        personRefCount=personRefNext=0;
        personRefRemember(&sp,-1,YES,100);
        UBPersonRef *mem=personRefBest(&sp,110,NULL);
        assert(mem && mem->label==-1 && mem->voice);
        assert(personRefBest(&sp,131,NULL)==NULL);
        printf(" errors=%d\n",errors);
        return errors!=0;
    }
}
