#import <AppKit/AppKit.h>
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
int main(void) {
    @autoreleasepool {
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
        for (int i=0;i<12;i++) {
            testTime=100+i*.125;
            simulateMiss=i>=2;
            NSArray *boxes=detect(sample,o,3,NO);
            assert(boxes.count==(i<=10));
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
        // A persistent correction must eventually supersede the first
        // prediction even if the underlying image is completely stable.
        for (int i=0;i<24;i++) {
            testTime=180+i/30.;
            testScore=i ? .99 : NAN;
            NSArray *boxes=detect(sample,o,13,NO);
            if (i<17) assert(boxes.count==1);
            if (i>=22) assert(!boxes.count);
        }
        testScore=NAN;
        printf(" opposite_drops=%d moving_drops=%d",flicker,lostMotion);
        errors+=flicker+lostMotion;
        printf(" errors=%d\n",errors);
        return errors!=0;
    }
}
