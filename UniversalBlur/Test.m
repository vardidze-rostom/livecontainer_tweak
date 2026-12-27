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
    one.otherFaces=@[b];
    assert(predictionAt(@[one,two],1)==one);
    one.otherFaces=nil;
    assert(predictionAt(@[two,prediction(1.2,@[a])],1.2).boxes.count==1);
    assert(predictionAt(@[prediction(.8,@[b]),one,prediction(1.22,@[b])],1).boxes.count==2);
    assert(predictionAt(@[prediction(.8,@[a]),one,prediction(1.22,@[b])],1)==one);
    assert(predictionAt(@[one,prediction(1.17,@[b]),prediction(1.3,@[b])],1).boxes.count==2);
    assert(!predictionAt(@[one,two],2));
    assert(predictionAt(@[one,prediction(1.267,@[a])],1.13)==one);
    assert(!predictionAt(@[one],1.13));
    UBPrediction *opening=prediction(.133,@[a]);
    assert(!predictionAt(@[opening],0));
    opening.leadIn=.133;
    assert(predictionAt(@[opening],0)==opening);
    assert(predictionAt(@[opening],-.055)==opening);
    assert(!predictionAt(@[opening],-.20));
    assert(!predictionAt(@[prediction(.034,@[a])],-.055));
    opening.cutAt=.067;
    assert(!predictionAt(@[opening],-.055));
    assert(!predictionAt(@[opening],.035));
    assert(predictionAt(@[opening],.067)==opening);
    assert(!predictionAt(@[one,prediction(1.5,@[a])],1.25));
    two.shot=1;
    two.cutAt=1.08;
    assert(predictionAt(@[one,two],1.07)==one);
    assert(predictionAt(@[one,two],1.08)==two);
    assert(predictionAt(@[one,two],1.1)==two);
    assert(predictionAt(@[prediction(.9,@[b]),one,two],1)==one);
}

static void testPairTurn(void) {
    CGRect entry=CGRectMake(.92,.6,.09,.08);
    CGRect full=CGRectMake(.75,.59,.19,.10);
    assert(completeAfterEdge(entry,full) && !completeAfterEdge(full,entry));
    assert(!completeAfterEdge(CGRectZero,full) && !completeAfterEdge(full,full));
    assert(!completeAfterEdge(entry,CGRectMake(.82,.59,.18,.10)));
    assert(completeAfterEdge(CGRectMake(.001,.6,.10,.08),CGRectMake(.07,.6,.13,.09)));
    UBTrack *a=[UBTrack new], *b=[UBTrack new];
    a.box=CGRectMake(.16,.06,.47,.79);
    b.box=CGRectMake(.54,.18,.36,.62);
    a.face=CGRectMake(.29,.64,.18,.10);
    b.face=CGRectMake(.63,.67,.12,.08);
    a.fairHasGender=b.fairHasGender=YES;
    a.fairFemale=.99; b.fairFemale=.01;
    a.vote=(UBVote){.confirmed=-1};
    b.vote=(UBVote){.confirmed=1};
    NSArray *people=@[b,a];
    Options women={.mode=Women},men={.mode=Men};
    UBPrediction *first=prediction(2,@[]), *turn=prediction(2.23,@[]);
    checkPair(first,nil,people,nil,women);
    assert(first.pairedAt==2);
    UBPrediction *alone=prediction(2.16,@[]), *apart=prediction(2.64,@[]);
    preparePairGap(alone,first,@[a],women);
    assert(alone.pendingPair && !alone.boxes.count);
    CGRect mask=[alone.pendingPair.boxes.firstObject CGRectValue];
    assert(CGRectGetMaxX(mask)<=b.face.origin.x);
    alone.pendingPair.tiles=@[@"filtered"];
    checkPair(apart,nil,people,nil,women);
    apart.shot=1;
    closePairGap(@[first,alone],apart,2.1,Women);
    apart.shot=0; apart.pairedAt=apart.pts=3.1;
    closePairGap(@[first,alone],apart,2.1,Women);
    assert(!alone.boxes.count);
    apart.pairedAt=apart.pts=2.64;
    closePairGap(@[first,alone],apart,2.1,Women);
    assert(alone.boxes.count==1 && !alone.pendingPair && alone.otherFaces.count==1);
    UBPrediction *hidden=prediction(2.2,@[]);
    preparePairGap(hidden,first,@[a],men);
    assert(hidden.pendingPair && !hidden.boxes.count);
    hidden.pendingPair.tiles=@[@"neighbour"];
    UBPrediction *back=prediction(2.45,@[]);
    b.vote=(UBVote){.candidate=1};
    b.fairFemale=.55;
    checkPair(back,hidden,people,nil,men);
    assert(!back.bothSeen);
    b.fairFemale=.02;
    checkPair(back,hidden,people,nil,men);
    assert(back.bothSeen && back.boxes.count==1 && !b.vote.confirmed);
    closePairGap(@[first,hidden],back,2.1,Men);
    assert(hidden.boxes.count==1 && CGRectGetMinX([hidden.boxes.firstObject CGRectValue])>=CGRectGetMaxX(a.face));
    b.vote=(UBVote){.confirmed=1};
    a.vote=(UBVote){.confirmed=1};
    a.face=CGRectOffset(a.face,-.09,.02);
    checkPair(turn,first,people,nil,women);
    assert(turn.boxes.count==1 && turn.pairedAt==2);
    assert(CGRectGetMidX([turn.boxes.firstObject CGRectValue])<.5 && a.vote.confirmed==1);
    UBTrack *dup=[UBTrack new];
    dup.vote=(UBVote){.confirmed=1};
    dup.box=CGRectInset(a.box,.015,.015);
    UBPrediction *duplicate=prediction(2.31,@[]);
    checkPair(duplicate,turn,@[dup,a,b],nil,women);
    assert(duplicate.boxes.count==1 && duplicate.pairedAt==2);
    CGRect measured=a.box;
    a.box=a.face;
    dup.vote=(UBVote){.confirmed=-1};
    dup.box=measured;
    UBPrediction *split=prediction(2.31,@[]);
    checkPair(split,turn,@[dup,a,b],nil,women);
    assert(split.boxes.count==1 && split.pairedAt==2);
    dup.vote=(UBVote){.confirmed=1};
    split=prediction(2.31,@[]);
    checkPair(split,turn,@[dup,a,b],nil,women);
    assert(!split.boxes.count);
    a.box=measured;
    dup.box=CGRectMake(.16,.05,.69,.8);
    UBPrediction *third=prediction(2.31,@[]);
    checkPair(third,turn,@[dup,a,b],nil,women);
    assert(!third.boxes.count);
    UBPrediction *next=prediction(2.45,@[]);
    checkPair(next,turn,people,nil,men);
    assert(next.boxes.count==1 && CGRectGetMidX([next.boxes.firstObject CGRectValue])>.5);
    UBPrediction *reject=prediction(3.12,@[]);
    checkPair(reject,next,people,nil,women);
    assert(!reject.boxes.count);
    reject.pts=2.65; reject.shot=1;
    checkPair(reject,next,people,nil,women);
    assert(!reject.boxes.count);
    reject.shot=0; a.child=YES;
    checkPair(reject,next,people,nil,women);
    assert(!reject.boxes.count);
    a.child=NO; a.fairFemale=.08;
    checkPair(reject,next,people,nil,women);
    assert(!reject.boxes.count);
    a.fairFemale=.99; a.face=b.face;
    checkPair(reject,next,people,nil,women);
    assert(!reject.boxes.count);
    assert(!sameFacePosition(CGRectMake(.1,.2,.1,.1),CGRectMake(.7,.2,.1,.1)));
    assert(!sameFacePosition(CGRectMake(.2,.2,.2,.1),CGRectMake(.2,.2,.08,.04)));
    assert(checkPair(reject,turn,@[a],nil,women).count==1 && !reject.boxes.count);
}

static void testEntry(void) {
    UBTrack *t=[UBTrack new];
    t.box=CGRectMake(.61,.05,.39,.69);
    t.face=CGRectMake(.89,.60,.13,.09);
    t.fairHasGender=YES; t.fairFemale=.09;
    t.vote=(UBVote){.confirmed=1};
    Options women={.mode=Women},men={.mode=Men};
    UBPrediction *edge=prediction(1,@[]);
    prepareEntry(edge,@[t],women);
    assert(edge.pendingEntry && !edge.boxes.count);
    edge.pendingEntry.tiles=@[@"own"];
    UBPrediction *wrong=prediction(1,edge.pendingEntry.boxes);
    prepareEntry(wrong,@[t],men);
    UBPrediction *reject=prediction(1,@[]);
    t.childFirm=YES;
    prepareEntry(reject,@[t],women);
    assert(!reject.pendingEntry);
    t.childFirm=NO;
    prepareEntry(reject,@[t,t],women);
    assert(!reject.pendingEntry);
    t.face=CGRectMake(.77,.59,.16,.10);
    t.box=CGRectMake(.53,.05,.47,.69);
    t.fairFemale=.98;
    t.vote=(UBVote){.confirmed=-1};
    UBPrediction *clear=prediction(1.2,@[]);
    prepareEntry(clear,@[t],women);
    assert(clear.entryConfirmed);
    clear.shot=1;
    confirmEntry(@[edge],clear,.8);
    clear.shot=0; clear.pts=1.7;
    confirmEntry(@[edge],clear,.8);
    clear.pts=1.2;
    confirmEntry(@[edge],clear,1.1);
    assert(!edge.boxes.count);
    confirmEntry(@[edge],clear,.8);
    confirmEntry(@[wrong],clear,.8);
    assert([edge.tiles.firstObject isEqual:@"own"] && !wrong.boxes.count && wrong.otherFaces.count==1);
}

static void testBodyGaps(void) {
    UBGrid grid={0},changed={0};
    memset(&changed,255,sizeof(changed));
    UBTrack *a=[UBTrack new], *b=[UBTrack new];
    a.box=CGRectMake(.10,.12,.48,.76);
    a.face=CGRectMake(.26,.65,.11,.08);
    b.face=CGRectMake(.72,.65,.13,.08);
    a.vote=(UBVote){.confirmed=-1};
    b.vote=(UBVote){.confirmed=1};
    a.fairHasGender=YES; a.fairFemale=.97;
    assert(resolvedPair(@[a,b],NO));
    a.misses=1;
    assert(!resolvedPair(@[a,b],NO));
    assert(resolvedPair(@[a,b],YES));
    a.misses=0;
    b.face=a.face;
    assert(!resolvedPair(@[a,b],NO));
    NSValue *box=[NSValue valueWithCGRect:a.box];
    UBPrediction *start=prediction(1,@[box]), *end=prediction(1.6,@[box]);
    prepareBodyGap(start,nil,&grid,@[a],Women);
    prepareBodyGap(end,nil,&grid,@[a],Women);
    UBPrediction *skip=prediction(1.1,@[box]);
    a.misses=1;
    prepareBodyGap(skip,start,&grid,@[a],Women);
    assert(skip.bodyAt==1 && !skip.pendingBody && !CGRectIsEmpty(skip.body));
    a.misses=0;
    UBPrediction *miss=prediction(1.2,@[]), *moving=prediction(1.4,@[]);
    prepareBodyGap(miss,skip,&grid,@[],Women);
    a.box=CGRectOffset(a.box,.05,0);
    a.vote=(UBVote){.candidate=-1};
    prepareBodyGap(moving,miss,&grid,@[a],Women);
    assert(miss.pendingBody && moving.pendingBody && !moving.boxes.count);
    assert(moving.bodyAt==1 && moving.pendingBody.boxes.count==1);
    miss.pendingBody.tiles=@[@"first"];
    moving.pendingBody.tiles=@[@"second"];
    NSArray *samples=@[start,miss,moving];
    end.shot=1;
    closeBodyGap(samples,end,1.1);
    assert(!miss.boxes.count && !moving.boxes.count);
    end.shot=0; end.pts=end.bodyAt=2.2;
    closeBodyGap(samples,end,1.1);
    assert(!miss.boxes.count && !moving.boxes.count);
    end.pts=end.bodyAt=1.6;
    closeBodyGap(samples,end,1.1);
    assert([miss.tiles.firstObject isEqual:@"first"] && [moving.tiles.firstObject isEqual:@"second"]);
    assert(!miss.pendingBody && !moving.pendingBody && moving.bodyAt==1);
    UBPrediction *reject=prediction(1.3,@[]);
    prepareBodyGap(reject,start,&changed,@[a],Women);
    assert(!reject.pendingBody);
    prepareBodyGap(reject,start,&grid,@[a,b],Women);
    assert(!reject.pendingBody);
    UBTrack *fragment=[UBTrack new];
    fragment.box=CGRectMake(.59,.22,.11,.21);
    prepareBodyGap(reject,start,&grid,@[a,fragment],Women);
    assert(!reject.pendingBody);
    a.vote=(UBVote){.confirmed=-1};
    UBPrediction *anchor=prediction(1.7,@[box]);
    prepareBodyGap(anchor,start,&grid,@[a,fragment],Women);
    assert(anchor.bodyAt==anchor.pts);
    fragment.vote=(UBVote){.confirmed=1};
    anchor=prediction(1.7,@[box]);
    prepareBodyGap(anchor,start,&grid,@[a,fragment],Women);
    assert(CGRectIsEmpty(anchor.body));
    a.child=YES;
    prepareBodyGap(reject,start,&grid,@[a],Women);
    assert(!reject.pendingBody);
}

static void testPortrait(void) {
    UBGrid grid={0},cut={0};
    memset(&cut,255,sizeof(cut));
    for (int y=0;y<24;y++) for (int x=0;x<24;x++) grid.pixel[y][x][0]=x*10;
    UBTrack *t=[UBTrack new];
    t.face=t.box=CGRectMake(.35,.52,.25,.16);
    t.vote=(UBVote){.confirmed=-1};
    t.fairHasGender=YES; t.fairFemale=.98;
    NSValue *box=[NSValue valueWithCGRect:CGRectMake(.2,.15,.6,.75)];
    UBPrediction *front=prediction(1,@[box]);
    checkPortrait(front,nil,&grid,@[t],Women);
    assert(!CGRectIsEmpty(front.portrait));
    UBPrediction *back=prediction(1.2,@[]);
    checkPortrait(back,front,&grid,@[],Women);
    assert(back.boxes.count==1 && back.confirmedAt==1);
    UBPrediction *empty=prediction(1.4,@[]);
    empty.cutAt=1.3;
    checkPortrait(empty,back,&grid,@[],Women);
    assert(!empty.boxes.count && empty.shot!=back.shot);
    empty.cutAt=0;
    checkPortrait(empty,back,&cut,@[],Women);
    assert(!empty.boxes.count && empty.shot!=back.shot);
    checkPortrait(empty,back,&grid,@[],Men);
    assert(!empty.boxes.count);
    t.vote=(UBVote){.confirmed=1};
    t.box=CGRectMake(.05,.2,.29,.6);
    UBPrediction *side=prediction(1.4,@[]);
    checkPortrait(side,back,&grid,@[t],Women);
    assert(side.boxes.count==1 && [side.boxes.firstObject CGRectValue].origin.x>=.339);
    t.box=t.face;
    checkPortrait(empty,back,&grid,@[t],Women);
    assert(!empty.boxes.count);
    UBTrack *small=[UBTrack new];
    small.face=small.box=CGRectMake(.27,.53,.10,.06);
    small.fairHasGender=YES; small.fairFemale=.46;
    small.vote=(UBVote){.confirmed=-1};
    UBPrediction *single=prediction(1.6,@[box]);
    checkPortrait(single,empty,&grid,@[small,t,[UBTrack new]],Women);
    assert(single.weakGroupFace);
    UBPrediction *nextFrame=prediction(1.8,@[]);
    checkPortrait(nextFrame,single,&grid,@[],Women);
    checkIsolatedFace(single,nextFrame);
    assert(!single.boxes.count && !single.tiles.count);
    small.fairFemale=.98;
    single=prediction(1.6,@[box]);
    checkPortrait(single,empty,&grid,@[small,t,[UBTrack new]],Women);
    checkIsolatedFace(single,nextFrame);
    assert(single.boxes.count==1);
    t.vote=(UBVote){0}; t.child=YES;
    checkPortrait(empty,back,&grid,@[t],Women);
    assert(!empty.boxes.count);
    for (int i=2;i<=6;i++) {
        UBPrediction *next=prediction(1+i*.2,@[]);
        checkPortrait(next,back,&grid,@[],Women);
        assert(next.boxes.count==(i<=5));
        back=next;
    }
}

static void testFaceScales(void) {
    assert(wideMaleMatch(.53,.398,.145));
    assert(wideMaleMatch(.65,.066,.049));
    assert(wideMaleMatch(.81,.313,.215));
    assert(wideMaleMatch(.49,.105,.390));
    assert(!wideMaleMatch(.45,.44,.40));
    assert(!wideMaleMatch(.25,.08,.04));
    assert(!wideMaleMatch(.43,.98,.12));
    assert(!wideMaleMatch(.38,.09,.75));
    assert(!wideMaleMatch(.5,.2,NAN));
    assert(speakerMatch(.99,.82,.06,.22));
    assert(speakerMatch(.74,.97,.31,.05));
    assert(!speakerMatch(.99,.45,.06,.06));
    assert(!speakerMatch(.82,.82,.04,.05));
    assert(!speakerMatch(.99,.99,.87,.10));
    assert(!speakerMatch(.99,NAN,.04,.06));
    assert(speakerAgeAgreement(.98,.94,.64,.60,.25,.15));
    assert(!speakerAgeAgreement(.98,.94,.64,.10,.25,.15));
    assert(!speakerAgeAgreement(.98,.94,.64,.60,.25,.02));
    assert(!speakerAgeAgreement(.98,.65,.64,.60,.25,.15));
    assert(!speakerAgeAgreement(.98,.98,.92,.89,.25,.15));
    UBTrack *turned=[UBTrack new], *side=[UBTrack new];
    side.vote=(UBVote){.confirmed=1}; side.supported=5;
    side.wideMale=side.fairHasGender=YES; side.fairFemale=.05; side.yaw=1.1;
    side.box=turned.box=CGRectMake(.03,.08,.91,.85);
    side.face=CGRectMake(.37,.45,.44,.28);
    turned.face=CGRectMake(.50,.45,.36,.25);
    turned.vote=(UBVote){.confirmed=-1};
    turned.fairHasGender=YES; turned.fairFemale=.95;
    assert(turningProfile(side,turned,5.14));
    assert(!turningProfile(side,turned,5.26));
    side.box=side.face;
    turned.box=turned.face;
    turned.yaw=1.2;
    assert(turningProfile(side,turned,5.14));
    turned.yaw=-1.2;
    assert(!turningProfile(side,turned,5.14));
    turned.closeFemale=YES; turned.fairFemale=.93;
    assert(disputedProfile(nil,turned,.87,.86));
    assert(!disputedProfile(nil,turned,.87,.35));
    assert(!disputedProfile(turned,turned,.87,.86));
    turned.fairFemale=.99;
    assert(!disputedProfile(nil,turned,.87,.86));
    turned.face=CGRectMake(.02,.45,.31,.28);
    assert(!turningProfile(side,turned,5.14));
    UBTrack *speaker=[UBTrack new];
    speaker.box=turned.box;
    speaker.face=turned.face;
    turned.fairHasGender=YES;
    assert(sameSpeaker(turned,speaker,.61,.12));
    assert(!sameSpeaker(turned,speaker,.21,.12));
    assert(!sameSpeaker(turned,speaker,.98,.90));
    speaker.face=CGRectOffset(turned.face,.4,0);
    assert(!sameSpeaker(turned,speaker,.90,.05));
}

static void testAgeContinuity(void) {
    UBTrack *t=[UBTrack new];
    t.face=CGRectMake(.62,.50,.20,.12);
    t.vote=(UBVote){.confirmed=-1};
    t.fairHasGender=YES; t.fairFemale=.99;
    t.childChecks=1; t.childPrev1=.10; t.childChecked=1;
    CGRect next=CGRectOffset(t.face,-.02,0);
    assert(continuingFemale(t,next,.91,.39,.58,1.3));
    assert(!continuingFemale(t,next,.02,.39,.58,1.3));
    assert(!continuingFemale(t,next,.91,.83,.15,1.3));
    assert(!continuingFemale(t,CGRectOffset(next,-.40,0),.91,.39,.58,1.3));
    assert(!continuingFemale(t,next,.91,.39,.58,2));
    t.child=YES;
    assert(!continuingFemale(t,next,.91,.39,.58,1.3));
}
static void testLeaningPair(void) {
    CGRect left=CGRectMake(.02,.2,.48,.62), right=CGRectMake(.32,.23,.54,.56);
    CGRect f=CGRectMake(.36,.68,.12,.08);
    assert(sharedFaceGeometry(left,right,f));
    assert(!sharedFaceGeometry(left,left,f));
    assert(!sharedFaceGeometry(left,right,CGRectOffset(f,.21,0)));
    assert(!sharedFaceGeometry(left,right,CGRectOffset(f,0,-.38)));
    assert(!sharedFaceGeometry(left,right,CGRectMake(.4,.68,.04,.05)));
    for (int mirror=0;mirror<2;mirror++) {
        UBTrack *a=[UBTrack new], *b=[UBTrack new];
        a.box=left; b.box=right;
        UBTrack *owner=mirror ? b : a, *partner=mirror ? a : b;
        owner.face=f;
        owner.vote=(UBVote){.confirmed=1}; partner.vote=(UBVote){.confirmed=-1};
        CGFloat edge=mirror ? f.origin.x : CGRectGetMaxX(f);
        a.splitEdge=-edge; b.splitEdge=edge;
        CGRect m=[regions(@[a,b],(Options){Men},1).firstObject rectValue];
        CGRect w=[regions(@[a,b],(Options){Women},1).firstObject rectValue];
        assert(!CGRectIntersectsRect(m,w) && !CGRectIsEmpty(w));
        assert(CGRectContainsPoint(m,CGPointMake(CGRectGetMidX(f),1-CGRectGetMidY(f))));
        assert(CGRectContainsPoint(w,CGPointMake(CGRectGetMidX(partner.box),1-CGRectGetMidY(partner.box))));
    }
}

static void testPortraitLayout(void) {
    CGRect unit=CGRectMake(0,0,1,1), screen=CGRectMake(0,0,402,791);
    CGRect fill=CGRectMake(-21,0,444,791), contents;
    for (int i=0;i<3;i++) {
        CGRect box=CGRectMake(.055*i,0,.89,1);
        CGRect frame=fittedTile(box,fill,screen,&contents);
        assert(CGRectContainsRect(screen,frame) && CGRectContainsRect(unit,contents));
        assert(fabs(frame.size.width-402*.89)<.01 && frame.size.height==791);
        // The clipped tile must sample the same pixels as the original.
        assert(fabs(frame.origin.x-(fill.origin.x+444*(box.origin.x+.89*contents.origin.x)))<.01);
        assert(fabs(frame.size.width-444*.89*contents.size.width)<.01);
        assert(CGRectContainsPoint(frame,CGPointMake(201,320)));
    }
    CGRect small=CGRectMake(.25,.125,.25,.5);
    CGRect frame=fittedTile(small,fill,screen,&contents);
    assert(CGRectEqualToRect(frame,CGRectMake(90,98.875,111,395.5)));
    assert(CGRectEqualToRect(contents,unit));
    assert(CGRectIsEmpty(fittedTile(unit,fill,screen,&contents)));
    assert(CGRectIsEmpty(fittedTile(unit,screen,screen,&contents)));
    assert(CGRectIsEmpty(fittedTile(CGRectMake(0,0,.04,1),fill,screen,&contents)));
    assert(CGRectIsEmpty(fittedTile(small,fill,CGRectZero,&contents)));
}

static void testTurnSearch(void) {
    UBTrack *back=[UBTrack new];
    back.box=CGRectMake(.31,.03,.25,.44);
    back.vote=(UBVote){.confirmed=1};
    back.fromFace=back.fairHasGender=YES;
    back.fairFemale=.99;
    back.checked=back.childChecked=10;
    CGSize size=CGSizeMake(402,714);
    assert(disputedBack(back,size,10.5));
    assert(!disputedBack(back,size,11.7));
    back.fairFemale=.3;
    assert(!disputedBack(back,size,10.5));
    back.fairFemale=.99;
    back.box=CGRectMake(.20,.03,.60,.44);
    assert(!disputedBack(back,size,10.5));
    UBTrack *old=[UBTrack new], *near=[UBTrack new];
    old.face=CGRectMake(.46,.64,.12,.08);
    old.box=CGRectMake(.32,.44,.44,.31);
    old.vote=(UBVote){.confirmed=-1,.candidate=-1};
    old.fairHasGender=YES;
    old.fairFemale=.98;
    old.seen=10;
    old.supported=9.0;
    assert(canRemeasureTurn(old,10.16));
    assert(!canRemeasureTurn(old,10.5));
    assert(!canRemeasureTurn(old,9.95));
    old.face=CGRectZero;
    assert(!canRemeasureTurn(old,10.16));
    old.fromFace=YES;
    assert(canRemeasureTurn(old,10.16));
    old.seen=10.6;
    assert(!canRemeasureTurn(old,10.7)); // local measurements do not renew support
    old.supported=10.6;
    old.childFirm=YES;
    assert(!canRemeasureTurn(old,10.7));
    old.childFirm=NO;
    old.vote=(UBVote){.confirmed=-1,.candidate=1};
    assert(!canRemeasureTurn(old,10.7));
    near.box=CGRectMake(.10,.1,.4,.32);
    assert(isolatedTurn(old.box,@[near]));
    near.box=CGRectMake(.65,.55,.09,.08);
    assert(!isolatedTurn(old.box,@[near]));
    near.box=CGRectMake(.10,.25,.5,.5);
    assert(!isolatedTurn(old.box,@[near]));
}

static void testProfileContinuity(void) {
    UBTrack *side=[UBTrack new];
    side.face=CGRectMake(.54,.48,.08,.045);
    side.box=CGRectMake(.45,.27,.25,.27);
    side.yaw=1.2;
    assert(profileWithTorso(side,CGSizeMake(402,714)));
    assert(!profileWithTorso(side,CGSizeMake(200,355)));
    side.box=side.face;
    assert(!profileWithTorso(side,CGSizeMake(402,714)));
    side.box=CGRectMake(.15,.27,.25,.27);
    assert(!profileWithTorso(side,CGSizeMake(402,714)));
    assert(profileAgreement(.99,.04,.96,.06,.02));
    assert(!profileAgreement(.99,.04,.68,.06,.02));
    assert(!profileAgreement(.99,.04,.96,.06,.82));
    assert(!profileAgreement(.99,.04,.96,.72,.02));
    assert(!profileAgreement(.99,.04,NAN,.06,.02));
    UBTrack *a=[UBTrack new], *b=[UBTrack new];
    a.face=CGRectMake(.440,.359,.189,.335);
    b.face=CGRectMake(.457,.392,.172,.305);
    a.vote=(UBVote){.confirmed=-1};
    a.closeFemale=YES;
    a.closeFemaleAt=a.seen=b.childChecked=10;
    a.fairHasGender=b.fairHasGender=YES;
    a.fairFemale=b.fairFemale=.997;
    a.yaw=-1.15; b.yaw=-1.10;
    a.roll=.56; b.roll=.68;
    assert(sameFemaleProfile(a,b,10.08));
    b.yaw=1.10; assert(!sameFemaleProfile(a,b,10.08)); b.yaw=-1.10;
    b.child=YES; assert(!sameFemaleProfile(a,b,10.08)); b.child=NO;
    b.fairFemale=.3; assert(!sameFemaleProfile(a,b,10.08)); b.fairFemale=.99;
    assert(!sameFemaleProfile(a,b,10.4));
    a.seen=b.childChecked=10.88;
    assert(!sameFemaleProfile(a,b,10.9));
    a.closeFemaleAt=10.88;
    b.face=CGRectOffset(b.face,.30,0);
    assert(!sameFemaleProfile(a,b,10.9));
}

static void testCloseUps(void) {
    CGRect screen=CGRectMake(0,0,448,448);
    // Start directly on a cropped face with no previous track. Test the
    // displayed tile, not just the presence of a detector result.
    unsigned epoch=900;
    for (int subject=Women;subject<=Men;subject++) {
        NSString *file=subject==Women ? @"face.jpg" : @"face2.png";
        CIImage *im=[CIImage imageWithContentsOfURL:[NSURL fileURLWithPath:file]];
        CGFloat side=448*(subject==Women ? 1.70 : 1.50);
        CGFloat offset=(448-side)/2;
        CGAffineTransform zoom=CGAffineTransformMake(side/im.extent.size.width,0,0,
            side/im.extent.size.height,offset,offset);
        CIImage *frame=[[im imageByApplyingTransform:zoom] imageByCroppingToRect:screen];
        for (int mode=Women;mode<=Men;mode++) for (int faces=0;faces<=1;faces++) {
            Options o={.mode=mode,.style=Strong,.faces=faces};
            testTime=++epoch;
            NSArray *boxes=detect(frame,o,epoch,NO);
            BOOL covered=NO;
            for (NSValue *box in boxes) {
                CGRect contents;
                CGRect tile=fittedTile(box.rectValue,screen,screen,&contents);
                covered |= CGRectContainsPoint(tile,CGPointMake(224,224));
            }
            assert(covered==(mode==subject));
            if (mode!=subject) assert(!boxes.count);
        }
    }
    assert(!largeCroppedFace(fixture(nil,0)));
    testTime=0;
}

int main(void) {
    @autoreleasepool { testLeaningPair(); }
    testPortraitLayout();
    @autoreleasepool { testTimeline(); testAgeContinuity(); testPortrait(); testBodyGaps(); testPairTurn(); testEntry(); }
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
        testFaceScales();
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
            // Even identical backgrounds must not carry a decision across
            // an independently measured decoder boundary.
            for (int j=0;j<4;j++) {
                testTime=132+pass+j*.04;
                testScore=(pass^(j%2)) ? .99 : .01;
                UBFrameInfo info={.voiceFemale=pass ? .99 : .01, .cut=j>0};
                assert(analyzeWithGrid(sample,o,605+pass,NO,NO,NO,info).count==(j%2==0));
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
        // The feet are below the screen. A skipped detector tick after a
        // turn must preserve the vote, not just the cached drawing.
        for (int pass=0;pass<2;pass++) {
            o.mode=pass ? Men : Women;
            CIImage *im=pass ? other : sample;
            for (int i=0;i<9;i++) {
                testTime=198+pass*1.5+i*.15;
                simulateMiss=i==4;
                testBody=i<2 || simulateMiss ? CGRectZero : CGRectMake(.16,.02,.66,.82);
                testBodyScore=.5;
                NSArray *boxes=detect(im,o,170+pass,NO);
                UBTrack *t=videoTracks.firstObject;
                assert(boxes.count==1 && t.vote.confirmed==(pass ? 1 : -1));
                if (simulateMiss) assert(t.fromFace && t.misses==1);
                if (i==3) {
                    UBGrid changed=*(const UBGrid *)t.reference.bytes;
                    for (int y=0;y<24;y++) for (int x=0;x<24;x++)
                        for (int c=0;c<3;c++) changed.pixel[y][x][c]^=128;
                    assert(!croppedTorsoPresent(t,&changed,testTime+.15));
                    assert(!croppedTorsoPresent(t,t.reference.bytes,testTime+.4));
                    CGRect b=t.measuredBody;
                    t.measuredBody=CGRectOffset(b,-.16,0);
                    assert(!croppedTorsoPresent(t,t.reference.bytes,testTime+.15));
                    t.measuredBody=b;
                }
            }
            testBody=CGRectZero;
            testBodyScore=NAN;
            assert(!detect(fixture(nil,0),o,170+pass,NO).count);
        }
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
        testTurnSearch();
        testProfileContinuity();
        testCloseUps();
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
        assert(ubvFuseScore(.30,.90)<.20);
        assert(ubvFuseScore(.70,.10)>.80);
        assert(ubvFuseScore(.50,.99)==.50);
        assert(ubvFuseScore(.95,.90)==.95);
        assert(ubvFuseScore(.04,.05)==.04);
        assert(ubvFuseScore(.04,.35)==.04);
        assert(ubvFuseScore(.04,.49)==.04);
        assert(ubvFuseScore(.30,NAN)==.30);
        assert(ubvFuseScore(.999,.01)>=.999);
        assert(ubvFuseScore(.001,.99)<=.001);
        UBTrack *speaker=[UBTrack new];
        speaker.voiceFemale=.10; speaker.hasVoice=YES;
        assert(!ubvMaleSupport(speaker));
        speaker.fairHasGender=YES; speaker.fairFemale=.92;
        assert(!ubvMaleSupport(speaker));
        speaker.fairFemale=.12;
        assert(ubvMaleSupport(speaker));
        speaker.voiceFemale=.49;
        assert(!ubvMaleSupport(speaker));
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
        personRefCount=personRefNext=0;
        personRefRemember(&sp,-1,YES,100);
        UBPersonRef *mem=personRefBest(&sp,110,NULL);
        assert(mem && mem->label==-1 && mem->voice);
        assert(personRefBest(&sp,131,NULL)==NULL);
        printf(" errors=%d\n",errors);
        return errors!=0;
    }
}
