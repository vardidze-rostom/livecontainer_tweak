#pragma once
@interface UBPrediction : NSObject
@property double pts;
@property CGSize size;
@property(nonatomic,strong) NSArray *boxes, *tiles;
@end
@implementation UBPrediction
@end

// Treat each region independently. An occupied frame can still be missing
// a second person. Only bridge longer gaps with evidence on both sides.
static BOOL matchesRegion(NSArray<NSValue *> *boxes, CGRect region) {
    for (NSValue *box in boxes)
        if (overlap(box.CGRectValue,region)>.32) return YES;
    return NO;
}

static UBPrediction *predictionAt(NSArray<UBPrediction *> *results,double position) {
    UBPrediction *nearest=nil;
    for (UBPrediction *r in results) {
        double distance=fabs(r.pts-position);
        if (distance<=.12 && (!nearest || distance<fabs(nearest.pts-position))) nearest=r;
    }
    if (!nearest || nearest.boxes.count!=nearest.tiles.count) return nil;
    NSMutableArray *boxes=nil,*tiles=nil;
    for (UBPrediction *r in results) {
        double lead=r.pts-position;
        if (lead<=0 || lead>.25 || r==nearest || !CGSizeEqualToSize(r.size,nearest.size)) continue;
        for (NSUInteger i=0;i<r.tiles.count;i++) {
            CGRect region=[r.boxes[i] CGRectValue];
            if (matchesRegion(boxes ?: nearest.boxes,region)) continue;
            BOOL supported=lead<=.125;
            if (!supported) {
                for (UBPrediction *other in results) {
                    double delta=other.pts-position;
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
