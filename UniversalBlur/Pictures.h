// Included by Blur.m after the shared analysis and rendering functions.
@interface UBPicture : NSObject
@property(nonatomic,weak) CALayer *host;
@property(nonatomic,strong) id source;
@property(nonatomic,strong) CALayer *overlay;
@property CGRect bounds;
@property double lastVisible;

@end
@implementation UBPicture
@end

static NSMapTable<CALayer *,UBPicture *> *pictures;
static BOOL scanning;
static unsigned pictureEpoch;
static NSUInteger outstanding;

static void webScript(NSString *js) {
    [web evaluateJavaScript:js inFrame:nil inContentWorld:WKContentWorld.defaultClientWorld completionHandler:nil];
}

static void prepareWeb(void) {
    webScript([[NSString alloc] initWithBytes:UniversalBlur_Media_js length:UniversalBlur_Media_js_len encoding:NSUTF8StringEncoding]);
}

static void clearPhotos(void) {
    pictureEpoch++;
    scanning=NO;
    if (web) webScript(@"globalThis.ubMedia?.clearPhotos()");
    for (UBPicture *p in pictures.objectEnumerator) [p.overlay removeFromSuperlayer];
    [pictures removeAllObjects];
}

static void clearPictures(void) {
    clearPhotos();
    if (web) webScript(@"globalThis.ubMedia?.reset()");
}

static void paintWeb(NSString *method, NSInteger key, NSArray *boxes, CGFloat x, CGFloat y) {
    NSMutableArray *rects=[NSMutableArray new];
    for (NSValue *v in boxes) {
        CGRect r=v.CGRectValue;
        [rects addObject:@[@(r.origin.x),@(r.origin.y),@(r.size.width),@(r.size.height)]];
    }
    NSData *data=[NSJSONSerialization dataWithJSONObject:rects options:0 error:nil];
    NSString *json=[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    webScript([NSString stringWithFormat:@"globalThis.ubMedia?.%@(%ld,%@,%d,%f,%f)",method,(long)key,json,6+opt.strength*6,x,y]);
}

static void processPicture(CGImageRef source, BOOL native, void (^done)(NSArray *,NSArray *)) {
    Options o=opt;
    unsigned token=pictureEpoch;
    CGImageRetain(source);
    outstanding++;
    dispatch_async(worker, ^{ @autoreleasepool {
        if (!ci) ci=[CIContext contextWithOptions:@{kCIContextCacheIntermediates:@NO}];
        CIImage *im=[CIImage imageWithCGImage:source];
        NSArray *boxes=analyze(im,o,0,NO,YES);
        NSArray *tiles=native ? render(im,boxes,o) : nil;
        CGImageRelease(source);
        dispatch_async(dispatch_get_main_queue(), ^{
            outstanding--;
            if (token==pictureEpoch) done(boxes,tiles);
        });
    }});
}

// WK snapshots are restricted to the visible image rect. They allow thumbnails
// from other origins without network requests or reading cross-origin canvas.
static void scanWeb(void) {
    if (scanning || outstanding) return;
    scanning=YES;
    unsigned token=pictureEpoch;
    NSString *scan=NSProcessInfo.processInfo.thermalState>=NSProcessInfoThermalStateSerious ?
        @"globalThis.ubMedia ? ubMedia.scan(false) : false" : @"globalThis.ubMedia ? ubMedia.scan() : false";
    [web evaluateJavaScript:scan inFrame:nil inContentWorld:WKContentWorld.defaultClientWorld completionHandler:^(id obj,NSError *error){
        if (token!=pictureEpoch) return;
        if ([obj isKindOfClass:NSArray.class] && [obj count]==9) {
            NSArray *a=obj;
            scanning=NO;
            NSData *jpeg=[[NSData alloc] initWithBase64EncodedString:a[8] options:0];
            UIImage *img=[UIImage imageWithData:jpeg];
            if (img.CGImage) processPicture(img.CGImage,NO,^(NSArray *boxes,NSArray *tiles){
                paintWeb(@"prefetched",[a[0] integerValue],boxes,0,0);
            });
            return;
        }
        if (![obj isKindOfClass:NSArray.class] || [obj count]!=8) {
            scanning=NO;
            if (error || [obj isEqual:@NO]) prepareWeb();
            return;
        }
        NSArray *a=obj;
        CGFloat x=[a[1] doubleValue],y=[a[2] doubleValue],scale=web.bounds.size.width/MAX(1,[a[5] doubleValue]);
        CGRect frame=CGRectMake(x*scale,y*scale+web.scrollView.adjustedContentInset.top,[a[3] doubleValue]*scale,[a[4] doubleValue]*scale);
        CGRect sample=CGRectMake(frame.origin.x,frame.origin.y+[a[6] doubleValue]*scale,frame.size.width,[a[7] doubleValue]*scale);
        CGRect clip=CGRectIntersection(sample,web.bounds);
        if (CGRectIsEmpty(clip) || clip.size.height<12 || clip.size.width<12) { scanning=NO; return; }
        WKSnapshotConfiguration *config=[WKSnapshotConfiguration new];
        config.rect=clip;
        config.snapshotWidth=@(MIN(320,clip.size.width));
        config.afterScreenUpdates=YES;
        [web takeSnapshotWithConfiguration:config completionHandler:^(UIImage *img,NSError *err){
            if (token!=pictureEpoch) return;
            scanning=NO;
            if (!img.CGImage) return;
            processPicture(img.CGImage,NO,^(NSArray *boxes,NSArray *tiles){
                NSMutableArray *adjusted=[NSMutableArray new];
                for (NSValue *b in boxes) {
                    CGRect r=b.CGRectValue;
                    r.origin.x=(clip.origin.x-frame.origin.x+r.origin.x*clip.size.width)/frame.size.width;
                    r.origin.y=(clip.origin.y-frame.origin.y+r.origin.y*clip.size.height)/frame.size.height;
                    r.size.width*=clip.size.width/frame.size.width;
                    r.size.height*=clip.size.height/frame.size.height;
                    [adjusted addObject:[NSValue valueWithCGRect:r]];
                }
                paintWeb(@"photo",[a[0] integerValue],adjusted,x,y);
            });
        }];
    }];
}

static void collectPictures(CALayer *layer, UIWindow *window, NSMutableArray *found, NSMutableArray *nearby) {
    if (layer.hidden || layer.opacity<.01 || layer==cover || layer==button.layer ||
        layer==active || [layer.name isEqual:@"UBPicture"]) return;
    CGRect rect=[layer convertRect:layer.bounds toLayer:window.layer];
    BOOL visible=CGRectIntersectsRect(rect,window.bounds);
    BOOL near=!visible && CGRectIntersectsRect(rect,CGRectInset(window.bounds,0,-.65*window.bounds.size.height));
    if (!visible && !near && layer.masksToBounds) return;
    if ((visible || (near && rect.size.width>=90 && rect.size.height>=80)) && rect.size.width>=30 && rect.size.height>=30) {
        id source=layer.contents;
        if (source && CFGetTypeID((__bridge CFTypeRef)source)==CGImageGetTypeID() &&
            CGImageGetWidth((__bridge CGImageRef)source)>=32 && CGImageGetHeight((__bridge CGImageRef)source)>=32)
            [(visible ? found : nearby) addObject:layer];
    }
    for (CALayer *sub in layer.sublayers) collectPictures(sub,window,found,nearby);
}

static void displayPicture(UBPicture *p, NSArray *boxes, NSArray *tiles) {
    CALayer *host=p.host;
    if (!tiles.count || host.contents!=p.source || !CGRectEqualToRect(host.bounds,p.bounds)) return;
    CGFloat width=CGImageGetWidth((__bridge CGImageRef)p.source), height=CGImageGetHeight((__bridge CGImageRef)p.source);
    CGSize size=host.bounds.size;
    CGRect image=CGRectMake(0,0,size.width,size.height);
    if ([host.contentsGravity isEqual:kCAGravityResizeAspectFill] || [host.contentsGravity isEqual:kCAGravityResizeAspect]) {
        CGFloat sx=size.width/width,sy=size.height/height;
        CGFloat scale=[host.contentsGravity isEqual:kCAGravityResizeAspectFill]?MAX(sx,sy):MIN(sx,sy);
        image=CGRectMake((size.width-width*scale)/2,(size.height-height*scale)/2,width*scale,height*scale);
    }
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    CALayer *group=[CALayer layer]; group.name=@"UBPicture"; group.frame=host.bounds;
    group.masksToBounds=YES; group.cornerRadius=host.cornerRadius;
    for (NSUInteger i=0;i<tiles.count;i++) {
        CGRect r=[boxes[i] CGRectValue];
        CALayer *tile=[CALayer layer];
        tile.frame=CGRectMake(image.origin.x+r.origin.x*image.size.width,image.origin.y+r.origin.y*image.size.height,r.size.width*image.size.width,r.size.height*image.size.height);
        tile.contents=tiles[i]; tile.cornerRadius=5; tile.masksToBounds=YES;
        [group addSublayer:tile];
    }
    [host insertSublayer:group atIndex:0]; p.overlay=group;
    [CATransaction commit];
}

static void scanPictures(UIWindow *window) {
    if (!pictures) pictures=[NSMapTable weakToStrongObjectsMapTable];
    NSMutableArray *found=[NSMutableArray new];
    NSMutableArray *nearby=[NSMutableArray new];
    collectPictures(window.layer,window,found,nearby);
    [found sortUsingComparator:^NSComparisonResult(CALayer *a,CALayer *b){
        return [@(b.bounds.size.width*b.bounds.size.height) compare:@(a.bounds.size.width*a.bounds.size.height)];
    }];
    if (NSProcessInfo.processInfo.thermalState<NSProcessInfoThermalStateSerious)
        [found addObjectsFromArray:nearby];
    for (CALayer *host in pictures.keyEnumerator.allObjects) {
        UBPicture *p=[pictures objectForKey:host];
        if ([found containsObject:host]) p.lastVisible=CACurrentMediaTime();
        if (p.source!=host.contents || !CGRectEqualToRect(host.bounds,p.bounds) || CACurrentMediaTime()-p.lastVisible>2 || (pictures.count>40 && ![found containsObject:host])) {
            [p.overlay removeFromSuperlayer];
            [pictures removeObjectForKey:host];
        }
    }
    for (CALayer *host in found) {
        if (outstanding>=(active ? 1 : 2)) break;
        if ([pictures objectForKey:host]) continue;
        UBPicture *p=[UBPicture new]; p.lastVisible=CACurrentMediaTime(); p.host=host; p.source=host.contents; p.bounds=host.bounds;
        [pictures setObject:p forKey:host];
        processPicture((__bridge CGImageRef)p.source,YES,^(NSArray *boxes,NSArray *tiles){
            if (p.host && [pictures objectForKey:p.host]==p) displayPicture(p,boxes,tiles);
        });
    }
}
