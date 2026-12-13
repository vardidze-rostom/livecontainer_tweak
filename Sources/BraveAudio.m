#import "MusicFilter.h"
#import <UIKit/UIKit.h>
#import <WebKit/WebKit.h>
#import <objc/runtime.h>
#import "BraveScript.h"

static dispatch_queue_t filterQueue;
static id<MKDeepFilterModel> model;
static WKContentWorld *world;
static BOOL enabled;
static char handlerKey;
static char scriptKey;
static NSHashTable<WKWebView *> *trackedViews;
static NSHashTable<WKWebView *> *visibleViews;
static NSHashTable<WKWebView *> *filteredViews;

BOOL LCBraveIsFiltering(void) {
    for (WKWebView *web in visibleViews) {
        if ([filteredViews containsObject:web]) return YES;
    }
    return NO;
}

@interface LCWebAudio : NSObject <WKScriptMessageHandlerWithReply>
@end

@implementation LCWebAudio {
    id<MKDeepFilterSession> _session;
    NSNumber *_stream;
}

- (void)userContentController:(__unused WKUserContentController *)controller
     didReceiveScriptMessage:(WKScriptMessage *)message
                replyHandler:(void (^)(id, NSString *))reply {
    if ([message.body isEqual:@"output"]) {
        MKLogStr(@"Brave filtered PCM written to Web Audio");
        reply(nil, nil);
        return;
    }
    if ([message.body isKindOfClass:NSString.class]) {
        MKLogStr([@"Brave context: " stringByAppendingString:message.body]);
        reply(nil, nil);
        return;
    }
    if (!enabled || ![message.body isKindOfClass:NSDictionary.class]) {
        reply(nil, nil);
        return;
    }
    NSString *encoded = message.body[@"data"];
    NSNumber *stream = message.body[@"stream"];
    dispatch_async(filterQueue, ^{
        NSData *data = [[NSData alloc] initWithBase64EncodedString:encoded options:0];
        if (![self->_stream isEqual:stream]) {
            self->_stream = stream;
            self->_session = [model makeSessionAndReturnError:NULL];
        }
        NSMutableData *stereo = [NSMutableData dataWithLength:data.length * 2];
        const float *input = data.bytes;
        float *samples = stereo.mutableBytes;
        for (NSUInteger i = 0; i < data.length / sizeof(float); i++) {
            samples[2*i] = samples[2*i+1] = input[i];
        }
        NSData *result = [self->_session pushStereo:stereo error:NULL];
        NSMutableData *mono = [NSMutableData dataWithLength:result.length / 2];
        samples = mono.mutableBytes;
        input = result.bytes;
        for (NSUInteger i = 0; i < mono.length / sizeof(float); i++) samples[i] = input[2*i];
        NSString *output = [mono base64EncodedStringWithOptions:0];
        dispatch_async(dispatch_get_main_queue(), ^{ reply(output, nil); });
    });
}
@end

@interface LCYouTubeAudio : NSObject <WKScriptMessageHandlerWithReply>
@end

@implementation LCYouTubeAudio {
    BOOL _busy;
}

- (void)userContentController:(__unused WKUserContentController *)controller
     didReceiveScriptMessage:(WKScriptMessage *)message
                replyHandler:(void (^)(id, NSString *))reply {
    WKSecurityOrigin *origin = message.frameInfo.securityOrigin;
    if (!enabled || !message.frameInfo.mainFrame ||
        ![origin.protocol isEqualToString:@"https"] || ![origin.host isEqualToString:@"m.youtube.com"]) {
        reply(nil, nil);
        return;
    }
    id body = message.body;
    if ([body isKindOfClass:NSString.class] && [body length] < 60) {
        MKLogStr([@"Brave YouTube: " stringByAppendingString:body]);
        reply(nil, nil);
        return;
    }
    NSString *encoded = [body isKindOfClass:NSDictionary.class] ? body[@"data"] : nil;
    if (_busy || ![encoded isKindOfClass:NSString.class] || !encoded.length || encoded.length > 2048000) {
        reply(nil, nil);
        return;
    }
    _busy = YES;
    dispatch_async(filterQueue, ^{
        NSData *data = [[NSData alloc] initWithBase64EncodedString:encoded options:0];
        NSUInteger count = data.length / sizeof(float);
        NSString *output;
        if (count && !(data.length % sizeof(float))) {
            // A standalone DeepFilterNet segment with the bundled model loses three
            // 480-frame hops to lookahead and delay compensation. Flush with zeros.
            NSUInteger padded = ((count + 479) / 480) * 480 + 1440;
            NSMutableData *stereo = [NSMutableData dataWithLength:padded * 2 * sizeof(float)];
            const float *input = data.bytes;
            float *samples = stereo.mutableBytes;
            for (NSUInteger i = 0; i < count; i++) {
                float value = isfinite(input[i]) ? fminf(1, fmaxf(-1, input[i])) : 0;
                samples[2*i] = samples[2*i+1] = value;
            }
            id<MKDeepFilterSession> session = [model makeSessionAndReturnError:NULL];
            NSMutableData *result = [NSMutableData data];
            NSError *error;
            for (NSUInteger offset = 0; offset < padded; offset += 4800) {
                NSUInteger length = MIN(4800, padded - offset);
                NSData *chunk = [stereo subdataWithRange:NSMakeRange(offset * 2 * sizeof(float), length * 2 * sizeof(float))];
                NSData *processed = [session pushStereo:chunk error:&error];
                if (!processed) break;
                [result appendData:processed];
            }
            if (error) MKLogStr([@"Brave YouTube DSP: " stringByAppendingString:error.localizedDescription]);
            NSUInteger frames = result.length / (2 * sizeof(float));
            if (frames < count) MKLogStr([NSString stringWithFormat:@"Brave YouTube DSP: %lu of %lu frames", (unsigned long)frames, (unsigned long)count]);
            if (frames >= count) {
                NSMutableData *mono = [NSMutableData dataWithLength:count * sizeof(float)];
                samples = mono.mutableBytes;
                input = result.bytes;
                for (NSUInteger i = 0; i < count; i++) samples[i] = input[2*i];
                output = [mono base64EncodedStringWithOptions:0];
            }
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_busy = NO;
            reply(enabled ? output : nil, nil);
        });
    });
}

@end

static void LCAddYouTubeScript(WKUserContentController *controller) {
    for (WKUserScript *script in controller.userScripts) {
        if ([script.source isEqualToString:LCBraveYouTube]) return;
    }
    [controller addUserScript:[[WKUserScript alloc] initWithSource:LCBraveYouTube
        injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:YES]];
}

static void LCConfigureBrowser(WKWebViewConfiguration *configuration) {
    WKUserContentController *controller = configuration.userContentController;
    LCAddYouTubeScript(controller);
    objc_setAssociatedObject(controller, &scriptKey, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static void LCRegisterBrowserHandlers(WKUserContentController *controller) {
    if (objc_getAssociatedObject(controller, &handlerKey)) return;
    LCWebAudio *handler = [LCWebAudio new];
    [controller addScriptMessageHandlerWithReply:handler contentWorld:world name:@"lcMusic"];
    [controller addScriptMessageHandlerWithReply:[LCYouTubeAudio new]
        contentWorld:WKContentWorld.pageWorld name:@"lcYouTubeAudio"];
    objc_setAssociatedObject(controller, &handlerKey, handler, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

@interface WKWebView (LCBraveAudio)
- (instancetype)lc_braveInitWithFrame:(CGRect)frame configuration:(WKWebViewConfiguration *)configuration
    __attribute__((objc_method_family(init)));
@end

@implementation WKWebView (LCBraveAudio)
- (instancetype)lc_braveInitWithFrame:(CGRect)frame configuration:(WKWebViewConfiguration *)configuration {
    LCConfigureBrowser(configuration);
    return [self lc_braveInitWithFrame:frame configuration:configuration];
}
@end

static void (*LCOriginalRemoveUserScripts)(WKUserContentController *, SEL);

static void LCBrowserRemoveUserScripts(WKUserContentController *controller, SEL selector) {
    LCOriginalRemoveUserScripts(controller, selector);
    if (objc_getAssociatedObject(controller, &scriptKey)) LCAddYouTubeScript(controller);
}

static WKNavigation *(*LCOriginalLoadRequest)(WKWebView *, SEL, NSURLRequest *);

static WKNavigation *LCBrowserLoadRequest(WKWebView *web, SEL selector, NSURLRequest *request) {
    LCConfigureBrowser(web.configuration);
    return LCOriginalLoadRequest(web, selector, request);
}

void LCInstallBraveAudio(void) {
    world = [WKContentWorld worldWithName:@"LCMusicFilter"];
    trackedViews = [NSHashTable weakObjectsHashTable];
    filterQueue = dispatch_queue_create("lc.music.web", DISPATCH_QUEUE_SERIAL);
    // Arm only the foreground tab. A visibility change alone could be a
    // switch to another tab and must never start background playback.
    for (NSNotificationName name in @[UIApplicationWillResignActiveNotification,
                                    UIApplicationDidEnterBackgroundNotification,
                                    UIApplicationDidBecomeActiveNotification]) {
        [NSNotificationCenter.defaultCenter addObserverForName:name object:nil queue:NSOperationQueue.mainQueue
            usingBlock:^(NSNotification *event) {
                if (!enabled) return;
                BOOL leaving = [event.name isEqual:UIApplicationWillResignActiveNotification];
                NSString *js = [event.name isEqual:UIApplicationDidEnterBackgroundNotification] ?
                    @"globalThis.lcYouTubeBackground?.(2)" : leaving ? @"globalThis.lcYouTubeBackground?.(true)" : @"globalThis.lcYouTubeBackground?.(false)";
                for (WKWebView *tab in (leaving ? visibleViews : trackedViews).allObjects)
                    if ([tab.URL.host isEqual:@"m.youtube.com"])
                        [tab evaluateJavaScript:js inFrame:nil inContentWorld:WKContentWorld.pageWorld completionHandler:nil];
            }];
    }
    Method initializer = class_getInstanceMethod(WKWebView.class, @selector(initWithFrame:configuration:));
    Method replacement = class_getInstanceMethod(WKWebView.class, @selector(lc_braveInitWithFrame:configuration:));
    if (initializer && replacement) method_exchangeImplementations(initializer, replacement);
    Method remove = class_getInstanceMethod(WKUserContentController.class, @selector(removeAllUserScripts));
    if (remove) {
        LCOriginalRemoveUserScripts = (void *)method_getImplementation(remove);
        method_setImplementation(remove, (IMP)LCBrowserRemoveUserScripts);
    }
    Method method = class_getInstanceMethod(WKWebView.class, @selector(loadRequest:));
    if (method) {
        LCOriginalLoadRequest = (void *)method_getImplementation(method);
        method_setImplementation(method, (IMP)LCBrowserLoadRequest);
    }
}

static void LCInspectWebViews(UIView *view) {
    if (view.hidden || view.alpha == 0) return;
    if (![view isKindOfClass:WKWebView.class]) {
        for (UIView *child in view.subviews) LCInspectWebViews(child);
        return;
    }
    WKWebView *web = (WKWebView *)view;
    [trackedViews addObject:web];
    [visibleViews addObject:web];
    NSHashTable *results = filteredViews;
    LCConfigureBrowser(web.configuration);
    LCRegisterBrowserHandlers(web.configuration.userContentController);
#if LC_BRAVE_MEDIA_PROBE
    [web evaluateJavaScript:LCBraveMediaProbe inFrame:nil inContentWorld:WKContentWorld.pageWorld
        completionHandler:^(__unused id value, NSError *error) {
            if (error) MKLogStr([NSString stringWithFormat:@"Brave media probe error %ld", (long)error.code]);
        }];
#endif
    if ([web.URL.host isEqualToString:@"m.youtube.com"]) {
        NSString *youtube = [@"globalThis.lcYouTubeEnabled = true;\n" stringByAppendingString:LCBraveYouTube];
        [web evaluateJavaScript:youtube inFrame:nil inContentWorld:WKContentWorld.pageWorld
            completionHandler:^(id value, NSError *error) {
                if (error) MKLogStr([@"Brave YouTube JS: " stringByAppendingString:error.localizedDescription]);
                if (!error && ([value isEqual:@"filtered watch"] || [value isEqual:@"filtered shorts"]))
                    [results addObject:web];
                else [results removeObject:web];
            }];
    }
    NSString *script = [@"globalThis.lcEnabled = true;\n" stringByAppendingString:LCBraveScript];
    [web evaluateJavaScript:script inFrame:nil inContentWorld:world completionHandler:^(id value, NSError *error) {
        static NSString *lastStatus;
        NSString *status = error ? @"error" : value;
        if ([status isEqual:@"youtube"]) return;
        if ([status isEqual:@"filtered"]) [results addObject:web];
        else [results removeObject:web];
        if ([lastStatus isEqual:status]) return;
        lastStatus = status;
        if (error) MKLogStr([NSString stringWithFormat:@"Brave script error %ld", (long)error.code]);
        else if ([value isKindOfClass:NSString.class]) MKLogStr([@"Brave audio: " stringByAppendingString:value]);
    }];
}

static void LCScanBrowser(void) {
    [visibleViews removeAllObjects];
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if ([scene isKindOfClass:UIWindowScene.class] && scene.activationState == UISceneActivationStateForegroundActive)
            for (UIWindow *window in ((UIWindowScene *)scene).windows) {
                if (window.windowLevel == UIWindowLevelNormal || window.isKeyWindow) LCInspectWebViews(window);
            }
    }
}

void LCBraveSetEnabled(BOOL on) {
    static NSTimer *timer;
    enabled = on;
    visibleViews = [NSHashTable weakObjectsHashTable];
    filteredViews = [NSHashTable weakObjectsHashTable];

    [timer invalidate];
    if (!on) {
        for (WKWebView *web in trackedViews.allObjects) {
            [web evaluateJavaScript:@"globalThis.lcYouTubeEnabled = false; globalThis.lcYouTube?.(false)"
                            inFrame:nil inContentWorld:WKContentWorld.pageWorld completionHandler:nil];
            [web evaluateJavaScript:@"globalThis.lcEnabled = false; globalThis.lcFilter?.()"
                            inFrame:nil inContentWorld:world completionHandler:nil];
        }
        [trackedViews removeAllObjects];
        return;
    }
    dispatch_async(filterQueue, ^{
        if (!model) model = LCLoadModel();
        dispatch_async(dispatch_get_main_queue(), ^{
            if (!enabled || !model || timer.valid) return;
            LCScanBrowser();
            timer = [NSTimer scheduledTimerWithTimeInterval:0.4 repeats:YES block:^(__unused NSTimer *tick) {
                LCScanBrowser();
            }];
        });
    });
}
