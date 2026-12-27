#import "MusicFilter.h"

#import <AVFoundation/AVFoundation.h>
#import <UIKit/UIKit.h>
#import <dlfcn.h>
#import <os/log.h>

static NSString *const LCEnabledKey = @"LCMusicFilter.enabled";
static void (*LCSetAudioEnabled)(BOOL);

void MKLogStr(NSString *message) {
    os_log_with_type(OS_LOG_DEFAULT, OS_LOG_TYPE_DEFAULT,
                     "[LCMusicFilter] %{public}@", message);
    static dispatch_queue_t logQueue;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        logQueue = dispatch_queue_create("lc.music.log", DISPATCH_QUEUE_SERIAL);
    });
    dispatch_async(logQueue, ^{
        NSURL *documents = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory
                                                             inDomains:NSUserDomainMask].firstObject;
        NSURL *url = [documents URLByAppendingPathComponent:@"LCMusicFilter.log"];
        if (!url) return;
        NSData *data = [[message stringByAppendingString:@"\n"] dataUsingEncoding:NSUTF8StringEncoding];
        NSNumber *size = nil;
        [url getResourceValue:&size forKey:NSURLFileSizeKey error:NULL];
        NSFileHandle *file = size.unsignedLongLongValue < 128 * 1024 ?
            [NSFileHandle fileHandleForWritingToURL:url error:NULL] : nil;
        if (file) {
            [file seekToEndReturningOffset:NULL error:NULL];
            [file writeData:data error:NULL];
            [file closeAndReturnError:NULL];
        } else {
            [data writeToURL:url options:NSDataWritingAtomic error:NULL];
        }
    });
}

id<MKDeepFilterModel> LCLoadModel(void) {
    Dl_info image;
    if (!dladdr((const void *)&LCLoadModel, &image)) return nil;
    NSString *path = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:image.dli_fname length:strlen(image.dli_fname)];
    NSURL *directory = [[NSURL fileURLWithPath:path] URLByDeletingLastPathComponent];
    NSURL *bridge = [directory URLByAppendingPathComponent:@"DeepFilterBridge.framework" isDirectory:YES];
    NSURL *binary = [bridge URLByAppendingPathComponent:@"DeepFilterBridge"];
    NSURL *modelURL = [bridge URLByAppendingPathComponent:@"DeepFilterNet/model.safetensors"];

    if (![NSFileManager.defaultManager fileExistsAtPath:modelURL.path] ||
        ![NSFileManager.defaultManager fileExistsAtPath:[bridge URLByAppendingPathComponent:@"mlx.metallib"].path]) {
        MKLogStr(@"DeepFilterNet or Metal resources are missing");
        return nil;
    }
    if (!dlopen(binary.fileSystemRepresentation, RTLD_NOW | RTLD_LOCAL)) {
        MKLogStr([NSString stringWithFormat:@"DeepFilterBridge load failed: %s", dlerror()]);
        return nil;
    }
    Class<MKDeepFilterModel> modelClass = (Class<MKDeepFilterModel>)NSClassFromString(@"MKDeepFilterModel");
    NSError *error = nil;
    id<MKDeepFilterModel> model = [modelClass loadAtURL:modelURL error:&error];
    MKLogStr(model ? @"DeepFilterNet MLX model ready" :
             [NSString stringWithFormat:@"DeepFilterNet load failed: %@", error.localizedDescription ?: @"missing bridge class"]);
    return model;
}

@interface LCMusicControl : UIView
- (void)updateButton;
@end

@implementation LCMusicControl {
    UIButton *_toggle;
    CGPoint _position;
    BOOL _customPosition;
}

- (instancetype)initWithFrame:(CGRect)frame {
    self = [super initWithFrame:frame];
    if (!self) return nil;
    self.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    _toggle = [UIButton buttonWithType:UIButtonTypeSystem];
    _toggle.accessibilityIdentifier = @"LCMusicFilter.Toggle";
    _toggle.tintColor = UIColor.whiteColor;
    _toggle.layer.cornerRadius = 23;
    _toggle.layer.borderWidth = 1;
    _toggle.layer.borderColor = [UIColor.whiteColor colorWithAlphaComponent:0.35].CGColor;
    [_toggle addTarget:self action:@selector(toggleFilter) forControlEvents:UIControlEventTouchUpInside];
    [_toggle addGestureRecognizer:[[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(moveToggle:)]];
    [self addSubview:_toggle];
    [self updateButton];
    return self;
}

- (BOOL)pointInside:(CGPoint)point withEvent:(UIEvent *)event {
    return [_toggle pointInside:[self convertPoint:point toView:_toggle] withEvent:event];
}

- (void)layoutSubviews {
    [super layoutSubviews];
    CGRect safe = UIEdgeInsetsInsetRect(self.bounds, self.safeAreaInsets);
    _toggle.bounds = CGRectMake(0, 0, 46, 46);
    CGPoint proposed = _customPosition ? _position :
        CGPointMake(CGRectGetMaxX(safe) - 33, (CGRectGetWidth(safe) > CGRectGetHeight(safe) || self.window.windowLevel != UIWindowLevelNormal) ? CGRectGetMidY(safe) : CGRectGetMaxY(safe) - 115);
    CGRect available = CGRectInset(safe, 25, 25);
    if (CGRectIsEmpty(available)) return;
    _toggle.center = CGPointMake(
        MIN(CGRectGetMaxX(available), MAX(CGRectGetMinX(available), proposed.x)),
        MIN(CGRectGetMaxY(available), MAX(CGRectGetMinY(available), proposed.y)));
}

- (void)moveToggle:(UIPanGestureRecognizer *)gesture {
    CGPoint delta = [gesture translationInView:self];
    _position = CGPointMake(_toggle.center.x + delta.x, _toggle.center.y + delta.y);
    _customPosition = YES;
    [gesture setTranslation:CGPointZero inView:self];
    [self setNeedsLayout];
}

- (void)toggleFilter {
    NSUserDefaults *defaults = NSUserDefaults.standardUserDefaults;
    BOOL enabled = ![defaults boolForKey:LCEnabledKey];
    [defaults setBool:enabled forKey:LCEnabledKey];
    LCSetAudioEnabled(enabled);
    MKLogStr(enabled ? @"Filter enabled" : @"Filter disabled");
    [self updateButton];
}

- (void)updateButton {
    BOOL enabled = [NSUserDefaults.standardUserDefaults boolForKey:LCEnabledKey];
    [_toggle setImage:[UIImage systemImageNamed:enabled ? @"music.note.slash" : @"music.note"]
             forState:UIControlStateNormal];
    _toggle.backgroundColor = enabled ? [UIColor colorWithRed:0.09 green:0.44 blue:0.28 alpha:0.96] :
        [UIColor colorWithWhite:0.12 alpha:0.90];
    _toggle.accessibilityLabel = @"Remove music";
    _toggle.accessibilityValue = enabled ? @"On" : @"Off";
    if (enabled && LCSetAudioEnabled == LCBraveSetEnabled && !LCBraveIsFiltering()) {
        _toggle.backgroundColor = UIColor.systemOrangeColor;
        _toggle.accessibilityValue = @"Waiting for browser audio";
    }
    _toggle.accessibilityTraits = UIAccessibilityTraitButton | (enabled ? UIAccessibilityTraitSelected : 0);
}
@end

static AVPlayer *LCFullscreenPlayer(UIViewController *controller) {
    if ([controller respondsToSelector:NSSelectorFromString(@"player")]) {
        id player = [controller valueForKey:@"player"];
        if ([player isKindOfClass:AVPlayer.class]) return (AVPlayer *)player;
    }
    for (UIViewController *child in controller.childViewControllers) {
        AVPlayer *found = LCFullscreenPlayer(child);
        if (found) return found;
    }
    return nil;
}

static void LCKeepBraveFullscreenAwake(void) {
    static int brave;
    if (!brave) brave = [NSBundle.mainBundle.bundleIdentifier isEqualToString:@"com.brave.ios.browser"] ? 1 : -1;
    if (brave < 0) return;
    static BOOL heldIdle;
    UIViewController *fullscreen = nil;
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if (![scene isKindOfClass:UIWindowScene.class]) continue;
        for (UIWindow *window in ((UIWindowScene *)scene).windows) {
            if (window.hidden || window.alpha == 0) continue;
            UIViewController *controller = window.rootViewController;
            while (controller.presentedViewController) controller = controller.presentedViewController;
            if ([NSStringFromClass(controller.class) hasPrefix:@"AVFullScreen"]) {
                fullscreen = controller;
                break;
            }
        }
        if (fullscreen) break;
    }
    AVPlayer *player = fullscreen ? LCFullscreenPlayer(fullscreen) : nil;
    BOOL playing = fullscreen != nil && (!player || player.timeControlStatus != AVPlayerTimeControlStatusPaused);
    if (playing) {
        if (!UIApplication.sharedApplication.idleTimerDisabled) {
            UIApplication.sharedApplication.idleTimerDisabled = YES;
            heldIdle = YES;
        }
    } else if (heldIdle) {
        UIApplication.sharedApplication.idleTimerDisabled = NO;
        heldIdle = NO;
    }
}

static void LCShowToggle(void) {
    // Let the host's controller own rotation and fullscreen presentation.
    static NSMapTable<UIWindowScene *, LCMusicControl *> *controls;
    if (!controls) controls = [NSMapTable weakToWeakObjectsMapTable];
    LCKeepBraveFullscreenAwake();
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if (![scene isKindOfClass:UIWindowScene.class] ||
            scene.activationState != UISceneActivationStateForegroundActive) continue;
        UIWindowScene *windowScene = (UIWindowScene *)scene;
        UIWindow *window = windowScene.keyWindow;
        if (LCSetAudioEnabled == LCBraveSetEnabled) {
            // WebKit presents the AVKit player in a separate, elevated window.
            for (UIWindow *candidate in windowScene.windows) {
                if (candidate.hidden || candidate.alpha == 0) continue;
                UIViewController *controller = candidate.rootViewController;
                while (controller.presentedViewController) controller = controller.presentedViewController;
                if ([NSStringFromClass(controller.class) hasPrefix:@"AVFullScreen"]) {
                    window = candidate;
                    break;
                }
            }
        }
        if (!window || (LCSetAudioEnabled != LCBraveSetEnabled && window.windowLevel != UIWindowLevelNormal)) continue;
        LCMusicControl *control = [controls objectForKey:windowScene];
        if (!control) {
            control = [[LCMusicControl alloc] initWithFrame:window.bounds];
            [controls setObject:control forKey:windowScene];
        }
        if (LCSetAudioEnabled == LCBraveSetEnabled) [control updateButton];
        if (control.superview != window) {
            control.frame = window.bounds;
            [window addSubview:control];
        } else if (window.subviews.lastObject != control) {
            [window bringSubviewToFront:control];
        }
    }
}

__attribute__((constructor))
static void LCStartMusicFilter(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        NSBundle *guest = NSBundle.mainBundle;
        NSString *identifier = guest.bundleIdentifier;
        if (!identifier || [identifier hasPrefix:@"com.kdt.livecontainer"]) return;
        BOOL instagram = [identifier isEqualToString:@"com.burbn.instagram"] &&
            [[guest objectForInfoDictionaryKey:@"CFBundleShortVersionString"] isEqualToString:@"458.0.0"];
        if (instagram) LCInstallInstagramBetaNoticeFilter();
        if ([identifier isEqualToString:@"com.brave.ios.browser"]) {
            LCInstallBraveAudio();
            LCSetAudioEnabled = LCBraveSetEnabled;
        } else if (instagram && LCInstallInstagramAudio()) {
            LCSetAudioEnabled = LCInstagramSetEnabled;
        } else if (LCInstallSampleBufferAudio()) {
            LCSetAudioEnabled = LCSampleBufferSetEnabled;
        } else {
            return;
        }

        LCSetAudioEnabled([NSUserDefaults.standardUserDefaults boolForKey:LCEnabledKey]);
        for (NSNotificationName name in @[UISceneDidActivateNotification, UIApplicationDidBecomeActiveNotification, UIWindowDidBecomeKeyNotification]) {
            [NSNotificationCenter.defaultCenter addObserverForName:name object:nil queue:NSOperationQueue.mainQueue
                usingBlock:^(__unused NSNotification *event) { LCShowToggle(); }];
        }
        LCShowToggle();
        [NSTimer scheduledTimerWithTimeInterval:0.6 repeats:YES block:^(__unused NSTimer *timer) {
            LCShowToggle();
        }];
    });
}
