#import <UIKit/UIKit.h>
#import <objc/runtime.h>
#import "MusicFilter.h"

// Called on the main queue only for Instagram 458.0.0. Match the exact
// controller, independent of the UI language or the audio toggle state.
void LCInstallInstagramBetaNoticeFilter(void) {
    Class notice = objc_lookUpClass("_TtC29IGCoreRootTestFlightNagPlugin35TestFlightUpdateNudgeViewController");
    if (!notice || ![notice isSubclassOfClass:UIViewController.class]) return;

    SEL selector = @selector(presentViewController:animated:completion:);
    Method method = class_getInstanceMethod(UIViewController.class, selector);
    if (!method) return;
    typedef void (*Present)(UIViewController *, SEL, UIViewController *, BOOL, void (^)(void));
    Present present = (Present)method_getImplementation(method);
    IMP filtered = imp_implementationWithBlock(^(UIViewController *presenter, UIViewController *target,
                                                 BOOL animated, void (^completion)(void)) {
        if (object_getClass(target) == notice) {
            MKLogStr(@"Instagram Beta update notice skipped");
            return;
        }
        present(presenter, selector, target, animated, completion);
    });
    method_setImplementation(method, filtered);
    MKLogStr(@"Instagram Beta notice filter installed");
}
