#import "DeepFilterBridge.h"

void MKLogStr(NSString *message);
id<MKDeepFilterModel> LCLoadModel(void);
void LCInstallInstagramBetaNoticeFilter(void);
BOOL LCInstallInstagramAudio(void);
void LCInstagramSetEnabled(BOOL enabled);
BOOL LCInstallSampleBufferAudio(void);
void LCSampleBufferSetEnabled(BOOL enabled);
void LCInstallBraveAudio(void);
void LCBraveSetEnabled(BOOL enabled);
BOOL LCBraveIsFiltering(void);
