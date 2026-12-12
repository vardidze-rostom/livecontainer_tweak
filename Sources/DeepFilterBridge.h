#import <Foundation/Foundation.h>

@protocol MKDeepFilterSession <NSObject>
- (NSData *)pushStereo:(NSData *)pcm error:(NSError **)error;
@end

@protocol MKDeepFilterModel <NSObject>
+ (id<MKDeepFilterModel>)loadAtURL:(NSURL *)url error:(NSError **)error;
- (id<MKDeepFilterSession>)makeSessionAndReturnError:(NSError **)error;
@end
