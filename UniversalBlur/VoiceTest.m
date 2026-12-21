// Exercise the shipping decoder and inference code on generated numeric
// inputs. No audio devices, assets, renderer playback or hook installation.
#define UBV_TEST_PIPELINE 1
#import "Voice.m"
#include <assert.h>

static void testHistory(void) {
    UBVHistory h={0};
    ubvRecord(&h,.75,.98);
    assert(isnan(ubvEstimateAt(&h,.75)));
    ubvRecord(&h,1.50,.90);
    ubvRecord(&h,2.25,.04);
    ubvRecord(&h,3.00,.08);
    assert(isnan(ubvEstimateAt(&h,1.49)));
    assert(fabs(ubvEstimateAt(&h,1.50)-.94)<1e-6);
    assert(fabs(ubvEstimateAt(&h,2.24)-.94)<1e-6);
    assert(isnan(ubvEstimateAt(&h,2.25)));
    assert(fabs(ubvEstimateAt(&h,3.04)-.06)<1e-6);
    assert(isnan(ubvEstimateAt(&h,4.01)));
    ubvRecord(&h,3.75,.49);
    assert(isnan(ubvEstimateAt(&h,3.75)));
    ubvRecord(&h,4.50,NAN);
    ubvRecord(&h,5.25,.03);
    assert(isnan(ubvEstimateAt(&h,5.25)));
    ubvRecord(&h,7.50,.02);
    assert(isnan(ubvEstimateAt(&h,7.50)));
    for (int i=1;i<=30;i++) ubvRecord(&h,7.5+.75*i,.02);
    assert(h.count==UBVHistorySize && isnan(ubvEstimateAt(&h,8.25)));
    assert(ubvEstimateAt(&h,30)<.25);
    ubvRecord(&h,1,.02);
    assert(h.count==1 && isnan(ubvEstimateAt(&h,1)));
}

static void testModel(void) {
    static float samples[UBV_WINDOW];
    float logit;
    // Reference logits from the original ONNX graph with 40 normalized MFCCs.
    UBVoiceClassifySamples(samples,UBV_WINDOW,&logit);
    assert(fabs(logit+5.4234)<.002);
    for (int i=0;i<UBV_WINDOW;i++)
        samples[i]=.3*sin((double)i*i*.0000031)*sin(.003*i);
    UBVoiceClassifySamples(samples,UBV_WINDOW,&logit);
    assert(fabs(logit-9.32679)<.002);
    UBVoiceDecoder *decoder=[UBVoiceDecoder new];
    for (int i=0;i<UBV_WINDOW;i+=3200)
        [decoder feed:samples+i count:3200 pts:(double)i/UBV_SR];
    assert(decoder->history.count==4);
    assert(decoder->history.estimates[0].female>.99);
    memset(samples,0,sizeof(samples));
    [decoder feed:samples count:UBVStep pts:3.0];
    assert(isnan(ubvEstimateAt(&decoder->history,3.75)));
    [decoder feed:samples count:UBVStep pts:8.0];
    assert(decoder->history.count==1 && decoder->history.estimates[0].end==8.75);
}

static void testDecode(void) {
    AudioStreamBasicDescription fmt={
        .mSampleRate=UBV_SR, .mFormatID=kAudioFormatLinearPCM,
        .mFormatFlags=kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
        .mBytesPerPacket=4, .mFramesPerPacket=1, .mBytesPerFrame=4,
        .mChannelsPerFrame=1, .mBitsPerChannel=32
    };
    CMAudioFormatDescriptionRef desc;
    assert(!CMAudioFormatDescriptionCreate(NULL,&fmt,0,NULL,0,NULL,NULL,&desc));
    UBVoiceDecoder *decoder=[UBVoiceDecoder new];
    float samples[3200];
    for (int i=0;i<15;i++) {
        for (int j=0;j<3200;j++) {
            double n=i*3200+j;
            samples[j]=.3*sin(n*n*.0000031)*sin(.003*n);
        }
        CMBlockBufferRef block;
        CMSampleBufferRef buffer;
        assert(!CMBlockBufferCreateWithMemoryBlock(NULL,samples,sizeof(samples),kCFAllocatorNull,
            NULL,0,sizeof(samples),0,&block));
        assert(!CMAudioSampleBufferCreateReadyWithPacketDescriptions(NULL,block,desc,3200,
            CMTimeMake(50+i,5),NULL,&buffer));
        [decoder consume:buffer];
        CFRelease(buffer);
        CFRelease(block);
    }
    assert(decoder->history.count==4);
    UBVEstimate last=decoder->history.estimates[0];
    assert(fabs(last.end-13)<.001 && last.female>.99);
    CFRelease(desc);
}

static void testStreams(void) {
    CMTimebaseRef master, audio, video, other;
    CMClockRef host=CMClockGetHostTimeClock();
    assert(!CMTimebaseCreateWithSourceClock(NULL,host,&master));
    assert(!CMTimebaseCreateWithSourceTimebase(NULL,master,&audio));
    assert(!CMTimebaseCreateWithSourceTimebase(NULL,master,&video));
    assert(!CMTimebaseCreateWithSourceClock(NULL,host,&other));
    ubvDecoders=[NSMapTable weakToStrongObjectsMapTable];
    UBVoiceSetActive(1);
    UBVoiceDecoder *stream=[UBVoiceDecoder new];
    stream.source=ubvSource(audio);
    ubvRecord(&stream->history,.75,.01);
    ubvRecord(&stream->history,1.5,.02);
    id owner=[NSObject new], unrelated=[NSObject new];
    [ubvDecoders setObject:stream forKey:owner];
    assert(UBVoiceForFrame(video,1.5)<.25);
    assert(isnan(UBVoiceForFrame(video,1.49)));
    assert(isnan(UBVoiceForFrame(other,1.5)));
    UBVFlush(unrelated,NULL);
    assert(UBVoiceForFrame(video,1.5)<.25);
    UBVFlush(owner,NULL);
    assert(isnan(UBVoiceForFrame(video,1.5)));
    [ubvDecoders setObject:stream forKey:owner];
    UBVoiceSetActive(0);
    UBVoiceSetActive(1);
    assert(isnan(UBVoiceForFrame(video,1.5)));
    CFRelease(other); CFRelease(video); CFRelease(audio); CFRelease(master);
}

int main(void) {
    @autoreleasepool {
        testHistory();
        testModel();
        testDecode();
        testStreams();
        puts("voice model, timestamps and renderer isolation passed");
    }
}
