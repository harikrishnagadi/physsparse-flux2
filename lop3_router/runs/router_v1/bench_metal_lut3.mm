
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mach/mach_time.h>

static double now_us(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1000.0;
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        if (argc < 5) {
            fprintf(stderr, "Usage: %s kernel.metal x_tiled.bin out_votes.bin num_words [iters]\n", argv[0]);
            return 1;
        }
        NSString* metalPath = [NSString stringWithUTF8String:argv[1]];
        const char* inPath = argv[2];
        const char* outPath = argv[3];
        uint32_t numWords = (uint32_t)atoi(argv[4]);
        int iters = (argc >= 6) ? atoi(argv[5]) : 200;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal device!\n"); return 2; }
        printf("METAL_DEVICE=%s\n", [[device name] UTF8String]);

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        double tc0 = now_us();
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err: %s\n", [[err localizedDescription] UTF8String]); return 3; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"metal_lut3_router"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "PSO err: %s\n", [[err localizedDescription] UTF8String]); return 4; }
        double compile_ms = (now_us() - tc0) / 1000.0;
        printf("COMPILE_MS=%.1f MAX_THREADS_PER_TG=%lu\n", compile_ms, (unsigned long)[pso maxTotalThreadsPerThreadgroup]);

        // Load input SWAR buffer
        FILE* fi = fopen(inPath, "rb");
        fseek(fi, 0, SEEK_END);
        size_t inBytes = ftell(fi);
        fseek(fi, 0, SEEK_SET);
        id<MTLBuffer> bufX = [device newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
        fread([bufX contents], 1, inBytes, fi);
        fclose(fi);

        id<MTLBuffer> bufVotes = [device newBufferWithLength:(size_t)numWords * 9 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufMask = [device newBufferWithLength:(size_t)numWords * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];

        NSUInteger tgSize = MIN((NSUInteger)128, [pso maxTotalThreadsPerThreadgroup]);
        MTLSize grid = MTLSizeMake(numWords, 1, 1);
        MTLSize tg = MTLSizeMake(tgSize, 1, 1);

        // Warmup & correctness run
        for (int w = 0; w < 15; w++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufX offset:0 atIndex:0];
            [enc setBuffer:bufVotes offset:0 atIndex:1];
            [enc setBuffer:bufMask offset:0 atIndex:2];
            [enc setBytes:&numWords length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Write output votes for bit-exactness verification
        FILE* fo = fopen(outPath, "wb");
        fwrite([bufVotes contents], sizeof(uint32_t), (size_t)numWords * 9, fo);
        fclose(fo);

        // Benchmark batched GPU kernel execution (amortizing command-buffer commit overhead across 10 dispatches/CB)
        int batch_cb = 10;
        double t0 = now_us();
        for (int r = 0; r < iters; r++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bufX offset:0 atIndex:0];
            [enc setBuffer:bufVotes offset:0 atIndex:1];
            [enc setBuffer:bufMask offset:0 atIndex:2];
            [enc setBytes:&numWords length:sizeof(uint32_t) atIndex:3];
            for (int k = 0; k < batch_cb; k++) {
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double elapsed_us = (now_us() - t0) / (double)(iters * batch_cb);
        double samples = (double)numWords * 32.0;
        double msamples_s = samples / elapsed_us; // samples / us == M samples/sec!
        printf("WORDS=%u SAMPLES=%.0f KERNEL_US=%.2f THROUGHPUT_MSAMPLES_S=%.2f\n", numWords, samples, elapsed_us, msamples_s);
    }
    return 0;
}
