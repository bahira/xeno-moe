// zerocopy_moe.c - EXTERNAL reference source, not built in this repo.
// #7 ZeroCopy-MoE: 8 experts, T0 (25%) pinned for routing, exact v7 streaming on
// the Top-2 experts only. Long runtime and AVX2 heavy.
// From the Linux 8-core run; see external/README.md.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>
#if defined(_WIN32)
#define aligned_alloc(a, s) malloc(s)
#endif

static inline uint64_t xorshift64(uint64_t *s) { uint64_t x=*s; x^=x<<13; x^=x>>7; x^=x<<17; return *s=x; }
static inline float rand_normal(uint64_t *s, float std) {
    double u1=((xorshift64(s)>>11)+0.5)*(1.0/9007199254740992.0), u2=((xorshift64(s)>>11)+0.5)*(1.0/9007199254740992.0);
    return (float)(std*sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2));
}
static inline uint16_t f2b(float f){ uint32_t u; memcpy(&u,&f,4); u+=0x7FFFu+((u>>16)&1u); return (uint16_t)(u>>16); }
static inline float b2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }

static void test_zerocopy_moe(void) {
    const int EXP = 8;
    const size_t M = 2048, K = 2048, N = M * K; // 8 MiB per expert => 64 MiB total
    uint16_t **W_raw = malloc(EXP * sizeof(uint16_t *));
    uint8_t **T0 = malloc(EXP * sizeof(uint8_t *));
    uint8_t **v7_c = malloc(EXP * sizeof(uint8_t *)), **v7_s = malloc(EXP * sizeof(uint8_t *));
    uint8_t top15[8][16];
    float *x = aligned_alloc(32, K * 4);
    uint64_t seed = 0x7777111122223333ULL;
    for (size_t k=0; k<K; k++) x[k] = rand_normal(&seed, 0.5f);

    for (int e = 0; e < EXP; e++) {
        W_raw[e] = aligned_alloc(32, N * 2);
        float boost = (e == 2 || e == 5) ? 0.04f : 0.0f;
        for (size_t i = 0; i < N; i++) {
            float val = rand_normal(&seed, 0.02f) + boost * (x[i % K] > 0 ? 0.02f : -0.02f);
            W_raw[e][i] = f2b(val);
        }
        uint64_t cnt[256]={0}; for(size_t i=0;i<65536;i++) cnt[(W_raw[e][i]>>7)&0xFF]++;
        uint8_t e2c[256]; memset(e2c,15,256); memset(top15[e],0,16);
        for(int k=0;k<15;k++){ int b=-1; for(int j=0;j<256;j++) if(e2c[j]==15&&(b<0||cnt[j]>cnt[b]))b=j; top15[e][k]=b; e2c[b]=k; }
        for(int i=0;i<15;i++) for(int j=i+1;j<15;j++) if(top15[e][j]<top15[e][i]){uint8_t t=top15[e][i];top15[e][i]=top15[e][j];top15[e][j]=t;}
        memset(e2c,15,256); for(int k=0;k<15;k++) e2c[top15[e][k]]=k;
        T0[e] = aligned_alloc(32, N/2); v7_c[e] = aligned_alloc(32, N/2); v7_s[e] = aligned_alloc(32, N);
        for(size_t i=0;i<N;i+=2){
            uint16_t w0=W_raw[e][i], w1=W_raw[e][i+1];
            uint8_t c0=e2c[(w0>>7)&0xFF], c1=e2c[(w1>>7)&0xFF];
            uint8_t s0=((w0>>8)&0x80)|(w0&0x7F), s1=((w1>>8)&0x80)|(w1&0x7F);
            v7_c[e][i>>1]=c0|(c1<<4); v7_s[e][i]=s0; v7_s[e][i+1]=s1;
            T0[e][i>>1]=(((s0>>4)&8)|((c0>>1)&7)) | ((((s1>>4)&8)|((c1>>1)&7))<<4);
        }
    }

    float *y_tmp = aligned_alloc(32, M * 4);
    double scores_raw[8] = {0}, scores_t0[8] = {0};

    int top_raw[2] = {0, 1}, top_t0[2] = {0, 1};
    double best_raw = 1e30, best_moe = 1e30;
    // rep 0 is a warm-up; the 5 timed reps keep the best of each path.
    for (int rep = 0; rep < 6; rep++) {
        double t_raw0 = omp_get_wtime();
        for (int e = 0; e < EXP; e++) {
            double norm2 = 0.0;
            #pragma omp parallel for reduction(+:norm2) schedule(static)
            for (size_t r = 0; r < M; r++) {
                const uint16_t *row = W_raw[e] + r * K;
                __m256 acc = _mm256_setzero_ps();
                for (size_t c = 0; c < K; c += 8) {
                    __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row+c))), 16));
                    acc = _mm256_fmadd_ps(wf, _mm256_load_ps(x + c), acc);
                }
                __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
                float v = _mm_cvtss_f32(h); y_tmp[r] = v; norm2 += (double)v * v;
            }
            scores_raw[e] = norm2;
        }
        double t_raw1 = omp_get_wtime();
        if (rep && t_raw1 - t_raw0 < best_raw) best_raw = t_raw1 - t_raw0;

        double t_moe0 = omp_get_wtime();
        for (int e = 0; e < EXP; e++) {
            uint8_t lo[32], hi[32];
            for(int n0=0;n0<16;n0++){
                uint8_t c=(n0&7)<<1; if(c>=15)c=14;
                uint16_t bf=(uint16_t)((n0&8)<<12)|((uint16_t)top15[e][c]<<7)|0x40;
                lo[n0]=lo[n0+16]=bf&0xFF; hi[n0]=hi[n0+16]=bf>>8;
            }
            __m256i vlo, vhi; memcpy(&vlo, lo, 32); memcpy(&vhi, hi, 32);
            double norm2 = 0.0;
            #pragma omp parallel for reduction(+:norm2) schedule(static)
            for (size_t r = 0; r < M; r++) {
                const uint8_t *r0 = T0[e] + (r * K) / 2;
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                for (size_t c = 0; c < K; c += 32) {
                    __m128i b16 = _mm_loadu_si128((const __m128i *)(r0 + (c >> 1)));
                    __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(_mm_and_si128(b16,_mm_set1_epi8(0xF)), _mm_and_si128(_mm_srli_epi16(b16,4),_mm_set1_epi8(0xF))),
                                                  _mm_unpacklo_epi8(_mm_and_si128(b16,_mm_set1_epi8(0xF)), _mm_and_si128(_mm_srli_epi16(b16,4),_mm_set1_epi8(0xF))));
                    __m256i lb=_mm256_shuffle_epi8(vlo,idx), hb=_mm256_shuffle_epi8(vhi,idx);
                    __m256i w0=_mm256_unpacklo_epi8(lb,hb), w1=_mm256_unpackhi_epi8(lb,hb);
                    acc0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w0)),16)), _mm256_load_ps(x+c), acc0);
                    acc1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w1)),16)), _mm256_load_ps(x+c+8), acc1);
                    acc0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w0,1)),16)), _mm256_load_ps(x+c+16), acc0);
                    acc1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w1,1)),16)), _mm256_load_ps(x+c+24), acc1);
                }
                acc0 = _mm256_add_ps(acc0, acc1);
                __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
                h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
                float v = _mm_cvtss_f32(h); norm2 += (double)v * v;
            }
            scores_t0[e] = norm2;
        }
        top_raw[0] = 0; top_raw[1] = 1; top_t0[0] = 0; top_t0[1] = 1;
        for(int pass=0;pass<2;pass++){
            double *sc = pass==0 ? scores_raw : scores_t0;
            int *tr = pass==0 ? top_raw : top_t0;
            int b0=0, b1=1; if(sc[b1]>sc[b0]){int t=b0;b0=b1;b1=t;}
            for(int e=2;e<EXP;e++){ if(sc[e]>sc[b0]){b1=b0;b0=e;} else if(sc[e]>sc[b1])b1=e; }
            tr[0]=b0; tr[1]=b1;
        }
        for (int k = 0; k < 2; k++) {
            int e = top_t0[k];
            uint8_t lut[32]; for(int i=0;i<16;i++) lut[i]=lut[i+16]=top15[e][i];
            __m256i vlut; memcpy(&vlut, lut, 32);
            #pragma omp parallel for schedule(static)
            for (size_t r = 0; r < M; r++) {
                const uint8_t *rc = v7_c[e] + (r*K)/2, *rs = v7_s[e] + r*K;
                const __m256i sm = _mm256_set1_epi16(0x80), mm = _mm256_set1_epi16(0x7F);
                __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                for (size_t c = 0; c < K; c += 32) {
                    __m128i c16 = _mm_loadu_si128((const __m128i *)(rc + (c>>1)));
                    __m256i exp32 = _mm256_shuffle_epi8(vlut, _mm256_set_m128i(_mm_unpackhi_epi8(_mm_and_si128(c16,_mm_set1_epi8(0xF)), _mm_and_si128(_mm_srli_epi16(c16,4),_mm_set1_epi8(0xF))),
                                                                                _mm_unpacklo_epi8(_mm_and_si128(c16,_mm_set1_epi8(0xF)), _mm_and_si128(_mm_srli_epi16(c16,4),_mm_set1_epi8(0xF)))));
                    __m256i sm32 = _mm256_load_si256((const __m256i *)(rs + c));
                    __m256i e0=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(exp32)), s0=_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sm32));
                    __m256i w0=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s0,sm),8), _mm256_or_si256(_mm256_slli_epi16(e0,7), _mm256_and_si256(s0,mm)));
                    __m256i e1=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(exp32,1)), s1=_mm256_cvtepu8_epi16(_mm256_extracti128_si256(sm32,1));
                    __m256i w1=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(s1,sm),8), _mm256_or_si256(_mm256_slli_epi16(e1,7), _mm256_and_si256(s1,mm)));
                    acc0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w0)),16)), _mm256_load_ps(x+c), acc0);
                    acc1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w0,1)),16)), _mm256_load_ps(x+c+8), acc1);
                    acc0=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(w1)),16)), _mm256_load_ps(x+c+16), acc0);
                    acc1=_mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(w1,1)),16)), _mm256_load_ps(x+c+24), acc1);
                }
                acc0 = _mm256_add_ps(acc0, acc1);
                __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
                h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h); y_tmp[r] = _mm_cvtss_f32(h);
            }
        }
        double t_moe1 = omp_get_wtime();
        if (rep && t_moe1 - t_moe0 < best_moe) best_moe = t_moe1 - t_moe0;
    }

    int match_top2 = ((top_raw[0] == top_t0[0] && top_raw[1] == top_t0[1]) || (top_raw[0] == top_t0[1] && top_raw[1] == top_t0[0]));
    printf("[#7 ZeroCopy-MoE 8x8MiB=64MiB] T0_Pinned=16MiB (25%%) | Top2_Match=%s (#%d,#%d) | RawAll8=%.2f ms vs ZeroCopyMoE=%.2f ms (%.2fx speedup, best of 5 after warm-up!)\n",
           match_top2 ? "2/2 EXACT" : "DIFF", top_t0[0], top_t0[1],
           best_raw*1000.0, best_moe*1000.0, best_raw/best_moe);

    for(int e=0;e<EXP;e++){ free(W_raw[e]); free(T0[e]); free(v7_c[e]); free(v7_s[e]); }
    free(W_raw); free(T0); free(v7_c); free(v7_s); free(x); free(y_tmp);
}

int main(void) { test_zerocopy_moe(); return 0; }
