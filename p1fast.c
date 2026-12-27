/* 실험 탭 조합 계산 (r29, r31 최대 보유일 추가). 만들기: gcc -O3 -shared -fPIC -o p1fast_v2.so p1fast.c
   experiment.py가 불러 쓰고, 불러오지 못하면 같은 계산을 numpy로 한다.
   NB/NS: 규칙 x (T+1) '이 날 이후 첫 신호일' 표 (없으면 T)
   tab: [단계][날짜] = 구간 최저/최고/낙폭 (disjoint sparse table) */
#include <stdint.h>
typedef struct { float mn, mx, dd; } seg;

void p1_run(const int16_t *NB, const int16_t *NS, int32_t T, const double *On, const double *C, const seg *tab, int32_t N,
            double cb, double cs, const int32_t *bs, int32_t nbs, int32_t nb,
            float *ret, float *mdd, uint16_t *ntr, uint16_t *nwin, uint16_t *hmax)
{
    const int64_t W = (int64_t)T + 1;
    const int32_t lim = T - 1;
    for (int32_t q = 0; q < nbs; q++) {
        const int64_t i = bs[q];
        const int16_t *B = NB + i * W;
        for (int64_t j = 0; j < nb; j++) {
            const int16_t *S = NS + j * W;
            double closed = 1, peak = 1, dd = 0;
            int32_t t = 0, n = 0, w = 0, hm = 0;
            for (;;) {
                const int32_t e = B[t];
                if (e >= lim) break;
                int32_t x = S[e + 1];
                const int open = x >= lim;
                if (open) x = lim;
                const double k = closed / (On[e] * cb);
                const int32_t a = e + 1;               /* a~x: 보유하는 날 (종가 평가) */
                double mn, mx, d;
                if (a == x) { mn = mx = C[a]; d = 0; }
                else {
                    const seg *L = tab + (int64_t)(31 - __builtin_clz((uint32_t)(a ^ x))) * N;
                    const seg u = L[a], v = L[x];
                    mn = u.mn < v.mn ? u.mn : v.mn;
                    mx = u.mx > v.mx ? u.mx : v.mx;
                    d = u.dd > v.dd ? u.dd : v.dd;
                    const double c = 1.0 - (double)v.mn / u.mx;
                    if (c > d) d = c;
                }
                const double c1 = 1.0 - k * mn / peak;
                if (c1 > dd) dd = c1;
                if (d > dd) dd = d;
                if (k * mx > peak) peak = k * mx;
                const int32_t h = open ? lim - a : x + 1 - a;     /* 산 날 ~ 판 날 거래일 수 (보유 중이면 마지막 날까지) */
                if (h > hm) hm = h;
                if (open) { closed = k * C[lim]; break; }
                const double after = k * On[x] * cs;
                n++; w += after > closed;
                closed = after;
                const double c2 = 1.0 - closed / peak;
                if (c2 > dd) dd = c2;
                if (closed > peak) peak = closed;
                t = x + 1;
            }
            const int64_t f = i * nb + j;
            ret[f] = (float)(closed - 1); mdd[f] = (float)-dd; ntr[f] = (uint16_t)n; nwin[f] = (uint16_t)w; hmax[f] = (uint16_t)hm;
        }
    }
}
