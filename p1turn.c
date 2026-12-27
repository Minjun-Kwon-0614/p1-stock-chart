/* 큰 장 찾기 (r40). 만들기: gcc -O3 -shared -fPIC -o p1turn_v1.so p1turn.c  (고치면 v 번호를 올리고 bigmove.py도 수정)
   규칙 짝(상승 신호, 하락 신호)마다 상승장으로 판단한 구간 [a, b)를 찾아 G[b]-G[a](누적합)와 E[a](살 때 비용)를 K개 열에 더한다.
   NU/ND: 규칙 x (T+1) '이 날 이후 처음 맞는 날' (없으면 T).  두 신호가 같은 날 함께 맞으면 판단을 바꾸지 않는다. */
#include <stdint.h>
#include <string.h>

static int32_t next_only(const int16_t *A, const int16_t *B, int32_t t, int32_t T)
{
    for (;;) {                       /* A는 맞고 B는 안 맞는 첫 날 */
        t = A[t];
        if (t >= T) return T;
        if (B[t] != t) return t;
        t++;
    }
}

void p1_turn(const int16_t *NU, const int16_t *ND, int32_t T, const int32_t *pu, const int32_t *pd, int64_t np_,
             int32_t K, const float *G, const float *E, float *out, int32_t *cnt)
{
    const int64_t W = (int64_t)T + 1;
    for (int64_t p = 0; p < np_; p++) {
        const int16_t *U = NU + pu[p] * W, *D = ND + pd[p] * W;
        float *o = out + p * K;
        int32_t up = 0, dn = 0, t = next_only(U, D, 0, T), z = next_only(D, U, 0, T), first = t < z ? t : z;
        if (z < t) dn++;             /* 첫 판단이 하락장 */
        while (t < T) {
            const int32_t b = next_only(D, U, t, T);
            const float *g1 = G + (int64_t)b * K, *g0 = G + (int64_t)t * K, *e = E + (int64_t)t * K;
            for (int32_t k = 0; k < K; k++) o[k] += g1[k] - g0[k] + e[k];
            up++;
            if (b >= T) break;
            dn++;
            t = next_only(U, D, b, T);
        }
        cnt[3 * p] += up; cnt[3 * p + 1] += dn; cnt[3 * p + 2] += T - first;
    }
}
