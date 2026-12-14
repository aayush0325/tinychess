// TinyChess, batch size one. Freestanding WebAssembly, no runtime or heap.
// Layout is shared with export_web.py. Linear weights are input-major for SIMD.
#define N 64
#define H 32
#define F (3 * D)
#define HEADS (D / H)
// D (model width), L (depth) and PARAMS are supplied by export_web.py.

extern float expf(float x);
float params[PARAMS], rotary[64 * 16 * 2], input[64 * 28];
float attention[L][HEADS][N][N], policy[N][88], outcome[3], activation[N];
// Optional per-query key to remove. N means the query has no eligible pair.
unsigned char drops[N];
static float x[N * D], normed[N * D], qkv[N * F], hidden[N * F];
static float update[N * D], projected[N * D], promotion[8 * 192], pooled[D];
static float states[L + 1][N * D];
static const float *p, *decoder;

static void linear(const float *restrict src, float *restrict dst, int rows, int in, int out) {
    const float *bias = p + in * out;
    for (int r = 0; r < rows; ++r) {
        float *y = dst + r * out;
        for (int k = 0; k < out; ++k) y[k] = bias[k];
        for (int j = 0; j < in; ++j) {
            float a = src[r * in + j];
            const float *w = p + j * out;
            for (int k = 0; k < out; ++k) y[k] += a * w[k];
        }
    }
    p = bias + out;
}

static void norm(void) {
    for (int r = 0; r < N; ++r) {
        float *row = x + r * D;
        float mu = 0, variance = 0;
        for (int j = 0; j < D; ++j) mu += row[j];
        mu /= D;
        for (int j = 0; j < D; ++j) variance += (row[j] - mu) * (row[j] - mu);
        float scale = 1.0f / __builtin_sqrtf(variance / D + 1e-5f);
        for (int j = 0; j < D; ++j)
            normed[r * D + j] = (row[j] - mu) * scale * p[j] + p[j + D];
    }
    p += 2 * D;
}

static void gelu(float *row, int n) {
    // erf approximation, Abramowitz & Stegun 7.1.26.
    for (int i = 0; i < n; ++i) {
        float v = row[i], t = 1 / (1 + 0.23164189f * __builtin_fabsf(v));
        float poly = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t
                      - 0.284496736f)*t + 0.254829592f)*t;
        float tail = 0.5f * poly * expf(-0.5f * v * v);
        row[i] = v * (v < 0 ? tail : 1 - tail);
    }
}

static float dot(const float *a, const float *b, int n) {
    float sum = 0;
    for (int k = 0; k < n; ++k) sum += a[k] * b[k];
    return sum;
}

static void attend(int l) {
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < 2*HEADS; ++h) {  // Q and K
            float *v = qkv + i * F + h * H;
            for (int t = 0; t < H; t += 2) {
                float c = rotary[i * H + t], s = rotary[i * H + t + 1];
                float a = v[t], b = v[t + 1];
                v[t] = c * a - s * b;
                v[t + 1] = s * a + c * b;
            }
        }
    }
    for (int h = 0; h < HEADS; ++h) {
        for (int i = 0; i < N; ++i) {
            float *a = attention[l][h][i], peak = -1e30f, sum = 0;
            for (int j = 0; j < N; ++j) {
                a[j] = dot(qkv + i*F + h*H, qkv + j*F + D + h*H, H) * 0.1767766953f;
                if (a[j] > peak) peak = a[j];
            }
            for (int j = 0; j < N; ++j) sum += (a[j] = expf(a[j] - peak));
            float *y = update + i*D + h*H;
            for (int k = 0; k < H; ++k) y[k] = 0;
            for (int j = 0; j < N; ++j) {
                a[j] /= sum;
                const float *value = qkv + j*F + 2*D + h*H;
                for (int k = 0; k < H; ++k) y[k] += a[j] * value[k];
            }
        }
    }
}

void channel(int depth, int index) {
    if (depth < 0 || depth > L || index < 0 || index >= D) return;
    for (int i = 0; i < N; ++i) activation[i] = states[depth][i*D + index];
}

// The move pointer uses 64-dimensional source and destination keys at both widths.
void readout(int depth) {
    if (depth < 0 || depth > L || !decoder) return;
    for (int i = 0; i < N*D; ++i) x[i] = states[depth][i];
    p = decoder;
    norm();
    linear(normed, projected, N, D, 128);
    linear(normed + 56*D, promotion, 8, D, 192);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < 88; ++j) {
            const float *key = j < 64 ? projected + j*128 + 64
                : promotion + (j % 8)*192 + (j - 64)/8*64;
            policy[i][j] = dot(projected + i*128, key, 64) / 8;
        }
    }
}

int infer(int muted, int edited) {
    p = params;
    linear(input, x, N, 28, D);
    for (int i = 0; i < N*D; ++i) x[i] += p[i];
    p += N*D;
    for (int layer = 0; layer < L; ++layer) {
        for (int i = 0; i < N*D; ++i) states[layer][i] = x[i];
        norm();
        linear(normed, qkv, N, D, F);
        attend(layer);
        if (edited >= 0 && edited / HEADS == layer) {
            int h = edited % HEADS;
            for (int i = 0; i < N; ++i) {
                int j = drops[i];
                if (j >= N) continue;
                // Remove α_ij v_j, keeping every other attention weight fixed.
                const float *v = qkv + j*F + 2*D + h*H;
                for (int k = 0; k < H; ++k)
                    update[i*D + h*H + k] -= attention[layer][h][i][j] * v[k];
            }
        }
        if (muted >= 0 && muted / HEADS == layer)
            for (int i = 0; i < N; ++i)
                for (int k = 0; k < H; ++k) update[i*D + (muted % HEADS)*H + k] = 0;
        linear(update, projected, N, D, D);
        for (int i = 0; i < N*D; ++i) x[i] += projected[i];
        norm();
        linear(normed, hidden, N, D, F);
        gelu(hidden, N*F);
        linear(hidden, projected, N, F, D);
        for (int i = 0; i < N*D; ++i) x[i] += projected[i];
    }
    for (int i = 0; i < N*D; ++i) states[L][i] = x[i];
    decoder = p;
    readout(L);
    for (int k = 0; k < D; ++k) {
        float sum = 0;
        for (int i = 0; i < N; ++i) sum += normed[i*D + k];
        pooled[k] = sum / N;
    }
    linear(pooled, hidden, 1, D, D);
    gelu(hidden, D);
    linear(hidden, outcome, 1, D, 3);
    return (int)(p - params);
}
