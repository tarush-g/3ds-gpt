#include <stdint.h>
#include <string.h>
#include <math.h>

#include "kernels.h"


static inline uint32_t load4_int8(const int8_t* ptr) {
    uint32_t value;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

static inline uint32_t unpack_even(uint32_t value) {
    uint32_t result;

    __asm__(
        "sxtb16 %0, %1"
        : "=r" (result)
        : "r" (value)
    );

    return result;
}

static inline uint32_t unpack_odd(uint32_t value) {
    uint32_t result;

    __asm__(
        "sxtb16 %0, %1, ror #8"
        : "=r" (result)
        : "r" (value)
    );

    return result;
}

static inline int32_t dot4_packed_arm(
    uint32_t xe,
    uint32_t xo,
    uint32_t weights
) {
    uint32_t we, wo;
    int32_t sum;

    __asm__(
        "sxtb16 %[we], %[w]          \n\t"
        "sxtb16 %[wo], %[w], ror #8  \n\t"
        "smuad  %[sum], %[xe], %[we] \n\t"
        "smlad  %[sum], %[xo], %[wo], %[sum]"
        : [we]  "=&r" (we),
          [wo]  "=&r" (wo),
          [sum] "=&r" (sum)
        : [w]  "r" (weights),
          [xe] "r" (xe),
          [xo] "r" (xo)
        : "cc"
    );

    return sum;
}


// ----------------------------------------------------------------------------
// Quantization functions

void dequantize(QuantizedTensor *qx, float* x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = qx->q[i] * qx->s[i / GS];
    }
}


void quantize(QuantizedTensor* qx, float* x, int n) {

    const int gs = GS;

    const int groups = n / gs;
    const float inv_qmax = 1.0f / 127.0f;

    int8_t* q = qx->q;
    float* s = qx->s;

    for (int g = 0; g < groups; g++) {

        float max0 = 0.0f;
        float max1 = 0.0f;
        float max2 = 0.0f;
        float max3 = 0.0f;

        int i = 0;

        // Find maximum absolute value
        for (; i + 3 < gs; i += 4) {

            float a = fabsf(x[i]);
            float b = fabsf(x[i + 1]);
            float c = fabsf(x[i + 2]);
            float d = fabsf(x[i + 3]);

            if (a > max0) max0 = a;
            if (b > max1) max1 = b;
            if (c > max2) max2 = c;
            if (d > max3) max3 = d;
        }

        // Reduce maximum accumulators
        float m0 = max0 > max1 ? max0 : max1;
        float m1 = max2 > max3 ? max2 : max3;

        float wmax = m0 > m1 ? m0 : m1;

        // Handle remaining elements
        for (; i < gs; i++) {
            float val = fabsf(x[i]);
            if (val > wmax) wmax = val;
        }

        // Calculate scale
        float scale = wmax * inv_qmax;
        *s++ = scale;

        // Handle zero-valued groups
        if (scale == 0.0f) {
            memset(q, 0, gs);
            x += gs;
            q += gs;
            continue;
        }

        // One division per group
        float inv_scale = 127.0f / wmax;

        // Handle exceptionally small values
        if (!isfinite(inv_scale)) {
            for (int k = 0; k < gs; k++) {
                float v = x[k] / scale;
                v = fminf(127.0f, fmaxf(-127.0f, v));
                q[k] = (int8_t)roundf(v);
            }

            x += gs;
            q += gs;
            continue;
        }

        // Quantize four activations at a time
        i = 0;

        for (; i + 3 < gs; i += 4) {

            q[i]     = (int8_t)roundf(x[i]     * inv_scale);
            q[i + 1] = (int8_t)roundf(x[i + 1] * inv_scale);
            q[i + 2] = (int8_t)roundf(x[i + 2] * inv_scale);
            q[i + 3] = (int8_t)roundf(x[i + 3] * inv_scale);
        }

        // Handle remaining elements
        for (; i < gs; i++) {
            q[i] = (int8_t)roundf(x[i] * inv_scale);
        }

        // Advance pointers
        x += gs;
        q += gs;
    }
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

static inline float bf16_to_float(uint16_t value)
{
	uint32_t bits = (uint32_t)value << 16;
	float result;
	memcpy(&result, &bits, sizeof(result));
	return result;
}

void matmul_q2(float *out, const float *x, const Q2Tensor *w, int n, int d)
{
	for (int i = 0; i < d; i++)
	{
		const uint8_t *row = w->q + i * (n / 4);
		float small = bf16_to_float(w->metadata[i].small);
		float large = bf16_to_float(w->metadata[i].large);
		const float levels[4] = {-large, -small, small, large};
		float sum = 0.0f;
		for (int j = 0; j < n; j += 4)
		{
			uint8_t b = row[j / 4];
			sum += x[j] * levels[b & 3];
			sum += x[j + 1] * levels[(b >> 2) & 3];
			sum += x[j + 2] * levels[(b >> 4) & 3];
			sum += x[j + 3] * levels[b >> 6];
		}
		out[i] = sum;
	}
}

void embedding_lookup(float *out, const QuantizedTensor *w, int token, int dim)
{
	const int8_t *row = w->q + token * dim;
	float scale = w->s[token];
	for (int i = 0; i < dim; i++)
		out[i] = row[i] * scale;
}

void matmul_q8_row(float *out, const float *x, const QuantizedTensor *w, int n, int d)
{
	for (int i = 0; i < d; i++)
	{
		const int8_t *row = w->q + i * n;
		float sum = 0.0f;
		for (int j = 0; j < n; j++)
			sum += x[j] * row[j];
		out[i] = sum * w->s[i];
	}
}

void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    // inputs to this function are both quantized
    const int groups = n / 4;
    int i = 0;

    // Process four output rows simultaneously
    for (; i + 3 < d; i += 4) {

        float val0 = 0.0f;
        float val1 = 0.0f;
        float val2 = 0.0f;
        float val3 = 0.0f;

        // Weight pointers
        const int8_t* w0 = w->q + i * n;
        const int8_t* w1 = w0 + n;
        const int8_t* w2 = w1 + n;
        const int8_t* w3 = w2 + n;

        // Weight scale pointers
        const float* ws0 = w->s + i * groups;
        const float* ws1 = ws0 + groups;
        const float* ws2 = ws1 + groups;
        const float* ws3 = ws2 + groups;

        // Activation pointers
        const int8_t* xq = x->q;
        const float* xs = x->s;

        for (int g = 0; g < groups; g++) {

            // Load four activations once
            uint32_t xv = load4_int8(xq);

            // Unpack activations once for all four rows
            uint32_t xe = unpack_even(xv);
            uint32_t xo = unpack_odd(xv);

            // Shared activation scale
            float scale = xs[g];

            // Row 0
            int32_t sum0 = dot4_packed_arm(
                xe, xo, load4_int8(w0)
            );

            val0 += (float)sum0 * ws0[g] * scale;

            // Row 1
            int32_t sum1 = dot4_packed_arm(
                xe, xo, load4_int8(w1)
            );

            val1 += (float)sum1 * ws1[g] * scale;

            // Row 2
            int32_t sum2 = dot4_packed_arm(
                xe, xo, load4_int8(w2)
            );

            val2 += (float)sum2 * ws2[g] * scale;

            // Row 3
            int32_t sum3 = dot4_packed_arm(
                xe, xo, load4_int8(w3)
            );

            val3 += (float)sum3 * ws3[g] * scale;

            // Advance to the next quantization group
            xq += 4;

            w0 += 4;
            w1 += 4;
            w2 += 4;
            w3 += 4;
        }

        xout[i]     = val0;
        xout[i + 1] = val1;
        xout[i + 2] = val2;
        xout[i + 3] = val3;
    }

    // Handle remaining output rows
    for (; i < d; i++) {

        float val = 0.0f;

        const int8_t* wq = w->q + i * n;
        const float* ws = w->s + i * groups;

        for (int g = 0; g < groups; g++) {

            uint32_t xv = load4_int8(x->q + g * 4);

            uint32_t xe = unpack_even(xv);
            uint32_t xo = unpack_odd(xv);

            int32_t sum = dot4_packed_arm(
                xe, xo, load4_int8(wq)
            );

            val += (float)sum * ws[g] * x->s[g];

            wq += 4;
        }

        xout[i] = val;
    }
}
