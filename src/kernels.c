#include <math.h>

#include "kernels.h"

#include <stdint.h>
#include <string.h>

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

void quantize(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {

        // find the max absolute value in the current group
        float wmax = 0.0;
        for (int i = 0; i < GS; i++) {
            float val = fabsf(x[group * GS + i]);
            if (val > wmax) {
                wmax = val;
            }
        }

        // calculate and write the scaling factor
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        // calculate and write the quantized values
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale; // scale
            int8_t quantized = (int8_t) roundf(quant_value); // round and clamp
            qx->q[group * GS + i] = quantized;
        }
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
