#ifndef KERNELS_H
#define KERNELS_H

#include "model.h"

extern int GS;

void dequantize(QuantizedTensor *qx, float* x, int n);
void quantize(QuantizedTensor *qx, float* x, int n);
void rmsnorm(float* o, float* x, float* weight, int size);
void softmax(float* x, int size);
void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d);

#endif
