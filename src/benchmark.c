#include <stdio.h>

#include "benchmark.h"

void report_benchmark(u64 start, int generated)
{
    u64 elapsed = osGetTime() - start;
    printf("\n");
    if (generated && elapsed)
        printf("%.2f tokens/s\n", generated * 1000.0 / elapsed);
    else
        printf("Generation too short to time.\n");
}
