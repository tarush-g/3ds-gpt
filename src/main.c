#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <string.h>
#include <3ds.h>

#include "model.h"
#include "benchmark.h"

#define MODEL_DIR "sdmc:/3ds/3ds-gpt/"

// utilities

static void safe_printf(char *piece) {
    if (piece == NULL || piece[0] == '\0') return;

    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];

        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;
        }
    }

    printf("%s", piece);
}

static void new3ds_functionality(void) {
    bool isNew3DS = false;
    APT_CheckNew3DS(&isNew3DS);

    if (isNew3DS)
        osSetSpeedupEnable(true);
}


static void repetition_penalty(float *logits, const int *history, int count, float penalty)
{
    for (int i = 0; i < count; i++) {
        int id = history[i];

        // Apply the penalty only once per distinct token
        int j;
        for (j = 0; j < i; j++) {
            if (history[j] == id) break;
        }

        if (j < i) continue;

        if (logits[id] < 0.0f)
            logits[id] *= penalty;
        else
            logits[id] /= penalty;
    }
}

static bool generate(Transformer *transformer, Tokenizer *tokenizer,
                     Sampler *sampler, char *prompt, int steps, float repeat_penalty) {

    if (prompt == NULL) prompt = "";

    // encode the prompt into a sequence of tokens
    int num_prompt_tokens = 0;
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int));

    if (!prompt_tokens ||
        !encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens) ||
        num_prompt_tokens < 1) {
        printf("Prompt encoding failed.\n");
        free(prompt_tokens);
        return true;
    }

    if (num_prompt_tokens > steps) {
        printf("Prompt exceeds context limit.\n");
        free(prompt_tokens);
        return true;
    }

    u64 start = 0;
    int generated = 0;
    int next;
    int token = prompt_tokens[0];
    int pos = 0;
    int history[32];
    int history_count = 0;
    int history_pos = 0;

    while (pos < steps) {

        // 3DS input handling
        hidScanInput();

        if (!aptMainLoop() || (hidKeysDown() & KEY_START)) {
            free(prompt_tokens);
            return false;
        }

        // start timing after prompt processing
        if (pos == num_prompt_tokens - 1)
            start = osGetTime();

        // forward the transformer to get logits
        float *logits = forward(transformer, token, pos);

        if (!logits) {
            printf("Forward pass failed.\n");
            free(prompt_tokens);
            return true;
        }

        // advance the state machine
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            repetition_penalty(logits, history, history_count, repeat_penalty);

            next = sample(sampler, logits);

            history[history_pos] = next;
            history_pos = (history_pos + 1) % 32;

            if (history_count < 32)
                history_count++;

            generated++;
        }

        pos++;

        // stop on BOS or EOS
        if (next == 1 || next == 2) break;

        // decode and print the token, stop at generated newline for 1-line responses
        char *piece = decode(tokenizer, token, next);

        if (pos >= num_prompt_tokens && piece) {
            char *newline = strchr(piece, '\n');

            if (newline) {
                printf("%.*s", (int)(newline - piece), piece);
                break;
            }
        }

        safe_printf(piece);
        fflush(stdout);
        token = next;
    }

    printf("\n");

    if (generated > 0)
        report_benchmark(start, generated);

    free(prompt_tokens);
    return true;
}


int main(int argc, char *argv[]) {

    // default parameters
    char *checkpoint_path = MODEL_DIR "mobilellm-125m.bin";
    char *tokenizer_path = MODEL_DIR "mobilellm-tokenizer.bin";
    float temperature = 0.7f;
    float topp = 0.9f;
    float repeat_penalty = 1.1f;
    int steps = 64;

    char *prompt =
    "Question: What is the capital of France?\n"
    "Answer:";
    u64 rng_seed = osGetTime();

    // initialize 3DS
    new3ds_functionality();
    gfxInitDefault();
    consoleInit(GFX_TOP, NULL);

    // initialize model components
    Transformer transformer = {0};
    Tokenizer tokenizer = {0};
    Sampler sampler = {0};

    printf("Loading model...\n");

    // build the transformer
    if (!build_transformer(&transformer, checkpoint_path)) {
        printf("Failed to load model.\n");
        goto error;
    }

    // clamp steps to the sequence length
    if (steps <= 0 || steps > transformer.config.seq_len)
        steps = transformer.config.seq_len;

    // build the tokenizer
    if (!build_tokenizer(&tokenizer, tokenizer_path,
                         transformer.config.vocab_size)) {
        printf("Failed to load tokenizer.\n");
        goto error;
    }

    // build the sampler
    if (!build_sampler(&sampler, transformer.config.vocab_size,
                       temperature, topp, rng_seed)) {
        printf("Failed to build sampler.\n");
        goto error;
    }

    printf("A to generate. START to exit.\n");

    // main loop
    while (aptMainLoop()) {
        gspWaitForVBlank();
        gfxSwapBuffers();
        hidScanInput();

        u32 kDown = hidKeysDown();

        if (kDown & KEY_START)
            break;

        if (kDown & KEY_A) {
            consoleClear();

            if (!generate(&transformer, &tokenizer,
                          &sampler, prompt, steps, repeat_penalty))
                break;

            printf("\nA to generate again. START to exit.\n");
        }
    }

    goto cleanup;

error:
    printf("START to exit.\n");

    while (aptMainLoop()) {
        hidScanInput();

        if (hidKeysDown() & KEY_START)
            break;

        gspWaitForVBlank();
    }

cleanup:
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);

    gfxExit();
    return 0;
}